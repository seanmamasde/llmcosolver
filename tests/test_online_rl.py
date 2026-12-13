"""Resource, reference, and behavior-policy checks without large models or GPUs."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from llmcosolver.api import Proposal
from llmcosolver.equiangular_rl import Curriculum
from llmcosolver.learning import Example, LossConfig, action_logprobs
from llmcosolver.online_rl import checkpoint, directory_bytes, disk_stop_reason, restore_training, stage_sft_base
from llmcosolver.rollout_process import SubprocessVllmPolicy, file_digest
from llmcosolver.training import Trainer


def tiny_adapter(tmp_path):
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(42)
    base = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=24,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2))
    base_path = tmp_path / "raw"
    base.save_pretrained(base_path)
    model = get_peft_model(base, LoraConfig(r=2, lora_alpha=2, target_modules=["q_proj", "v_proj"],
                                          task_type="CAUSAL_LM"))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.fill_(0.125)
    adapter = tmp_path / "sft"
    model.save_pretrained(adapter)
    (adapter / "tokenizer.json").write_text("{}")
    (adapter / "chat_template.jinja").write_text("{{ messages }}")
    return model, base_path, adapter


def test_staged_sft_reference_is_merged_and_sources_immutable(tmp_path, monkeypatch):
    from transformers import AutoTokenizer, LlamaForCausalLM
    from peft import PeftModel

    _, raw, adapter = tiny_adapter(tmp_path)
    original = file_digest(raw / "model.safetensors")
    adapter_hash = file_digest(adapter / "adapter_model.safetensors")
    tokenizer = SimpleNamespace(save_pretrained=lambda path: (Path(path) / "tokenizer.json").write_text("{}"))
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer)
    # This tiny merge fixture should not require the full-model disk reservation.
    monkeypatch.setattr("llmcosolver.online_rl.shutil.disk_usage", lambda path: SimpleNamespace(free=1024*2**30))
    cfg = dict(model=str(raw), sft_adapter=str(adapter), local_root=str(tmp_path / "node"), model_revision="tiny-v1")
    staged, manifest = stage_sft_base(cfg)
    actual = LlamaForCausalLM.from_pretrained(staged, dtype=torch.bfloat16)
    expected = PeftModel.from_pretrained(LlamaForCausalLM.from_pretrained(raw, dtype=torch.bfloat16), adapter)
    expected = expected.merge_and_unload(safe_merge=True)
    assert all(torch.equal(v, expected.state_dict()[k]) for k, v in actual.state_dict().items())
    assert file_digest(raw / "model.safetensors") == original
    assert file_digest(adapter / "adapter_model.safetensors") == adapter_hash
    assert stage_sft_base(cfg) == (staged, manifest)
    with pytest.raises(ValueError, match="different SFT"):
        stage_sft_base({**cfg, "model_revision": "changed"})


def test_latest_previous_checkpoints_survive_atomic_rotation(tmp_path):
    model, _, _ = tiny_adapter(tmp_path)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad])
    trainer = Trainer(model, optimizer, None, loss_config=LossConfig(kl=0))
    tokenizer = SimpleNamespace(save_pretrained=lambda path: (Path(path) / "tokenizer.json").write_text("{}"))
    out = tmp_path / "run"
    out.mkdir()
    for step in (1, 2, 3):
        trainer.round = step
        checkpoint(trainer, tokenizer, out, rank=0)
    assert torch.load(out / "latest.pt", weights_only=True)["round"] == 3
    assert torch.load(out / "previous.pt", weights_only=True)["round"] == 2
    assert json.loads((out / "adapter/rl_state.json").read_text())["round"] == 3
    assert not (out / "adapter.previous").exists()
    assert not (out / "previous.pt.next").exists()


def test_disk_guards_reserve_checkpoint_room():
    cfg = dict(free_gib=12, local_free_gib=100, max_run_gib=3)
    metrics = {"disk/shared_free_gib": 16, "disk/local_free_gib": 1000, "disk/run_gib": 1.2}
    assert disk_stop_reason(metrics, cfg) is None
    assert disk_stop_reason({**metrics, "disk/shared_free_gib": 11.9}, cfg) == "shared_disk_reserve"
    assert disk_stop_reason({**metrics, "disk/run_gib": 3.1}, cfg) == "run_size_cap"


def test_disk_accounting_tolerates_atomic_rename_and_excludes_symlinks(tmp_path, monkeypatch):
    stable = tmp_path / "stable.json"
    stable.write_bytes(b"1234567")
    transient = tmp_path / "rank0.json.tmp"
    transient.write_bytes(b"temporary")
    (tmp_path / "alias").symlink_to(stable)
    (tmp_path / "unrelated.tmp").write_bytes(b"123")
    original = Path.lstat

    def disappearing(path):
        if path == transient:
            path.unlink()
        return original(path)

    monkeypatch.setattr(Path, "lstat", disappearing)
    assert directory_bytes(tmp_path) == 10


def test_owned_launcher_is_reaped_when_sigterm_is_ignored():
    import importlib.util
    import signal
    import subprocess
    import sys

    path = Path(__file__).parents[1] / "examples/gemma4_equiangular/run_rl.py"
    spec = importlib.util.spec_from_file_location("eql_launcher", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    child = subprocess.Popen([sys.executable, "-c",
        "import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); print('ready',flush=True); time.sleep(60)"],
        stdout=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == "ready"
        module.terminate_child(child, timeout=.1)
        assert child.returncode == -signal.SIGKILL
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=5)


def test_inference_ports_are_independent_of_visible_gpu_uuid(tmp_path,monkeypatch):
    import llmcosolver.rollout_process as module

    calls=[]
    def process(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(start=lambda:None)
    context=SimpleNamespace(Pipe=lambda:(object(),SimpleNamespace(close=lambda:None)),Process=process)
    monkeypatch.setattr(module.mp,"get_context",lambda method:context)
    monkeypatch.setattr(SubprocessVllmPolicy,"_receive",lambda self,timeout:{"ready":True})
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","GPU-first,GPU-second")
    for rank in (0,1):
        SubprocessVllmPolicy({"master_port":32000},"model",SimpleNamespace(eos_token_id=1),
                             tmp_path/str(rank),rank,{1})
    assert [c["args"][4] for c in calls]==["GPU-first","GPU-second"]
    assert [c["args"][-1] for c in calls]==[32100,32101]


def test_external_resume_preserves_adam_and_prefers_new_local_checkpoint(tmp_path):
    from test_learning import TinyLM
    from llmcosolver.learning import update

    model = TinyLM()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    trainer = Trainer(model, optimizer, None, loss_config=LossConfig(kl=0))
    identity = {"world_size": 8, "dataset": "fixed-split", "reference": "frozen-sft"}
    trainer.data_state = identity
    item = Example((1,), (2, 3), imitation_weight=1)
    for _ in range(3):
        update(model, optimizer, [item], LossConfig(kl=0))
    trainer.round = 441
    source = tmp_path / "source.pt"
    trainer.save(source)
    original_hash = file_digest(source)
    expected_parameters = [p.detach().clone() for p in model.parameters()]
    expected_moments = {k: {n: v.clone() for n, v in s.items()} for k, s in optimizer.state_dict()["state"].items()}
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1)
    optimizer.state.clear()
    cfg = dict(out=str(tmp_path / "continuation"), resume=str(source), resume_sha256=original_hash)
    result = restore_training(trainer, identity, cfg)
    assert result["round"] == 441 and result["adam_steps"] == [3]
    assert all(torch.equal(a, b) for a, b in zip(expected_parameters, model.parameters()))
    assert all(torch.equal(v, optimizer.state_dict()["state"][k][n])
               for k, s in expected_moments.items() for n, v in s.items())
    trainer.round = 442
    trainer.save(Path(cfg["out"]) / "latest.pt")
    assert restore_training(trainer, identity, cfg)["round"] == 442
    assert file_digest(source) == original_hash
    with pytest.raises(ValueError, match="contract differs"):
        restore_training(trainer, {**identity, "dataset": "other-split"}, cfg)
    with pytest.raises(ValueError, match="checksum differs"):
        restore_training(trainer, identity, {**cfg, "out": str(tmp_path / "other"), "resume_sha256": "wrong"})


def test_curriculum_signed_prefixes_are_exact_and_teachers_separate():
    curriculum = Curriculum.__new__(Curriculum)
    record = {"geometry_class": "triangle", "parameters": {"dimension": 2},
              "solution": {"alpha": "1/2", "seidel": [[0, -1, -1], [-1, 0, -1], [-1, -1, 0]]}}
    curriculum.groups = {2: {"1/4": [record]}}
    curriculum.manifest = {"max_points": 64}
    curriculum.experts = {2: {"ADD": [{"kind": "ADD", "on_policy": False}]}}
    curriculum.cfg = dict(roots_per_rank=1, expert_actions_per_rank=2, search={"horizon": 192},
                          expert_kind_weights={"ADD": 1}, root_mixture={"near_witness": 1})
    for seed in range(20):
        envs, experts, roots = curriculum.sample(seed)
        assert envs[0].problem.verify(envs[0].best_solution())
        assert envs[0].state.remaining == 192
        assert roots[0]["source_geometry"] == "triangle" and roots[0]["initial_size"] < 3
        assert len(experts) == 2 and not any(row["on_policy"] for row in experts)


def test_behavior_logprob_mismatch_is_rejected_before_update(tmp_path):
    from test_learning import TinyLM

    model = TinyLM()
    item = Example((1, 2), (3, 4), (0, 0))
    with torch.no_grad():
        logps = tuple(action_logprobs(model, [item]).tolist())
    policy = SubprocessVllmPolicy.__new__(SubprocessVllmPolicy)
    policy.cfg = {"logprob_mean_tolerance": 0.15}
    policy.model, policy.awake, policy.stats = model, True, {}
    policy.tokenizer = SimpleNamespace(pad_token_id=0)
    policy.rpc = lambda *args, **kwargs: {"sleeping": True}
    policy.checks = [Proposal(None, "", "policy", item.prompt_ids, item.token_ids, tuple(x-2 for x in logps))]
    with pytest.raises(ValueError, match="logprob mismatch"):
        policy.end_rollout()
    assert not policy.awake and policy.stats["logprob_mean_abs_error"] == pytest.approx(2)


def test_improved_search_archive_keeps_replayable_off_policy_path(tmp_path):
    from extremal import make_env
    from llmcosolver import RandomPolicy, SearchConfig, search
    from llmcosolver.online_rl import archive_search

    env = make_env(n=5, horizon=8)
    env.reset()
    result = search(env, RandomPolicy(), SearchConfig(horizon=8, expansions=10))
    archive_search(result, tmp_path, 1, {"initial_size": 0})
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1
    row = json.loads(files[0].read_text())
    assert row["on_policy"] is False and row["path"]
    for move in row["path"]:
        assert env.state.remaining == move["remaining"]
        assert not env.step(env.parse_action(move["action"]))[-1]["invalid_action"]
    assert env.best_solution() == row["solution"]
    archive_search(result, tmp_path, 2, {"initial_size": 0})
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_normal_model_cli_binds_exact_weights_prompt_and_response(tmp_path):
    import gzip
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast
    from test_breakthrough_logging import cli
    from llmcosolver.cli import environment_from_root
    from llmcosolver.inspect_search_trace import inspect

    _, base, adapter = tiny_adapter(tmp_path)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({"<unk>": 0, "<s>": 1, "</s>": 2},
                                                                          unk_token="<unk>")),
                                        unk_token="<unk>", bos_token="<s>", eos_token="</s>", pad_token="</s>")
    tokenizer.chat_template = "{{ bos_token }}"
    tokenizer.save_pretrained(base)
    pointer = cli("--n", 3, "--model", base, "--adapter", adapter, "--expansions", 1, "--children", 1,
                  "--new-tokens", 2, "--trace-dir", tmp_path / "trees")["trace"]
    with gzip.open(pointer["path"], "rt") as handle:
        header = json.loads(next(handle))
    assert header["model"]["files_sha256"]["model.safetensors"] == file_digest(base / "model.safetensors")
    assert header["adapter_sha256"] == file_digest(adapter / "adapter_model.safetensors")
    verified = inspect(pointer["index"], environment_from_root)
    assert verified["complete_trace"] and verified["verified_generations"] == verified["verified_prompts"] == 1


def test_rolling_trainer_retains_both_runs_after_witness_deduplication(tmp_path):
    import gzip
    from test_learning import TinyLM
    from llmcosolver import GreedyPolicy, SearchConfig, TrainConfig
    from llmcosolver.equiangular_sign import environment
    from llmcosolver.inspect_search_trace import inspect
    from llmcosolver.online_rl import archive_search, rollout_trace

    root = dict(parameters={"dimension": 2, "alpha": "1/2"}, solution={"alpha": "1/2", "seidel": []},
                remaining=4, horizon=4, max_points=4)
    env = environment(root)
    metadata = dict(initial_size=0, source_size=3, source_geometry="simplex", root_mode="empty")
    cfg = {"environment_factory": "llmcosolver.equiangular_sign:environment"}
    model, policy = TinyLM(), GreedyPolicy()
    policy.base_model_sha256 = "base-revision"
    trainer = Trainer(model, torch.optim.AdamW(model.parameters()), policy,
                      search_config=SearchConfig(horizon=4, children=3, expansions=5, force_kinds=()),
                      train_config=TrainConfig(rl_updates=1, expert_updates=0))
    archives = []
    for step in (1, 2):
        policy.adapter_sha256 = f"adapter-round-{step - 1}"
        def capture(i, env):
            return rollout_trace(tmp_path / "trees", policy, env, cfg=cfg, identity={"test": 1}, metadata=metadata,
                                 sample_seed=19, index=i, step=step, rank=0, world=1, archives=archives)
        trainer._trace_context = capture
        results = []
        summary = trainer.step([env], on_result=results.append)["search"][0]
        archive_search(results[0], tmp_path, step, metadata, trace=archives[-1])
        pointer = archives[-1]
        with gzip.open(pointer["path"], "rt") as handle:
            header, start = json.loads(next(handle)), json.loads(next(handle))
        assert header["case"]["metadata"] == metadata and header["completed_round"] == step - 1
        assert header["base_model_sha256"] == "base-revision" and header["adapter_sha256"] == policy.adapter_sha256
        assert start["seed"] == 17 + 100003 * step and start["config"]["horizon"] == 4
        assert inspect(pointer["index"], environment)["summary"] == summary
    assert len({a["path"] for a in archives}) == 2 and all(Path(a["path"]).exists() for a in archives)
    witness, = tmp_path.glob("*.json")
    assert json.loads(witness.read_text())["trace"] == archives[0]


def test_subprocess_trace_keeps_exact_prompt_and_untrimmed_response():
    from extremal import make_env
    from llmcosolver.search_trace import SearchTrace

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            self.messages = messages
            return [11, 12]

        def decode(self, tokens, skip_special_tokens):
            if skip_special_tokens:
                return '{"action":"ADD","id":0}'
            return str(list(tokens))

    policy = SubprocessVllmPolicy.__new__(SubprocessVllmPolicy)
    policy.awake, policy.version, policy.adapter_sha256 = True, 4, "fixture"
    policy.cfg = dict(context=16, new_tokens=4)
    policy.tokenizer, policy.stop_ids, policy.checks = Tokenizer(), [99], []
    policy.trace = SearchTrace()
    policy.stats = dict.fromkeys(("generation_seconds", "raw_actions", "generated_tokens", "legal_actions",
                                 "add_actions", "legal_add", "remove_actions", "stop_actions", "plus_actions", "minus_actions"), 0)
    response = {"version": 4, "outputs": [dict(tokens=[13, 99], logprobs=[-.4, -.2], finish_reason="stop", stop_reason=99)]}
    policy.rpc = lambda *args, **kwargs: response
    env = make_env(n=5, horizon=8)
    env.reset()
    proposal = policy.propose(env, 1, 7)[0]
    prompt = next(e for e in policy.trace.events if e["event"] == "prompt")
    generation = next(e for e in policy.trace.events if e["event"] == "generation")
    assert prompt["messages"] == policy.tokenizer.messages
    assert prompt["prompt_ids"] == [11, 12] and generation["response"] == response
    assert proposal.token_ids == (13,) and proposal.old_logprobs == (-.4,)
    assert generation["response"]["outputs"][0]["tokens"] == [13, 99]


def test_batch_policy_preserves_per_request_seeds_and_behavior_tokens():
    from extremal import make_env
    from llmcosolver.search_trace import SearchTrace

    policy = SubprocessVllmPolicy.__new__(SubprocessVllmPolicy)
    policy.awake, policy.version, policy.adapter_sha256 = True, 7, "fixture"
    policy.trace = SearchTrace()
    policy.cfg = dict(context=16,new_tokens=4)
    policy.stop_ids,policy.checks = [99],[]
    policy.tokenizer = SimpleNamespace(apply_chat_template=lambda *a,**k:[1,2],
                                      decode=lambda *a,**k:'{"action":"ADD","id":0}')
    policy.stats = dict.fromkeys(("generation_seconds","raw_actions","generated_tokens","legal_actions",
        "add_actions","legal_add","remove_actions","stop_actions","plus_actions","minus_actions"),0)
    requests=[]
    def rpc(op, **kwargs):
        assert op=="generate_batch"
        requests.extend(kwargs["requests"])
        return {"responses":[{"version":7,"outputs":[{"tokens":[13,99],"logprobs":[-.4,-.2]}]}
                             for _ in kwargs["requests"]]}
    policy.rpc=rpc
    env=make_env(n=5,horizon=8);env.reset()
    actual=policy.propose_batch([env,env],[17,19])
    assert [r["seed"] for r in requests]==[17,19]
    assert all(p.token_ids==(13,) and p.old_logprobs==(-.4,) for p in actual)
    assert policy.stats["raw_actions"]==2 and policy.stats["generated_tokens"]==4
    generations=[e for e in policy.trace.events if e['event']=='generation']
    assert [e['seed'] for e in generations]==[17,19]
    assert all(e['response']['outputs'][0]['tokens']==[13,99] for e in generations)
    assert all(e['response']['outputs'][0]['logprobs']==[-.4,-.2] for e in generations)
