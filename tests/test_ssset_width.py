import pytest
from llmcosolver.ssset.width_control import closure_scores
from llmcosolver.ssset.width_data import case, expert, orbit
from llmcosolver.ssset.width_search import checked, checksum, menu, replay, solve, width


def test_width_and_physical_replay_do_not_translate_the_output():
    root = [-8, -7, -5, 2]
    assert checked(root[::-1]) == tuple(root)
    assert width(root) == 11
    with pytest.raises(ValueError, match="progression"):
        checked([0, 2, 4])
    for invalid in ([1, 1], [True], [1.5, 3], []):
        with pytest.raises(ValueError):
            checked(invalid)
    with pytest.raises(ValueError):
        replay(root, [{"op": "add", "x": 3}])
    assert solve([{"root": [22]}])[0]["best"] == (22,)
    report = solve([{"root": root}], closure_scores, horizon=6, expansions=8)[0]
    assert report["width"] < width(root)
    assert report["k"] == len(report["best"]) == len(root)
    assert replay(root, report["path"]) == list(report["states"])
    assert checksum(report["best"]) == report["coordinate_sha256"]
    assert report["expansions"] <= 8 and len(report["path"]) <= 6


def test_tree_does_not_count_a_narrower_underfilled_leaf():
    root = (1, 2, 4, 5)
    row = solve([{"root": root}], horizon=2, expansions=1)[0]
    assert any(m.width < width(root) for m in menu(root, root, 2))
    assert row["best"] == root and not row["path"]
    assert row["trace"][0]["lm_logits"] is None


def test_reject_affine_heldout_root_at_any_teacher_state_including_terminal():
    from llmcosolver.ssset.width_data import admit_teacher, overlaps_heldout

    # Regression: a held-out root was visible only as step 6, not as a training input.
    root = [3, 4, 8, 11, 16, 20, 22, 23, 31, 34]
    ops = [
        ("remove", 31),
        ("remove", 34),
        ("add", 25),
        ("remove", 23),
        ("add", 9),
        ("add", 26),
    ]
    states = replay(root, [{"op": op, "x": x} for op, x in ops])
    held = {orbit([1, 2, 6, 7, 9, 14, 18, 20, 23, 24])}
    assert not overlaps_heldout(states[:-1], held)
    assert overlaps_heldout(states, held)
    row = {
        "root": root,
        "states": states,
        "actions": [{"op": op, "x": x} for op, x in ops],
    }
    with pytest.raises(ValueError, match="state 6 matches a held-out affine orbit"):
        admit_teacher(row, held)
    assert admit_teacher(row, set()) == states
    for state in states:
        assert overlaps_heldout(states, {orbit([99 - 7 * x for x in state])})


def test_generation_rejects_changed_reserved_roots(tmp_path):
    from llmcosolver.ssset.width_data import freeze, train_part

    freeze(tmp_path, selection=2, test=2)
    reserved = tmp_path / "test.jsonl"
    reserved.write_text(reserved.read_text() + "\n")
    with pytest.raises(ValueError, match="reserved test data changed"):
        train_part(tmp_path, 0, 1, 1)


def test_nonfinite_batch_retry_preserves_same_examples_and_mean_action_loss():
    torch = pytest.importorskip("torch")
    from llmcosolver.ssset.width_lm import _backward_menu

    w = torch.nn.Parameter(torch.tensor([0.2, 0.7]))
    opt = torch.optim.AdamW([w])
    labels = torch.tensor([0, 1])
    ids = [[1], [2, 3]]

    class Policy:
        fail = False

        def logits(self, rows, counts):
            v = torch.tensor([sum(x) for x in rows])[:, None] * w
            return v * float("nan") if self.fail and len(rows) > 1 else v

    p = Policy()
    baseline = _backward_menu(p, ids, [2, 2], labels, [w], opt)
    grad = w.grad.clone()
    opt.zero_grad(set_to_none=True)
    p.fail = True
    retry = _backward_menu(p, ids, [2, 2], labels, [w], opt)
    assert not baseline[-1] and retry[-1] and not opt.state
    assert torch.allclose(grad, w.grad) and torch.allclose(baseline[1], retry[1])


def test_teacher_is_interleaved_and_replays():
    import random

    row = case("shuffled_saturation", 3810000)
    path = expert(row, "alternating", random.Random(23810000))
    assert [a["op"] for a in path["actions"]] == ["remove", "add", "remove", "add"]
    states = replay(path["root"], path["actions"])
    assert states == list(path["states"]) and len(set(states)) == len(states)
    assert len(states[-1]) == len(states[0]) and width(states[-1]) < width(states[0])
    assert orbit(states[0]) == orbit([100 - 2 * x for x in states[0]])
