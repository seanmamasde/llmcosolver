"""Optional local LoRA loading; model/dataset paths are never hardcoded."""


def load_lora(
    model_path,
    *,
    adapter_path=None,
    rank=32,
    alpha=32,
    device=None,
    local_files_only=True,
    fast_gemma=True,
    dtype=None,
):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    config = AutoConfig.from_pretrained(model_path, local_files_only=local_files_only)
    if dtype is None:
        dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
    targets = "all-linear"
    if config.model_type == "gemma4":
        from transformers import Gemma4ForConditionalGeneration

        if fast_gemma:
            from .moe import patch_gemma4_experts

            patch_gemma4_experts()
        cls = Gemma4ForConditionalGeneration
        targets = r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
    else:
        cls = AutoModelForCausalLM
    base = cls.from_pretrained(
        model_path,
        dtype=dtype,
        attn_implementation="sdpa",
        local_files_only=local_files_only,
    )
    if adapter_path:
        model = PeftModel.from_pretrained(
            base, adapter_path, is_trainable=True, autocast_adapter_dtype=True
        )
    else:
        model = get_peft_model(
            base,
            LoraConfig(
                r=rank,
                lora_alpha=alpha,
                lora_dropout=0.0,
                target_modules=targets,
                task_type="CAUSAL_LM",
            ),
            autocast_adapter_dtype=True,
        )
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, local_files_only=local_files_only
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    from .backends import ensure_chat_template

    ensure_chat_template(tokenizer)
    model.to(device)
    return model, tokenizer
