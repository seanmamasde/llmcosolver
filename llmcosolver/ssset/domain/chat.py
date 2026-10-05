"""Identical chat rendering for HF, vLLM, SFT, and action-token scoring."""

from collections.abc import Mapping, Sequence
from typing import Any

BASE_CHAT_TEMPLATE = (
    "{{ bos_token }}{% for message in messages %}"
    "{{ message['role'] | capitalize }}:\n{{ message['content'] }}"
    "{% if message['role'] == 'assistant' %}{{ eos_token }}{% endif %}\n\n"
    "{% endfor %}{% if add_generation_prompt %}Assistant:\n{% endif %}"
)


def render_chat(
    tokenizer: Any,
    messages: Sequence[Mapping[str, str]],
    *,
    add_generation_prompt: bool,
    enable_thinking: bool = False,
) -> str:
    """Avoid a doubled BOS when both the template and subsequent encoder add one."""
    if hasattr(tokenizer, "chat_template") and not tokenizer.chat_template:
        tokenizer.chat_template = BASE_CHAT_TEMPLATE
    try:
        text = str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
            )
        )
    except TypeError:
        text = str(
            tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=add_generation_prompt
            )
        )
    bos = getattr(tokenizer, "bos_token", None)
    if bos and text.startswith(str(bos)):
        adds_bos = getattr(tokenizer, "_tg_encoder_adds_bos", None)
        if adds_bos is None:
            ids = tokenizer("x")["input_ids"]
            if ids and isinstance(ids[0], list):
                ids = ids[0]
            adds_bos = bool(ids) and ids[0] == getattr(tokenizer, "bos_token_id", None)
            tokenizer._tg_encoder_adds_bos = adds_bos
        if adds_bos:
            text = text[len(str(bos)) :]
    return text
