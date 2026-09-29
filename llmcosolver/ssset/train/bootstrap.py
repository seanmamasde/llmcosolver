"""Pin rank-local CUDA before torch/Accelerate imports for colocated vLLM."""

from __future__ import annotations

import os as _os
import sys as _sys


def _vllm_truthy(value: str | None) -> bool:
    return value is not None and value.strip().lower() not in {
        "",
        "0",
        "false",
        "no",
        "off",
    }


def _bootstrap_rank_local_cuda_for_vllm() -> None:
    enabled = _vllm_truthy(_os.environ.get("TG_USE_VLLM")) or "--use_vllm" in _sys.argv
    if not enabled or _os.environ.get("TG_CUDA_VISIBLE_DEVICES_PINNED") == "1":
        return
    raw_local_rank = _os.environ.get("LOCAL_RANK")
    if raw_local_rank is None:
        return
    local_rank = int(raw_local_rank)
    visible = _os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if visible.strip():
        gpus = [g.strip() for g in visible.split(",") if g.strip()]
    else:
        world = int(
            _os.environ.get("LOCAL_WORLD_SIZE", _os.environ.get("WORLD_SIZE", "1"))
        )
        gpus = [str(i) for i in range(world)]
    if local_rank < 0 or local_rank >= len(gpus):
        raise RuntimeError(
            f"LOCAL_RANK={local_rank} cannot index CUDA_VISIBLE_DEVICES={visible!r}"
        )
    _os.environ["TG_ORIGINAL_CUDA_VISIBLE_DEVICES"] = visible
    _os.environ["TG_ORIGINAL_LOCAL_RANK"] = str(local_rank)
    _os.environ["CUDA_VISIBLE_DEVICES"] = gpus[local_rank]
    _os.environ["LOCAL_RANK"] = "0"
    _os.environ["TG_CUDA_VISIBLE_DEVICES_PINNED"] = "1"
