"""Rank-synchronous stop requests, checked only at safe round boundaries."""

from pathlib import Path


def stop_requested(accelerator, path: Path | None) -> bool:
    if path is None:
        return False
    import torch

    requested = int(accelerator.is_main_process and path.exists())
    flags = accelerator.gather(
        torch.tensor([requested], dtype=torch.int64, device=accelerator.device)
    )
    return bool(flags.max().item())
