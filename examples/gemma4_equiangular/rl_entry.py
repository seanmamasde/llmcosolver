"""Runtime entry, including an allocation-contained cross-node collective check."""

import json
import os
from pathlib import Path
import site


def main():
    site.addsitedir(os.environ["EQL_CPU_SITE"])
    cfg = json.loads(Path(os.environ["EQL_RL_CONFIG"]).read_text())
    if os.environ.get("EQL_RL_SMOKE") == "1":
        import socket
        import time
        from datetime import timedelta
        import torch
        import torch.distributed as dist
        from llmcosolver.supervised_sft import atomic_json

        rank, local, world = (int(os.environ[k]) for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
        torch.cuda.set_device(local)
        dist.init_process_group("nccl", timeout=timedelta(minutes=5))
        values = torch.full((1024*1024,), float(rank+1), device=f"cuda:{local}")
        start = time.monotonic()
        for _ in range(4):
            values.fill_(rank+1)
            dist.all_reduce(values)
            assert bool((values == world*(world+1)/2).all())
        placement = dict(rank=rank, local_rank=local, world_size=world, host=socket.gethostname(),
                         cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"],
                         cgroup=Path("/proc/self/cgroup").read_text(), collective_seconds=time.monotonic()-start)
        assert "step_extern" not in placement["cgroup"] and "job_" in placement["cgroup"]
        places = [None]*world
        dist.all_gather_object(places, placement)
        if rank == 0:
            assert len({p["host"] for p in places}) == len(cfg["nodes"])
            atomic_json(Path(cfg["out"]) / "nccl_smoke.json", dict(passed=True, time=time.time(), ranks=places))
            print("NCCL_SMOKE_PASSED", json.dumps(places), flush=True)
        dist.barrier()
        dist.destroy_process_group()
    elif cfg.get("stage") == "sft":
        from llmcosolver.supervised_sft import train
        train(cfg)
    else:
        from llmcosolver.online_rl import train
        train(cfg)


if __name__ == "__main__":
    main()
