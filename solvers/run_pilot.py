"""Run a bounded CPU census grid and report completed versus partial instances."""

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=120)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--background", action="store_true")
    args = parser.parse_args()
    if args.background:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        log = args.out.with_suffix(".log")
        command = [
            sys.executable,
            "-u",
            __file__,
            "--out",
            str(args.out),
            "--seconds",
            str(args.seconds),
            "--workers",
            str(args.workers),
        ]
        with log.open("a") as handle:
            child = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        print(json.dumps({"pid": child.pid, "log": str(log)}))
        return
    args.out.mkdir(parents=True, exist_ok=False)
    cases = []
    for n in (1, 9, 20, 30):
        cases.append((f"salem_n{n}", ["--problem", "salem_spencer", "--n", str(n)]))
    for d, alpha in [
        (1, "1/2"),
        (2, "1/2"),
        (3, "1/sqrt(5)"),
        (4, "1/sqrt(5)"),
        *[(d, "1/3") for d in range(3, 9)],
        *[(d, "1/5") for d in range(5, 9)],
    ]:
        name = (
            f"lines_d{d}_a{alpha.replace('/', '_').replace('(', '').replace(')', '')}"
        )
        cases.append(
            (
                name,
                [
                    "--problem",
                    "equiangular_lines",
                    "--dimension",
                    str(d),
                    "--alpha",
                    alpha,
                ],
            )
        )
    for d in range(1, 9):
        cases.append(
            (
                f"kissing_d{d}_construction",
                [
                    "--problem",
                    "kissing_number",
                    "--dimension",
                    str(d),
                    "--pool",
                    "construction",
                ],
            )
        )
    for d in range(4, 9):
        cases.append(
            (
                f"kissing_d{d}_norm4",
                [
                    "--problem",
                    "kissing_number",
                    "--dimension",
                    str(d),
                    "--pool",
                    "norm4",
                ],
            )
        )
    started = time.time()
    results = []

    def bounded_run(command, **kwargs):
        try:
            return subprocess.run(
                command, timeout=args.seconds + 60 if args.seconds else None, **kwargs
            )
        except subprocess.TimeoutExpired:
            return subprocess.CompletedProcess(command, returncode=124)

    def run(case):
        name, flags = case
        out = args.out / name
        with (args.out / f"{name}.log").open("w") as log:
            result = bounded_run(
                [
                    sys.executable,
                    "-u",
                    str(Path(__file__).with_name("census.py")),
                    *flags,
                    "--out",
                    str(out),
                    "--seconds",
                    str(args.seconds),
                    "--max-witnesses",
                    "10000",
                    "--max-states",
                    "20000",
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
            )
        summary = out / "summary.json"
        return {
            "case": name,
            "returncode": result.returncode,
            "result": json.loads(summary.read_text()) if summary.exists() else None,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(run, cases):
            results.append(result)
            temporary = args.out / "status.tmp"
            temporary.write_text(
                json.dumps(
                    {
                        "completed_cases": len(results),
                        "total_cases": len(cases),
                        "results": results,
                        "started_at": started,
                    },
                    indent=2,
                )
            )
            temporary.replace(args.out / "status.json")
            print(
                json.dumps(
                    {"case": result["case"], "returncode": result["returncode"]}
                ),
                flush=True,
            )
    (args.out / "completed.json").write_text(
        json.dumps(
            {
                "success": all(r["returncode"] == 0 for r in results),
                "cases": len(results),
                "seconds": time.time() - started,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
