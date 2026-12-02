"""Jump-point targets and starting sets from Wroblewski's nonaveraging-set records.

Inputs are DATABASE.TXT and BEST.TXT from http://www.math.uni.wroc.pl/~jwr/non-ave/
(its https certificate chain does not verify). For every record size k, the jump n is
the smallest exactly checked span of a k-set: a submitted witness, the site's Theorem N
construction, or an endpoint deletion of a larger witness (BEST.TXT keeps a(59)=331
although its a(60)<=331 witness gives 324). A jump receives target k and only the
site's (k-1)-element sets as starting points: submitted witnesses, or the Theorem N
construction where none was submitted. Deletions of larger witnesses are never seeds,
because a greedy repair would simply restore the record.
"""

import argparse
import re
from math import gcd
from pathlib import Path

from extremal.problems.salem_spencer.verifier import is_valid

from .results import atomic_json

SOURCE = "http://www.math.uni.wroc.pl/~jwr/non-ave/"
# Optimal q-sets with max a(q), as used by Theorem N for q <= 5.
SMALL = {1: (1,), 2: (1, 2), 3: (1, 2, 4), 4: (1, 2, 4, 5), 5: (1, 2, 4, 8, 9)}


def normalized(values):
    values = sorted(values)
    return tuple(x - values[0] + 1 for x in values)


def mod_free(values, modulus):
    residues = {x % modulus for x in values}
    return len(residues) == len(values) and not any(
        (2*y - x) % modulus in residues for x in residues for y in residues if x != y)


def read_site(root):
    integer, modular = {}, {}
    for line in (Path(root) / "DATABASE.TXT").read_text().replace("\r", "").splitlines():
        match = re.match(r"([am])\((\d+)\)<?=(\d+)\s+([\d\s]+?)\s*(\(.*\))?$", line.strip())
        if not match:
            continue
        kind, size, bound = match[1], int(match[2]), int(match[3])
        values = tuple(map(int, match[4].split()))
        if len(values) != size:
            raise ValueError(f"malformed site record: {line[:60]}")
        if kind == "m":
            if not mod_free(values, bound):
                raise ValueError(f"invalid modular site record m({size})<={bound}")
            modular.setdefault(size, []).append((bound, values))
        elif not is_valid(values, bound):
            raise ValueError(f"invalid site witness a({size})<={bound}")
        else:
            integer.setdefault(size, {}).setdefault(normalized(values), f"DATABASE.TXT a({size})<={bound} {match[5] or ''}".strip())
    best = {}
    for line in (Path(root) / "BEST.TXT").read_text().splitlines():
        if line.strip():
            size, bound, *method = line.split()
            best[int(size)] = (int(bound), " ".join(method))
    return integer, modular, best


def theorem(size, terms, integer, modular):
    """a(N(q-1)+r) <= P(a(q)-1)+k_r, with k_1<...<k_N positive residues of a mod-P set."""
    q, r = divmod(size-1, terms)
    blocks = SMALL[q+1]
    candidates = list(modular.get(terms, ()))
    candidates += [(modulus, values) for modulus, _ in modular.get(terms, ()) for values in integer.get(terms, ())]
    best = None
    for modulus, values in candidates:
        if not mod_free(values, modulus):
            continue
        for unit in (u for u in range(1, modulus) if gcd(u, modulus) == 1):
            for shift in range(modulus):
                residues = sorted((unit*x + shift) % modulus or modulus for x in values)
                result = normalized([modulus*(j-1) + x for j in blocks[:-1] for x in residues]
                                    + [modulus*(blocks[-1]-1) + x for x in residues[:r+1]])
                if best is None or result[-1] < best[-1]:
                    best = result
    if best is None or len(best) != size or not is_valid(best, best[-1]):
        raise ValueError(f"cannot reproduce Theorem {terms} for size {size}")
    return best


def build(root, sizes):
    integer, modular, best = read_site(root)
    scope = range(min(sizes)-1, max(sizes)+1)
    for k in scope:
        bound, method = best[k]
        if k not in integer and method.startswith("Theorem "):
            values = theorem(k, int(method.split()[1]), integer, modular)
            integer[k] = {values: f"BEST.TXT a({k})<={bound} {method}, rebuilt from DATABASE.TXT"}
    witnesses = {k: dict(integer.get(k, {})) for k in scope}
    for k in scope:
        for j, rows in integer.items():
            for values in rows if j > k else ():
                start = min(range(j-k+1), key=lambda i: values[i+k-1]-values[i])
                witnesses[k].setdefault(normalized(values[start:start+k]), f"deletion of a({j})<={values[-1]} set")
    pools = {}
    for k in sizes:
        record = min(witnesses[k], key=lambda s: s[-1])
        n, seeds = record[-1], sorted(integer[k-1])
        if n > best[k][0] or any(s[-1] > n for s in seeds):
            raise ValueError(f"inconsistent site records at size {k}")
        pools[str(n)] = dict(target_size=k, source_n=max(s[-1] for s in seeds), sets=[list(s) for s in seeds],
                             record=dict(best_txt=f"{k} {best[k][0]} {best[k][1]}", witness=list(record),
                                         witness_source=witnesses[k][record], stale_best_txt=n < best[k][0],
                                         seed_sources=[integer[k-1][s] for s in seeds]))
    return dict(format="ssset-jump-seeds-v1", source=SOURCE, sizes=list(sizes), pools=pools)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, required=True, help="directory with DATABASE.TXT and BEST.TXT")
    parser.add_argument("--sizes", type=int, nargs=2, default=(44, 60), metavar=("FIRST", "LAST"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("choose a new seed file")
    payload = build(args.site, range(args.sizes[0], args.sizes[1]+1))
    atomic_json(args.out, payload)
    for n, pool in payload["pools"].items():
        print(n, pool["target_size"], len(pool["sets"]), pool["record"]["witness_source"],
              "STALE BEST.TXT" if pool["record"]["stale_best_txt"] else "")


if __name__ == "__main__":
    main()
