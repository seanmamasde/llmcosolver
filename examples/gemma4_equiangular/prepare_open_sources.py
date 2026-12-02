"""Recover exact d18/19/20 starts from locally downloaded source papers.

Inputs are the GSY2023 TeX source (arXiv2104.04330v2) and the extracted text of
Lin-Yu2020 (arXiv1801.04502v2, Table2). No network access occurs here.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

from extremal import get_problem
from extremal.exact import psd_rank
from extremal.problems.equiangular_lines.extension import extensions

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "solvers"))
from geometry import seidel_key


def from_gram(vectors, norm):
    g = vectors.T @ vectors
    n = len(g)
    if not np.all(g.diagonal() == norm) or not np.all(np.abs(g[np.triu_indices(n,1)]) == norm//5):
        raise ValueError("paper coordinates fail exact equiangularity")
    s = g//(norm//5)
    np.fill_diagonal(s, 0)
    return {"seidel": s.tolist(), "alpha": "1/5"}


def sources(tex_path, text_path):
    raw = tex_path.read_text()
    matrices = re.findall(r"\\begin\{smallmatrix\}(.*?)\\end\{smallmatrix\}", raw, re.S)[:4]
    if len(matrices) != 4:
        raise ValueError("expected four GSY source matrices")
    for index, block in enumerate(matrices, 1):
        tokens = [[s.strip() for s in line.split("&")] for line in block.split(r"\cr") if line.strip()]
        if len(tokens) != 18 or any(len(row) != 57 for row in tokens):
            raise ValueError("expected18x57 GSY matrix")
        values = {"+":1,"-":-1,"0":0,"2":2,"-2":-2}
        matrix = np.array([[values[v] for v in row] for row in tokens], dtype=np.int64)
        yield 18, from_gram(matrix, 10), {"url":"https://arxiv.org/abs/2104.04330v2", "figure":index,
                                          "sha256":hashlib.sha256(tex_path.read_bytes()).hexdigest()}
    text = text_path.read_text()
    table = text.split("Table 2. The 90 subsets",1)[1].split("3. Construction",1)[0]
    matches = re.findall(r"\b\d+(?:,\s*\d+){7}\b", table)
    blocks = [set(map(int,re.findall(r"\d+",row))) for row in matches]
    if len(blocks) != 90 or len({tuple(sorted(b)) for b in blocks}) != 90 or any(len(b)!=8 or 1 not in b for b in blocks):
        raise ValueError("expected90 distinct octads from Lin-Yu Table2")
    for d, selected in ((19,[b for b in blocks if 3 not in b]),(20,blocks)):
        vectors = np.array([[4*int(k in b)-4*int(k==1)-1 for b in selected] for k in range(1,25)], dtype=np.int64)
        yield d, from_gram(vectors,80), {"url":"https://arxiv.org/abs/1801.04502v2", "table":2,
                                        "recipe":"Witt octads f(E), excluding point3 for d19",
                                        "sha256":hashlib.sha256(text_path.read_bytes()).hexdigest()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gsy-tex",type=Path,required=True)
    parser.add_argument("--lin-yu-text",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    records=[];report=[]
    for d,solution,provenance in sources(args.gsy_tex,args.lin_yu_text):
        started=time.monotonic();p=get_problem("equiangular_lines",dimension=d,alpha="1/5")
        if not p.verify(solution):raise ValueError("paper witness fails exact verifier")
        s=np.asarray(solution["seidel"],dtype=np.int64)
        rank=psd_rank((s+5*np.eye(len(s),dtype=np.int64)).tolist())
        if rank!=d or len(s)!={18:57,19:72,20:90}[d]:raise ValueError("paper witness rank/count mismatch")
        ext=extensions(tuple(map(tuple,solution["seidel"])),p.alpha,d)
        ident=hashlib.sha256(b'"1/5"\0'+seidel_key(solution["seidel"])).hexdigest()
        row={"schema":"extremal.witness.v1","record":"witness","problem":"equiangular_lines",
             "parameters":{"dimension":d},"solution":solution,"objective":len(s),"rank":rank,
             "geometry_class":ident,"source":"verified_paper_coordinates",
             "global_status":"matches_published_lower_bound","global_reference":p.global_reference.as_dict(),
             "source_provenance":provenance,"jammed":len(ext.rows)==0,"legal_extensions":len(ext.rows)}
        records.append(row)
        result={"dimension":d,"size":len(s),"rank":rank,"legal_extensions":len(ext.rows),"seconds":time.monotonic()-started}
        report.append(result);print(json.dumps(result),flush=True);extensions.cache_clear()
    (args.out/"witnesses.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records))
    (args.out/"verification.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":main()
