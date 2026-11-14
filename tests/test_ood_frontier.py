from pathlib import Path
import sys

from extremal import get_problem
from extremal.problems.equiangular_lines.extension import extensions
from fractions import Fraction

sys.path.insert(0,str(Path(__file__).parents[1]/"examples/gemma4_equiangular"))
from prepare_ood_frontier import solve_neighborhood
from test_equiangular_sign import record


def test_exact_clique_repair_retains_base_and_returns_valid_full_rank_witnesses():
    source=record(9)["solution"]["seidel"]
    removed=[2,5]
    children=solve_neighborhood(source,9,removed)
    assert children
    keep=[i for i in range(len(source)) if i not in removed]
    base=[[source[i][j] for j in keep] for i in keep]
    problem=get_problem("equiangular_lines",dimension=9,alpha="1/5")
    for child in children:
        assert len(child)>=len(source)
        assert [list(r[:len(base)]) for r in child[:len(base)]]==base
        assert problem.verify({"seidel":child,"alpha":"1/5"})
        assert extensions(child,Fraction(1,5),9).rank==9
