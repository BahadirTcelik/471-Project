"""Newton-Raphson vs Fast Decoupled (XB and BX) on every provided case (table for the presentation).

Usage:  python benchmark.py            (prints a Markdown table)
Times are the median of several runs of the solver only (Ybus building excluded), flat start,
tolerance 1e-8 pu. Absolute times depend on the computer; the ratios are what matters.
"""

import statistics
from functools import partial
from pathlib import Path

from loadflow import load_case
from loadflow.fdlf import solve_fast_decoupled
from loadflow.newton import SolverOptions, solve_newton
from loadflow.ybus import build_model

CASES = ["ieee14", "ieee30", "ieee57", "ieee118", "ieee300"]
SOLVERS = {"NR": solve_newton,
           "FDLF XB": partial(solve_fast_decoupled, scheme="XB"),
           "FDLF BX": partial(solve_fast_decoupled, scheme="BX")}
REPEAT = 25


def timed(solver, model):
    runs = [solver(model, SolverOptions()) for _ in range(REPEAT)]
    return runs[0], statistics.median(r.elapsed_s for r in runs) * 1000


head = " | ".join(f"{n} iterations | {n} time (ms)" for n in SOLVERS)
print(f"| Case | {head} |")
print("|---|" + "---:|---:|" * len(SOLVERS))
for case in CASES:
    model = build_model(load_case(Path(__file__).parent / "cases" / "json" / f"{case}.json"))
    cells = []
    for solver in SOLVERS.values():
        res, t = timed(solver, model)
        assert res.converged, (case, res.message)
        cells.append(f"{res.iterations} | {t:.2f}")
    print(f"| {case.upper()} | " + " | ".join(cells) + " |")
