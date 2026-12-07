"""Comparison of a load flow result with the reference results stored in the case file.

Every case file from the course carries Result_* tables: the instructor's solution of the case as
given. compare_with_reference() lines our result tables up with them element by element (buses by
name, other elements by id) and reports, for every quantity, the largest difference, where it
occurs and whether it is within the tolerance. The tests in tests/test_results.py check the same
thing automatically; this makes it visible in the program.

The reference belongs to the unmodified case solved without generator Q limits. After an edit it
no longer applies (nothing is compared), and with Q limits enforced differences are expected at
the buses that were switched (it is compared, with a warning).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# Largest difference still counted as a match, per unit of measure
TOL = {"pu": 1e-6, "deg": 1e-5, "MW": 1e-4, "MVAR": 1e-4, "kA": 1e-6, "%": 1e-4}

# (title, result attribute, reference table, our key, reference key, [(column, unit), …])
# Our column names are the reference column names.
SPECS = [
    ("Buses", "bus", "Result_Node", "name", "node",
     [("vm_pu", "pu"), ("va_degree", "deg"), ("p_mw", "MW"), ("q_mvar", "MVAR")]),
    ("Lines", "line", "Result_Line", "id", "line_id",
     [("p_from_mw", "MW"), ("q_from_mvar", "MVAR"), ("p_to_mw", "MW"), ("q_to_mvar", "MVAR"),
      ("pl_mw", "MW"), ("ql_mvar", "MVAR"), ("i_ka", "kA"), ("loading_percent", "%")]),
    ("Transformers", "transformer", "Result_Transformer", "id", "transformer_id",
     [("p_hv_mw", "MW"), ("q_hv_mvar", "MVAR"), ("p_lv_mw", "MW"), ("q_lv_mvar", "MVAR"),
      ("pl_mw", "MW"), ("ql_mvar", "MVAR"), ("i_hv_ka", "kA"), ("i_lv_ka", "kA"), ("loading_percent", "%")]),
    ("External grid", "external_grid", "Result_ExternalGrid", "id", "ext_grid_id",
     [("p_mw", "MW"), ("q_mvar", "MVAR")]),
    ("Generators", "generator", "Result_Generator", "id", "gen_id",
     [("p_mw", "MW"), ("q_mvar", "MVAR"), ("vm_pu", "pu"), ("va_degree", "deg")]),
    ("Loads", "load", "Result_Load", "id", "load_id", [("p_mw", "MW"), ("q_mvar", "MVAR")]),
    ("Shunts", "shunt", "Result_Shunt", "id", "shunt_id", [("p_mw", "MW"), ("q_mvar", "MVAR"), ("vm_pu", "pu")]),
]
SINGULAR = {"Buses": "Bus", "Lines": "Line", "Transformers": "Transformer", "External grid": "External grid",
            "Generators": "Generator", "Loads": "Load", "Shunts": "Shunt"}


@dataclass
class Comparison:
    usable: bool                      # False: nothing was compared, see `note`
    note: str                         # why not compared, or a warning about the comparison
    summary: pd.DataFrame = field(default_factory=pd.DataFrame)   # one row per quantity
    details: dict[str, pd.DataFrame] = field(default_factory=dict)  # per table: ours, ref, Δ

    @property
    def n_quantities(self) -> int:
        return len(self.summary)

    @property
    def n_ok(self) -> int:
        return int(self.summary["ok"].sum()) if len(self.summary) else 0

    @property
    def all_ok(self) -> bool:
        return self.usable and self.n_quantities > 0 and self.n_ok == self.n_quantities

    def max_diff(self, table: str, quantity: str) -> float:
        s = self.summary
        row = s[(s.table == table) & (s.quantity == quantity)]
        return float(row.max_abs_diff.iloc[0]) if len(row) else float("nan")

    def headline(self) -> str:
        if not self.usable:
            return self.note
        if self.all_ok:
            return (f"All {self.n_quantities} quantities match the reference solution within tolerance "
                    f"(max |ΔV| = {self.max_diff('Buses', 'vm_pu'):.1e} pu, "
                    f"max |Δθ| = {self.max_diff('Buses', 'va_degree'):.1e}°).")
        return (f"{self.n_quantities - self.n_ok} of {self.n_quantities} quantities differ from the "
                f"reference solution by more than the tolerance.")


def _one_quantity(title, keys, ours, ref, unit):
    d = ours - ref
    ad = np.abs(d)
    one_sided = np.isnan(ours) != np.isnan(ref)        # a value on one side only is a mismatch
    finite = np.isfinite(ad)
    if finite.any():
        k = int(np.nanargmax(np.where(finite, ad, -1.0)))
        mx = float(ad[k])
        worst = str(keys[k]) if title == "Buses" else f"{SINGULAR[title]} {keys[k]}"
    else:
        mx, worst = float("nan"), ""
    ok = bool((not finite.any() or mx <= TOL[unit]) and not one_sided.any())
    return d, mx, worst, ok


def compare_with_reference(net, result, case_unmodified: bool, q_limits_enforced: bool = False) -> Comparison:
    refs = net.reference_results
    if not refs:
        return Comparison(False, "This case file has no reference results (Result_* tables).")
    if not case_unmodified:
        return Comparison(False, "The case was modified after it was loaded: the reference results in the "
                                 "file belong to the original case, so there is nothing to compare with.")
    if not result.converged:
        return Comparison(False, "The load flow did not converge: there is no solution to compare.")
    note = ("Generator Q limits were enforced, but the reference solution does not apply them: "
            "differences at the switched buses are expected.") if q_limits_enforced else ""

    rows, details = [], {}
    for title, attr, rtable, key, rkey, cols in SPECS:
        ours = getattr(result, attr)
        if rtable not in refs or ours is None or len(ours) == 0:
            continue
        ref = pd.DataFrame(refs[rtable])
        if rkey not in ref:
            continue
        keys = ours[key].to_numpy()
        ref = ref.set_index(rkey).reindex(keys)        # same order as ours; missing → NaN
        det = pd.DataFrame({SINGULAR[title].lower() if key == "id" else "bus": keys})
        bad = np.zeros(len(keys), bool)
        for col, unit in cols:
            a = ours[col].to_numpy(float)
            b = ref[col].to_numpy(float) if col in ref else np.full(len(keys), np.nan)
            d, mx, worst, ok = _one_quantity(title, keys, a, b, unit)
            det[col], det[f"{col} (ref)"], det[f"Δ {col}"] = a, b, d
            bad |= (np.abs(d) > TOL[unit]) | (np.isnan(a) != np.isnan(b))
            rows.append({"table": title, "quantity": col, "unit": unit, "elements": len(keys),
                         "max_abs_diff": mx, "where": worst, "tolerance": TOL[unit], "ok": ok})
        det["match"] = ~bad
        details[title] = det

    # Totals: the two numbers the project asks for
    if "Result_Line" in refs and "Result_Transformer" in refs:
        rl, rt = pd.DataFrame(refs["Result_Line"]), pd.DataFrame(refs["Result_Transformer"])
        for q, col, unit in [("total P loss", "pl_mw", "MW"), ("total Q loss", "ql_mvar", "MVAR")]:
            theirs = float(rl[col].sum() + rt[col].sum())
            mine = float(result.totals["p_loss_mw" if col == "pl_mw" else "q_loss_mvar"])
            diff = abs(mine - theirs)
            rows.insert(0 if col == "pl_mw" else 1,
                        {"table": "Totals", "quantity": f"{q} ({mine:.4f} vs {theirs:.4f})", "unit": unit,
                         "elements": 1, "max_abs_diff": diff, "where": "", "tolerance": TOL[unit],
                         "ok": diff <= TOL[unit]})
    return Comparison(True, note, pd.DataFrame(rows), details)
