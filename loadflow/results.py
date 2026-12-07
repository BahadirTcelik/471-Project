"""Post-processing: everything that follows from the solved bus voltages.

Bus powers, slack and generator powers, branch flows, currents, loadings and losses.
Units follow the case format: MW, MVAR, kA, pu, degrees, percent.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .newton import SolverResult
from .ybus import SystemModel

SQRT3 = np.sqrt(3)


@dataclass
class LoadFlowResult:
    solver: SolverResult
    model: SystemModel
    bus: pd.DataFrame
    line: pd.DataFrame
    transformer: pd.DataFrame
    external_grid: pd.DataFrame
    generator: pd.DataFrame
    load: pd.DataFrame
    shunt: pd.DataFrame
    totals: dict
    violations: list[str] = field(default_factory=list)

    @property
    def converged(self) -> bool:
        return self.solver.converged


def compute_results(model: SystemModel, sol: SolverResult) -> LoadFlowResult:
    net, s_base = model.net, model.net.base_mva
    idx = net.bus_index()
    V = sol.V
    Vz = np.nan_to_num(V)                               # 0 on de-energized buses
    S_inj = Vz * np.conj(model.Ybus @ Vz) * s_base      # MVA injected into the network (shunts are part of Ybus)
    i_base_ka = s_base / (SQRT3 * model.base_kv)        # per-bus current base, kA

    # ---------------------------------------------------------------- loads / shunts
    loads = net["Load"]
    load_bus = loads["node"].map(idx).to_numpy(int)
    on = model.energized[load_bus]
    load_tab = pd.DataFrame({"id": loads["id"], "name": loads["name"], "node": loads["node"],
                             "p_mw": np.where(on, loads["p_mw"], 0.0),
                             "q_mvar": np.where(on, loads["q_mvar"], 0.0)})

    sh = net["Shunt"]
    sh_bus = sh["node"].map(idx).to_numpy(int)
    vm_sh = np.abs(Vz[sh_bus])
    scale = sh["sections"].to_numpy() * (model.base_kv[sh_bus] / sh["nom_u_kv"].to_numpy()) ** 2 * vm_sh**2
    shunt_tab = pd.DataFrame({"id": sh["id"], "name": sh["name"], "node": sh["node"],
                              "p_mw": sh["p_mw"].to_numpy() * scale,
                              "q_mvar": sh["q_mvar"].to_numpy() * scale,
                              "vm_pu": np.abs(V[sh_bus])})

    load_at = np.zeros(model.n, complex)
    np.add.at(load_at, load_bus, load_tab["p_mw"] + 1j * load_tab["q_mvar"])
    shunt_at = np.zeros(model.n, complex)
    np.add.at(shunt_at, sh_bus, shunt_tab["p_mw"] + 1j * shunt_tab["q_mvar"])

    # Total generation at each bus = network injection + load (shunt is already in S_inj)
    gen_at = S_inj + load_at

    # ---------------------------------------------------------------- slack and generators
    gens = net["Generator"]
    gen_bus = gens["node"].map(idx).to_numpy(int)
    n_gen_at = np.bincount(gen_bus, minlength=model.n)
    g_p = np.zeros(len(gens)); g_q = np.zeros(len(gens))
    for j, k in enumerate(gen_bus):
        if not model.energized[k]:
            continue
        if k == model.slack:          # generator on the slack bus: P set point, Q goes to the ext. grid
            g_p[j] = gens["p_mw"].iat[j]
        else:                         # PV bus: P set point; bus Q shared equally between its generators
            g_p[j] = gens["p_mw"].iat[j]
            g_q[j] = gen_at[k].imag / n_gen_at[k]
    gen_tab = pd.DataFrame({"id": gens["id"], "name": gens["name"], "node": gens["node"],
                            "p_mw": g_p, "q_mvar": g_q,
                            "vm_pu": np.abs(V[gen_bus]), "va_degree": np.rad2deg(np.angle(V[gen_bus])),
                            "min_q_mvar": gens["min_q_mvar"], "max_q_mvar": gens["max_q_mvar"]})

    eg = net["ExternalGrid"]
    s = model.slack
    eg_s = gen_at[s] - g_p[gen_bus == s].sum()
    eg_tab = pd.DataFrame({"id": eg["id"], "name": eg["name"], "node": eg["node"],
                           "p_mw": [eg_s.real], "q_mvar": [eg_s.imag]})

    # ---------------------------------------------------------------- buses
    nodes = net["Node"]
    S_cons = load_at + shunt_at - gen_at       # net consumed, same convention as Result_Node
    vm, va = np.abs(V), np.rad2deg(np.angle(V))
    bus_tab = pd.DataFrame({"id": nodes["id"], "name": nodes["name"], "type": model.bus_type,
                            "base_kv": model.base_kv, "vm_pu": vm, "va_degree": va,
                            "p_mw": np.where(model.energized, S_cons.real, np.nan),
                            "q_mvar": np.where(model.energized, S_cons.imag, np.nan),
                            "min_vm_pu": nodes["min_vm_pu"], "max_vm_pu": nodes["max_vm_pu"]})

    # ---------------------------------------------------------------- branches
    br = model.branches
    If = br.Yff * Vz[br.f] + br.Yft * Vz[br.t]
    It = br.Ytf * Vz[br.f] + br.Ytt * Vz[br.t]
    Sf = Vz[br.f] * np.conj(If) * s_base
    St = Vz[br.t] * np.conj(It) * s_base
    i_f = np.abs(If) * i_base_ka[br.f]
    i_t = np.abs(It) * i_base_ka[br.t]
    flows = pd.DataFrame({"kind": br.kind, "id": br.elem_id,
                          "pf": Sf.real, "qf": Sf.imag, "pt": St.real, "qt": St.imag,
                          "if": i_f, "it": i_t})

    def branch_table(kind, table, a, b, prefix_a, prefix_b):
        df = net[table]
        fl = flows[flows["kind"] == kind].set_index("id").reindex(df["id"])
        fl = fl.fillna(0.0)     # out-of-service / de-energized branches carry nothing
        out = pd.DataFrame({"id": df["id"].to_numpy(), "name": df["name"].to_numpy(),
                            a: df[a].to_numpy(), b: df[b].to_numpy(),
                            "in_service": df["in_service"].to_numpy()})
        out[f"p_{prefix_a}_mw"] = fl["pf"].to_numpy()
        out[f"q_{prefix_a}_mvar"] = fl["qf"].to_numpy()
        out[f"p_{prefix_b}_mw"] = fl["pt"].to_numpy()
        out[f"q_{prefix_b}_mvar"] = fl["qt"].to_numpy()
        out["pl_mw"] = out[f"p_{prefix_a}_mw"] + out[f"p_{prefix_b}_mw"]
        out["ql_mvar"] = out[f"q_{prefix_a}_mvar"] + out[f"q_{prefix_b}_mvar"]
        out[f"i_{prefix_a}_ka"] = fl["if"].to_numpy()
        out[f"i_{prefix_b}_ka"] = fl["it"].to_numpy()
        return out

    line_tab = branch_table("line", "Line", "from_node", "to_node", "from", "to")
    line_tab["i_ka"] = line_tab[["i_from_ka", "i_to_ka"]].max(axis=1)
    line_tab["loading_percent"] = line_tab["i_ka"] / net["Line"]["max_i_ka"].to_numpy() * 100

    tr_tab = branch_table("trafo", "Transformer", "hv_node", "lv_node", "hv", "lv")
    trd = net["Transformer"]
    tr_tab["loading_percent"] = np.maximum(tr_tab["i_hv_ka"] * trd["vn_hv_kv"].to_numpy(),
                                           tr_tab["i_lv_ka"] * trd["vn_lv_kv"].to_numpy()) \
        * SQRT3 / trd["sn_mva"].to_numpy() * 100

    # ---------------------------------------------------------------- totals
    p_loss = line_tab["pl_mw"].sum() + tr_tab["pl_mw"].sum()
    q_loss = line_tab["ql_mvar"].sum() + tr_tab["ql_mvar"].sum()
    gen_total = eg_s + complex(g_p.sum(), g_q.sum())
    totals = {
        "p_loss_mw": p_loss,
        "q_loss_mvar": q_loss,
        "p_generation_mw": gen_total.real,
        "q_generation_mvar": gen_total.imag,
        "p_load_mw": load_tab["p_mw"].sum(),
        "q_load_mvar": load_tab["q_mvar"].sum(),
        "p_shunt_mw": shunt_tab["p_mw"].sum(),
        "q_shunt_mvar": shunt_tab["q_mvar"].sum(),
        "p_slack_mw": eg_s.real,
        "q_slack_mvar": eg_s.imag,
        # Check: generation - load - shunt must equal the branch losses
        "p_balance_error_mw": gen_total.real - load_tab["p_mw"].sum() - shunt_tab["p_mw"].sum() - p_loss,
    }

    # ---------------------------------------------------------------- operating limit checks
    viol = []
    for r in bus_tab.itertuples(index=False):
        if np.isfinite(r.vm_pu) and (r.vm_pu < r.min_vm_pu - 1e-9 or r.vm_pu > r.max_vm_pu + 1e-9):
            viol.append(f"Voltage at {r.name}: {r.vm_pu:.4f} pu outside [{r.min_vm_pu}, {r.max_vm_pu}]")
    for r in line_tab.itertuples(index=False):
        if np.isfinite(r.loading_percent) and r.loading_percent > 100:
            viol.append(f"Line {r.id} ({r.from_node}–{r.to_node}) loaded {r.loading_percent:.1f} %")
    for r in tr_tab.itertuples(index=False):
        if np.isfinite(r.loading_percent) and r.loading_percent > 100:
            viol.append(f"Transformer {r.id} ({r.hv_node}–{r.lv_node}) loaded {r.loading_percent:.1f} %")
    for r in gen_tab.itertuples(index=False):
        if (np.isfinite(r.max_q_mvar) and r.q_mvar > r.max_q_mvar + 1e-6) or \
           (np.isfinite(r.min_q_mvar) and r.q_mvar < r.min_q_mvar - 1e-6):
            viol.append(f"Generator {r.id} at {r.node}: Q = {r.q_mvar:.2f} MVAR outside "
                        f"[{r.min_q_mvar:g}, {r.max_q_mvar:g}]")

    return LoadFlowResult(solver=sol, model=model, bus=bus_tab, line=line_tab, transformer=tr_tab,
                          external_grid=eg_tab, generator=gen_tab, load=load_tab, shunt=shunt_tab,
                          totals=totals, violations=viol)
