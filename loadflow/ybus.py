"""Per-unit system model: bus admittance matrix, branch admittances, specified injections.

Everything here is in per unit on S_base = Network.base_mva and V_base = Node.base_kv.
Bus numbers are row positions in the Node table (Network.bus_index()).

Branch model (used for both lines and transformers): the current entering the branch
at each end is
    I_f = Yff * V_f + Yft * V_t
    I_t = Ytf * V_f + Ytt * V_t
so the four numbers Yff, Yft, Ytf, Ytt fully describe a branch. They are added into
Ybus and are reused later to compute branch flows and losses.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from .network import Network


@dataclass
class Branches:
    """All in-service branches between energized buses, as parallel arrays."""
    kind: np.ndarray      # "line" or "trafo"
    elem_id: np.ndarray   # id in the Line / Transformer table
    f: np.ndarray         # from bus (line) or HV bus (transformer), bus number
    t: np.ndarray         # to bus (line) or LV bus (transformer), bus number
    Yff: np.ndarray
    Yft: np.ndarray
    Ytf: np.ndarray
    Ytt: np.ndarray
    ys: np.ndarray        # series admittance of the π-model (pu)
    ysh: np.ndarray       # shunt admittance at EACH end of the π-model (pu)
    tap: np.ndarray       # complex ratio t of the ideal transformer on the f side (1 for lines)


@dataclass
class SystemModel:
    net: Network
    names: list[str]            # bus names, index = bus number
    base_kv: np.ndarray
    bus_type: np.ndarray        # "slack" / "pv" / "pq" per bus
    energized: np.ndarray       # bool: in service AND connected to the slack
    slack: int                  # bus number of the slack
    pv: np.ndarray              # energized PV bus numbers
    pq: np.ndarray              # energized PQ bus numbers
    Ybus: sp.csr_matrix         # includes lines, transformers and shunts
    branches: Branches
    Sspec: np.ndarray           # specified injection (generation - load) in pu, per bus
    Vset: np.ndarray            # voltage magnitude set points (slack / PV), 1.0 elsewhere
    va_slack_rad: float
    y_shunt_bus: np.ndarray     # shunt admittance per bus (pu), already included in Ybus
    warnings: list[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.names)


# ------------------------------------------------------------------ element models
def line_admittances(r_ohm, x_ohm, g_s, b_s, z_base):
    """π-model of a line. Inputs are total (not per km) values in ohm / siemens.

    Returns (y_series, y_shunt_half) in per unit; y_shunt_half sits at each end.
    """
    y_series = 1.0 / ((r_ohm + 1j * x_ohm) / z_base)
    y_shunt_half = (g_s + 1j * b_s) * z_base / 2.0
    return y_series, y_shunt_half


def transformer_admittances(tr, s_base, kv_hv_bus, kv_lv_bus):
    """Two-winding transformer → (y_series, y_shunt, t) in per unit.

    Model (data format document, section 2.8): ideal transformer t:1 on the HV side,
    then a T-circuit z_k/2 – Y_m – z_k/2, all referred to the LV side. The T-circuit is
    converted to an equivalent π-circuit (star–delta) so that every branch has the same
    form: y_series between the two ends, y_shunt to ground at each end
    (both on the LV side of the ideal transformer).
    """
    sn, vn_hv, vn_lv = tr["sn_mva"], tr["vn_hv_kv"], tr["vn_lv_kv"]
    ratio_lv = (vn_lv / kv_lv_bus) ** 2      # rated LV voltage vs. LV bus base

    # Series short-circuit impedance
    z_k = tr["vk_percent"] / 100 * (s_base / sn) * ratio_lv
    r_k = tr["vkr_percent"] / 100 * (s_base / sn) * ratio_lv
    x_k = np.sqrt(max(z_k**2 - r_k**2, 0.0))
    zk = r_k + 1j * x_k

    # Magnetizing admittance (always inductive, sign of i0 ignored)
    y_m = abs(tr["i0_percent"]) / 100 * (sn / s_base) / ratio_lv
    g_m = tr["pfe_kw"] / 1000 / s_base / ratio_lv
    b_m = np.sqrt(max(y_m**2 - g_m**2, 0.0))
    Ym = g_m - 1j * b_m

    # T → π
    if abs(Ym) == 0:
        z_series, y_shunt = zk, 0.0
    else:
        z_a, z_m = zk / 2, 1 / Ym
        z_series = (z_a**2 + 2 * z_a * z_m) / z_m
        y_shunt = 1 / (z_a + 2 * z_m)

    # Off-nominal turns ratio (tap position + rated voltage vs. bus base mismatch + phase shift)
    n_tap = 1 + (tr["tap_pos"] - tr["tap_neutral"]) * tr["tap_step_percent"] / 100
    v_hv = vn_hv * n_tap if tr["tap_side"] == "hv" else vn_hv
    v_lv = vn_lv * n_tap if tr["tap_side"] == "lv" else vn_lv
    t = (v_hv / kv_hv_bus) / (v_lv / kv_lv_bus) * np.exp(1j * np.deg2rad(tr["shift_degree"]))

    return 1 / z_series, y_shunt, t


def transformer_branch(y_series, y_shunt, t):
    """Yff, Yft, Ytf, Ytt of a transformer with ideal t:1 on the HV (f) side.

    Derivation: the internal node behind the ideal transformer has voltage V_hv / t.
      I_int = (y_s + y_sh) V_hv/t - y_s V_lv,   I_hv = I_int / conj(t)   (power is conserved)
      I_lv  = -y_s V_hv/t + (y_s + y_sh) V_lv
    """
    return ((y_series + y_shunt) / abs(t) ** 2,
            -y_series / np.conj(t),
            -y_series / t,
            y_series + y_shunt)


# ------------------------------------------------------------------ system model
def build_model(net: Network) -> SystemModel:
    errors, warnings = net.validate()
    if errors:
        raise ValueError("The network is not valid:\n" + "\n".join(errors))

    nodes = net["Node"]
    idx = net.bus_index()
    names = nodes["name"].tolist()
    nb = len(names)
    s_base = net.base_mva
    kv = nodes["base_kv"].to_numpy(float)
    bus_on = nodes["in_service"].to_numpy(bool)
    types = net.derive_bus_types()
    bus_type = np.array([types[n] for n in names])

    # ---- branches
    kind, eid, f, t, yff, yft, ytf, ytt = [], [], [], [], [], [], [], []
    ysl, yshl, tapl = [], [], []

    for ln in net["Line"].itertuples(index=False):
        i, j = idx[ln.from_node], idx[ln.to_node]
        if not (ln.in_service and bus_on[i] and bus_on[j]):
            continue
        if kv[i] != kv[j]:
            warnings.append(f"Line {ln.id}: buses have different base_kv, using the from-bus base")
        z_base = kv[i] ** 2 / s_base
        L = ln.length_km
        ys, ysh = line_admittances(ln.r_ohm_per_km * L, ln.x_ohm_per_km * L,
                                   ln.g_us_per_km * 1e-6 * L,
                                   2 * np.pi * net.f_hz * ln.c_nf_per_km * 1e-9 * L, z_base)
        kind.append("line"); eid.append(ln.id); f.append(i); t.append(j)
        yff.append(ys + ysh); yft.append(-ys); ytf.append(-ys); ytt.append(ys + ysh)
        ysl.append(ys); yshl.append(ysh); tapl.append(1.0)

    for _, tr in net["Transformer"].iterrows():
        h, l = idx[tr["hv_node"]], idx[tr["lv_node"]]
        if not (tr["in_service"] and bus_on[h] and bus_on[l]):
            continue
        ys, ysh, tap = transformer_admittances(tr, s_base, kv[h], kv[l])
        a, b, c, d = transformer_branch(ys, ysh, tap)
        kind.append("trafo"); eid.append(tr["id"]); f.append(h); t.append(l)
        yff.append(a); yft.append(b); ytf.append(c); ytt.append(d)
        ysl.append(ys); yshl.append(ysh); tapl.append(tap)

    br = Branches(np.array(kind), np.array(eid, int), np.array(f, int), np.array(t, int),
                  np.array(yff, complex), np.array(yft, complex),
                  np.array(ytf, complex), np.array(ytt, complex),
                  np.array(ysl, complex), np.array(yshl, complex), np.array(tapl, complex))

    # ---- islands: only buses connected to the slack can be solved
    slack = idx[net["ExternalGrid"].at[0, "node"]]
    graph = sp.coo_matrix((np.ones(len(br.f)), (br.f, br.t)), shape=(nb, nb))
    _, label = connected_components(graph, directed=False)
    energized = bus_on & (label == label[slack])
    dead = [names[k] for k in range(nb) if bus_on[k] and not energized[k]]
    if dead:
        warnings.append(f"{len(dead)} bus(es) not connected to the slack, left de-energized: "
                        + ", ".join(dead[:10]) + (" ..." if len(dead) > 10 else ""))

    keep = energized[br.f] & energized[br.t]
    br = Branches(*(arr[keep] for arr in vars(br).values()))

    # ---- shunts (constant admittance, added to the Ybus diagonal)
    y_shunt_bus = np.zeros(nb, complex)
    for sh in net["Shunt"].itertuples(index=False):
        k = idx[sh.node]
        if energized[k]:
            # S = |V|^2 * conj(y)  ->  y = conj(S) / |V|^2 ; rated voltage in pu = nom_u_kv / base_kv
            y_shunt_bus[k] += sh.sections * (sh.p_mw - 1j * sh.q_mvar) / s_base / (sh.nom_u_kv / kv[k]) ** 2

    # ---- Ybus = sum of branch stamps + shunts
    rows = np.concatenate([br.f, br.f, br.t, br.t, np.arange(nb)])
    cols = np.concatenate([br.f, br.t, br.f, br.t, np.arange(nb)])
    vals = np.concatenate([br.Yff, br.Yft, br.Ytf, br.Ytt, y_shunt_bus])
    Ybus = sp.coo_matrix((vals, (rows, cols)), shape=(nb, nb)).tocsr()   # duplicates (parallel branches) are summed

    # ---- specified injections and voltage set points
    Sspec = np.zeros(nb, complex)
    Vset = np.ones(nb)
    for g in net["Generator"].itertuples(index=False):
        k = idx[g.node]
        Sspec[k] += g.p_mw / s_base
        if bus_type[k] == "pv":
            Vset[k] = g.vm_pu
    for ld in net["Load"].itertuples(index=False):
        Sspec[idx[ld.node]] -= (ld.p_mw + 1j * ld.q_mvar) / s_base
    eg = net["ExternalGrid"].iloc[0]
    Vset[slack] = eg["vm_pu"]

    numbers = np.arange(nb)
    pv = numbers[(bus_type == "pv") & energized]
    pq = numbers[(bus_type == "pq") & energized]

    return SystemModel(net=net, names=names, base_kv=kv, bus_type=bus_type, energized=energized,
                       slack=slack, pv=pv, pq=pq, Ybus=Ybus, branches=br, Sspec=Sspec, Vset=Vset,
                       va_slack_rad=np.deg2rad(eg["va_degree"]), y_shunt_bus=y_shunt_bus,
                       warnings=warnings)
