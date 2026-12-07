"""In-memory power system model.

A Network holds one pandas DataFrame per input table (Node, Line, ...), exactly
in the column layout of the case file. The user interface edits these tables
through add_element / update_element / remove_element, and the solver reads
them to build Ybus. Reference results from the file (Result_* tables) are kept
separately and are marked invalid as soon as the system is modified.
"""

from __future__ import annotations

import copy
import math

import pandas as pd

from .schema import ELEMENT_TABLES, NODE_REFERENCES, REQUIRED, SCHEMA


class NetworkError(ValueError):
    """Raised when an edit would make the network inconsistent."""


class Network:
    def __init__(self, tables: dict[str, pd.DataFrame],
                 reference_results: dict[str, pd.DataFrame] | None = None):
        self.tables = tables
        self.reference_results = reference_results or {}
        # Reference results describe the case *as given*. Any edit invalidates them.
        self.reference_results_valid = bool(self.reference_results)

    # ------------------------------------------------------------------ basics
    def __getitem__(self, table: str) -> pd.DataFrame:
        return self.tables[table]

    @property
    def name(self) -> str:
        return str(self.tables["Network"].at[0, "name"])

    @property
    def base_mva(self) -> float:
        return float(self.tables["Network"].at[0, "base_mva"])

    @property
    def f_hz(self) -> float:
        return float(self.tables["Network"].at[0, "f_hz"])

    def copy(self) -> "Network":
        return copy.deepcopy(self)

    def bus_names(self) -> list[str]:
        return self.tables["Node"]["name"].tolist()

    def bus_index(self) -> dict[str, int]:
        """Bus name -> row position in the Node table (0 ... n_bus-1).

        This position is the bus number used in Ybus, V, the Jacobian, etc.
        """
        return {name: i for i, name in enumerate(self.tables["Node"]["name"])}

    # ------------------------------------------------------------ bus types
    def derive_bus_types(self) -> dict[str, str]:
        """Load flow type of every bus, derived from what is connected to it.

        slack: the bus has the ExternalGrid
        pv:    the bus has a Generator (and is not the slack)
        pq:    everything else
        The bus_type column of the file is not trusted: after the user adds or
        removes a generator, the type of that bus changes.
        """
        types = {name: "pq" for name in self.bus_names()}
        for bus in self.tables["Generator"]["node"]:
            types[bus] = "pv"
        for bus in self.tables["ExternalGrid"]["node"]:
            types[bus] = "slack"     # slack wins if a generator is on the same bus
        return types

    def refresh_bus_types(self) -> None:
        """Write the derived types back into Node.bus_type (shown in the UI, saved to file)."""
        types = self.derive_bus_types()
        self.tables["Node"]["bus_type"] = self.tables["Node"]["name"].map(types)

    # ------------------------------------------------------------- editing
    def next_id(self, table: str) -> int:
        ids = self.tables[table]["id"]
        return 0 if ids.empty else int(ids.max()) + 1

    def add_element(self, table: str, **values) -> int:
        """Append a new row to `table`. Missing optional fields get their defaults.

        Returns the id of the new element.
        """
        schema = SCHEMA[table]
        unknown = set(values) - set(schema)
        if unknown:
            raise NetworkError(f"{table}: unknown field(s) {sorted(unknown)}")

        values.setdefault("id", self.next_id(table))
        row = {}
        for col, (typ, default) in schema.items():
            if col in values:
                row[col] = _convert(values[col], typ, table, col)
            elif default is REQUIRED:
                raise NetworkError(f"{table}: field '{col}' is required")
            else:
                row[col] = default
        if table != "Network" and not row.get("name"):
            row["name"] = f"{table} {row['id']}"

        if row["id"] in set(self.tables[table]["id"]):
            raise NetworkError(f"{table}: id {row['id']} already exists")
        if table == "Node" and row["name"] in set(self.bus_names()):
            raise NetworkError(f"Node: a bus named '{row['name']}' already exists")
        self._check_references(table, row)

        df = self.tables[table]
        new = pd.DataFrame([row]).astype(df.dtypes.to_dict())
        self.tables[table] = pd.concat([df, new], ignore_index=True)
        self._modified()
        return row["id"]

    def update_element(self, table: str, elem_id: int, **values) -> None:
        """Change one or more fields of an existing element."""
        df = self.tables[table]
        pos = self._position(table, elem_id)
        schema = SCHEMA[table]
        new = {}
        for col, val in values.items():
            if col not in schema:
                raise NetworkError(f"{table}: unknown field '{col}'")
            if col == "id":
                raise NetworkError("ids cannot be changed")
            new[col] = _convert(val, schema[col][0], table, col)

        row = df.iloc[pos].to_dict() | new
        self._check_references(table, row)

        # Renaming a bus: every element referring to the old name must follow.
        if table == "Node" and "name" in new:
            old = df.at[pos, "name"]
            if new["name"] != old:
                if new["name"] in set(self.bus_names()):
                    raise NetworkError(f"Node: a bus named '{new['name']}' already exists")
                for t, cols in NODE_REFERENCES.items():
                    for c in cols:
                        self.tables[t][c] = self.tables[t][c].replace(old, new["name"])

        for col, val in new.items():
            df.at[pos, col] = val
        self._modified()

    def remove_element(self, table: str, elem_id: int) -> None:
        """Delete an element. A bus can only be deleted when nothing is connected to it."""
        pos = self._position(table, elem_id)
        if table == "Node":
            name = self.tables["Node"].at[pos, "name"]
            users = self.elements_at_bus(name)
            if users:
                listed = ", ".join(f"{t} {i}" for t, i in users)
                raise NetworkError(f"Bus '{name}' is still used by: {listed}")
        self.tables[table] = self.tables[table].drop(index=pos).reset_index(drop=True)
        self._modified()

    def elements_at_bus(self, bus: str) -> list[tuple[str, int]]:
        """All (table, id) pairs connected to the given bus."""
        found = []
        for table, cols in NODE_REFERENCES.items():
            df = self.tables[table]
            mask = pd.Series(False, index=df.index)
            for c in cols:
                mask |= df[c] == bus
            found += [(table, int(i)) for i in df.loc[mask, "id"]]
        return found

    # ---------------------------------------------------------- validation
    def validate(self) -> tuple[list[str], list[str]]:
        """Check the network before solving.

        Returns (errors, warnings). Errors make a load flow impossible or
        meaningless; warnings are shown to the user but do not block the run.
        """
        errors: list[str] = []
        warnings: list[str] = []

        if self.base_mva <= 0:
            errors.append("Network: base_mva must be positive")
        if self.f_hz <= 0:
            errors.append("Network: f_hz must be positive")

        nodes = self.tables["Node"]
        if nodes.empty:
            errors.append("Node: the network has no buses")
        if nodes["name"].duplicated().any():
            errors.append(f"Node: duplicate bus names {nodes.loc[nodes['name'].duplicated(), 'name'].tolist()}")
        if (nodes["base_kv"] <= 0).any():
            errors.append("Node: base_kv must be positive")

        for table in ["Node", *ELEMENT_TABLES]:
            ids = self.tables[table]["id"]
            if ids.duplicated().any():
                errors.append(f"{table}: duplicate ids {ids[ids.duplicated()].tolist()}")

        bus_set = set(nodes["name"])
        bus_in_service = dict(zip(nodes["name"], nodes["in_service"]))
        for table, cols in NODE_REFERENCES.items():
            df = self.tables[table]
            for c in cols:
                for elem_id, bus in zip(df["id"], df[c]):
                    if bus not in bus_set:
                        errors.append(f"{table} {elem_id}: {c} '{bus}' does not exist")
                    elif not bus_in_service[bus]:
                        warnings.append(f"{table} {elem_id}: connected to out-of-service bus '{bus}' (ignored)")

        eg = self.tables["ExternalGrid"]
        if len(eg) != 1:
            errors.append(f"ExternalGrid: exactly one slack is supported, found {len(eg)}")
        elif eg.at[0, "node"] in bus_in_service and not bus_in_service[eg.at[0, "node"]]:
            errors.append("ExternalGrid: the slack bus is out of service")

        gens = self.tables["Generator"]
        both = set(gens["node"]) & set(eg["node"])
        for bus in both:
            warnings.append(f"Generator at slack bus '{bus}': its voltage set point is ignored, "
                            f"the ExternalGrid set point is used")
        dup = gens["node"][gens["node"].duplicated()]
        for bus in set(dup):
            vms = set(gens.loc[gens["node"] == bus, "vm_pu"])
            if len(vms) > 1:
                errors.append(f"Generator: different vm_pu set points on bus '{bus}': {sorted(vms)}")

        for vm, label in [(eg["vm_pu"], "ExternalGrid"), (gens["vm_pu"], "Generator")]:
            if (vm <= 0).any():
                errors.append(f"{label}: vm_pu must be positive")

        # Limits given the wrong way round. Generator Q limits are used by the Q-limit option, so
        # they are an error; the other limits are not used by the load flow, so only a warning.
        # A missing limit (NaN) never compares as greater, so it passes.
        for label, df in [("Generator", gens), ("ExternalGrid", eg)]:
            for _, g in df.iterrows():
                for lo, hi, unit in [("min_q_mvar", "max_q_mvar", "MVAR"), ("min_p_mw", "max_p_mw", "MW")]:
                    if g[lo] > g[hi]:
                        text = (f"{label} {g['id']}: {lo} ({g[lo]:g} {unit}) is greater than "
                                f"{hi} ({g[hi]:g} {unit})")
                        (errors if label == "Generator" and unit == "MVAR" else warnings).append(text)

        lines = self.tables["Line"]
        for _, ln in lines.iterrows():
            if ln["from_node"] == ln["to_node"]:
                errors.append(f"Line {ln['id']}: from_node and to_node are the same bus")
            if ln["length_km"] <= 0:
                errors.append(f"Line {ln['id']}: length_km must be positive")
            if ln["r_ohm_per_km"] == 0 and ln["x_ohm_per_km"] == 0:
                errors.append(f"Line {ln['id']}: zero series impedance")

        kv = dict(zip(nodes["name"], nodes["base_kv"]))
        for _, tr in self.tables["Transformer"].iterrows():
            tid = tr["id"]
            if tr["hv_node"] == tr["lv_node"]:
                errors.append(f"Transformer {tid}: hv_node and lv_node are the same bus")
            if tr["sn_mva"] <= 0 or tr["vn_hv_kv"] <= 0 or tr["vn_lv_kv"] <= 0:
                errors.append(f"Transformer {tid}: sn_mva, vn_hv_kv and vn_lv_kv must be positive")
            if tr["vk_percent"] <= 0:
                errors.append(f"Transformer {tid}: vk_percent must be positive")
            if tr["vkr_percent"] < 0 or tr["vkr_percent"] > tr["vk_percent"]:
                errors.append(f"Transformer {tid}: need 0 <= vkr_percent <= vk_percent")
            if tr["tap_side"] not in ("hv", "lv"):
                errors.append(f"Transformer {tid}: tap_side must be 'hv' or 'lv'")
            if not tr["min_tap"] <= tr["tap_pos"] <= tr["max_tap"]:
                warnings.append(f"Transformer {tid}: tap_pos {tr['tap_pos']} outside [{tr['min_tap']}, {tr['max_tap']}]")
            if tr["hv_node"] in kv and tr["lv_node"] in kv and kv[tr["hv_node"]] < kv[tr["lv_node"]]:
                warnings.append(f"Transformer {tid}: hv_node has a lower base_kv than lv_node")

        return errors, warnings

    # ------------------------------------------------------------- summary
    def summary(self) -> str:
        counts = {t: len(self.tables[t]) for t in ["Node", *ELEMENT_TABLES]}
        types = self.derive_bus_types().values()
        return (f"{self.name}: base {self.base_mva:g} MVA, {self.f_hz:g} Hz | "
                + ", ".join(f"{t}={n}" for t, n in counts.items())
                + f" | slack={list(types).count('slack')}, pv={list(types).count('pv')}, "
                  f"pq={list(types).count('pq')}")

    # ------------------------------------------------------------ helpers
    def _position(self, table: str, elem_id: int) -> int:
        if table == "Network":        # single row, no id column
            return 0
        hits = self.tables[table].index[self.tables[table]["id"] == elem_id]
        if len(hits) == 0:
            raise NetworkError(f"{table}: no element with id {elem_id}")
        return int(hits[0])

    def _check_references(self, table: str, row: dict) -> None:
        buses = set(self.bus_names())
        for col in NODE_REFERENCES.get(table, []):
            if row[col] not in buses:
                raise NetworkError(f"{table}: {col} '{row[col]}' is not an existing bus")

    def _modified(self) -> None:
        self.reference_results_valid = False
        self.refresh_bus_types()


def _convert(value, typ: type, table: str, col: str):
    """Convert a user/file value to the column type, with a readable error."""
    try:
        if typ is bool:
            if isinstance(value, str):
                v = value.strip().lower()
                if v in ("true", "1", "yes", "evet"):
                    return True
                if v in ("false", "0", "no", "hayır", "hayir"):
                    return False
                raise ValueError
            return bool(value)
        if typ is int:
            f = float(value)
            if not f.is_integer():
                raise ValueError
            return int(f)
        if typ is float:
            if value is None or (isinstance(value, str) and value.strip() == ""):
                return math.nan
            return float(value)
        return str(value)
    except (TypeError, ValueError):
        raise NetworkError(f"{table}.{col}: '{value}' is not a valid {typ.__name__}") from None
