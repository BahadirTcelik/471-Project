"""Table definitions of the EE471 case format (see docs/EE471_Case_Data_Format.pdf).

Each input table is described column by column: (python type, default value).
A default of REQUIRED means the column must be present in the file and must be
given when a new element is added from the user interface.

This is the single place where the data format is described. The reader,
the writer, the editor and the validator all use it, so a format change only
needs to be made here.
"""

import math

REQUIRED = object()   # marker: no default, the value must be supplied
NAN = math.nan        # optional numeric limits that may be left empty

SCHEMA: dict[str, dict[str, tuple[type, object]]] = {
    "Network": {
        "schema_version": (str, "v2"),
        "name": (str, "Untitled"),
        "base_mva": (float, REQUIRED),
        "f_hz": (float, REQUIRED),
    },
    "Node": {
        "id": (int, REQUIRED),
        "name": (str, REQUIRED),
        "base_kv": (float, REQUIRED),
        "node_type": (str, "b"),
        "bus_type": (str, "pq"),      # derived from connected elements, see Network.refresh_bus_types
        "min_vm_pu": (float, 0.9),
        "max_vm_pu": (float, 1.1),
        "in_service": (bool, True),
    },
    "ExternalGrid": {
        "id": (int, REQUIRED),
        "node": (str, REQUIRED),
        "vm_pu": (float, 1.0),
        "va_degree": (float, 0.0),
        "min_p_mw": (float, NAN),
        "max_p_mw": (float, NAN),
        "min_q_mvar": (float, NAN),
        "max_q_mvar": (float, NAN),
        "name": (str, ""),
    },
    "Generator": {
        "id": (int, REQUIRED),
        "node": (str, REQUIRED),
        "p_mw": (float, REQUIRED),
        "vm_pu": (float, 1.0),
        "min_p_mw": (float, NAN),
        "max_p_mw": (float, NAN),
        "min_q_mvar": (float, NAN),
        "max_q_mvar": (float, NAN),
        "name": (str, ""),
    },
    "Load": {
        "id": (int, REQUIRED),
        "node": (str, REQUIRED),
        "p_mw": (float, REQUIRED),
        "q_mvar": (float, REQUIRED),
        "name": (str, ""),
    },
    "Shunt": {
        "id": (int, REQUIRED),
        "node": (str, REQUIRED),
        "p_mw": (float, 0.0),
        "q_mvar": (float, REQUIRED),
        "nom_u_kv": (float, REQUIRED),
        "sections": (int, 1),
        "maximum_sections": (int, 1),
        "name": (str, ""),
    },
    "Line": {
        "id": (int, REQUIRED),
        "from_node": (str, REQUIRED),
        "to_node": (str, REQUIRED),
        "length_km": (float, 1.0),
        "r_ohm_per_km": (float, REQUIRED),
        "x_ohm_per_km": (float, REQUIRED),
        "c_nf_per_km": (float, 0.0),
        "g_us_per_km": (float, 0.0),
        "max_i_ka": (float, NAN),
        "in_service": (bool, True),
        "name": (str, ""),
    },
    "Transformer": {
        "id": (int, REQUIRED),
        "hv_node": (str, REQUIRED),
        "lv_node": (str, REQUIRED),
        "sn_mva": (float, REQUIRED),
        "vn_hv_kv": (float, REQUIRED),
        "vn_lv_kv": (float, REQUIRED),
        "vk_percent": (float, REQUIRED),
        "vkr_percent": (float, 0.0),
        "pfe_kw": (float, 0.0),
        "i0_percent": (float, 0.0),
        "shift_degree": (float, 0.0),
        "tap_side": (str, "hv"),
        "tap_pos": (int, 0),
        "tap_neutral": (int, 0),
        "min_tap": (int, 0),
        "max_tap": (int, 0),
        "tap_step_percent": (float, 0.0),
        "tap_step_degree": (float, 0.0),
        "tap_changer_type": (str, "ratio"),
        "in_service": (bool, True),
        "name": (str, ""),
    },
}

INPUT_TABLES = list(SCHEMA)          # in file order
ELEMENT_TABLES = INPUT_TABLES[2:]    # everything that connects to buses

RESULT_TABLES = [
    "Result_Node", "Result_Line", "Result_Transformer", "Result_ExternalGrid",
    "Result_Generator", "Result_Load", "Result_Shunt",
]

# Columns that hold the *name* of a bus (references between tables use names, not ids).
NODE_REFERENCES: dict[str, list[str]] = {
    "ExternalGrid": ["node"],
    "Generator": ["node"],
    "Load": ["node"],
    "Shunt": ["node"],
    "Line": ["from_node", "to_node"],
    "Transformer": ["hv_node", "lv_node"],
}
