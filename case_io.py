"""Reading and writing case files in the EE471 JSON format.

In the file every table is stored column-wise:
    "Load": {"id": [0, 1], "node": ["Bus 2", "Bus 3"], "p_mw": [21.7, 94.2], ...}
Element i of a table is index i of every list, which is exactly a DataFrame column layout.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from .network import Network
from .schema import INPUT_TABLES, REQUIRED, RESULT_TABLES, SCHEMA

SUPPORTED_SCHEMA_VERSIONS = {"v2"}

_DTYPES = {int: "int64", float: "float64", bool: "bool", str: "object"}


class CaseFormatError(ValueError):
    """Raised when a case file does not follow the expected format."""


def load_case(path: str | Path) -> Network:
    path = Path(path)
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    except json.JSONDecodeError as e:
        raise CaseFormatError(f"{path.name}: not a valid JSON file ({e})") from None
    return case_from_dict(raw, source=path.name)


def case_from_dict(raw: dict, source: str = "case") -> Network:
    if not isinstance(raw, dict):
        raise CaseFormatError(f"{source}: the top level must be a JSON object")

    tables = {t: _read_table(raw, t, source) for t in INPUT_TABLES}

    if len(tables["Network"]) != 1:
        raise CaseFormatError(f"{source}: the Network table must have exactly one row")
    version = tables["Network"].at[0, "schema_version"]
    if version not in SUPPORTED_SCHEMA_VERSIONS:
        raise CaseFormatError(f"{source}: unsupported schema_version '{version}'")

    results = {t: pd.DataFrame(raw[t]) for t in RESULT_TABLES if t in raw}
    net = Network(tables, results)
    net.refresh_bus_types()
    return net


def save_case(net: Network, path: str | Path, include_reference_results: bool | None = None) -> None:
    """Write the network back to a JSON case file.

    Reference results are written only while they are still valid (i.e. the
    case has not been modified), unless include_reference_results says otherwise.
    """
    if include_reference_results is None:
        include_reference_results = net.reference_results_valid
    net.refresh_bus_types()

    out = {t: _table_to_columns(net.tables[t]) for t in INPUT_TABLES}
    if include_reference_results:
        for t, df in net.reference_results.items():
            out[t] = _table_to_columns(df)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------- helpers
def _read_table(raw: dict, table: str, source: str) -> pd.DataFrame:
    schema = SCHEMA[table]
    data = raw.get(table)
    if data is None:
        # Element tables may be missing (e.g. a case without shunts); Network and Node may not.
        if table in ("Network", "Node", "ExternalGrid"):
            raise CaseFormatError(f"{source}: table '{table}' is missing")
        data = {}
    if not isinstance(data, dict):
        raise CaseFormatError(f"{source}: table '{table}' must be an object of columns")

    lengths = {len(v) for v in data.values()}
    if len(lengths) > 1:
        raise CaseFormatError(f"{source}: columns of '{table}' have different lengths")
    n = lengths.pop() if lengths else 0

    columns = {}
    for col, (typ, default) in schema.items():
        if col in data:
            values = data[col]
        elif default is REQUIRED and n > 0:
            raise CaseFormatError(f"{source}: table '{table}' has no column '{col}'")
        else:
            values = [default] * n
        if typ is float:   # files mix ints and floats (e.g. 19 and 21.7); missing -> NaN
            values = [math.nan if v is None else float(v) for v in values]
        columns[col] = pd.Series(values, dtype=_DTYPES[typ])
    # Extra columns not in the schema are ignored on purpose.
    return pd.DataFrame(columns)


def _table_to_columns(df: pd.DataFrame) -> dict[str, list]:
    """DataFrame -> {column: list}, with JSON-friendly values (NaN -> null)."""
    out = {}
    for col in df.columns:
        values = df[col].tolist()   # tolist() gives plain Python int/float/bool/str
        out[col] = [None if isinstance(v, float) and math.isnan(v) else v for v in values]
    return out

