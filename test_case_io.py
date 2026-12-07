"""Day 1 tests: every provided case is read correctly, saved without loss and edited safely."""

import json
from pathlib import Path

import pytest

from loadflow import NetworkError, load_case, save_case

CASES = Path(__file__).parent.parent / "cases" / "json"

# Element counts from the course README (generators exclude the external grid).
EXPECTED = {
    "ieee14":  dict(Node=14,  Generator=4,  Load=11,  Shunt=1,  Line=15,  Transformer=5),
    "ieee30":  dict(Node=30,  Generator=5,  Load=21,  Shunt=2,  Line=34,  Transformer=7),
    "ieee57":  dict(Node=57,  Generator=6,  Load=42,  Shunt=3,  Line=63,  Transformer=17),
    "ieee118": dict(Node=118, Generator=53, Load=99,  Shunt=14, Line=173, Transformer=13),
    "ieee300": dict(Node=300, Generator=68, Load=201, Shunt=29, Line=283, Transformer=128),
}


@pytest.mark.parametrize("case", EXPECTED)
def test_counts(case):
    net = load_case(CASES / f"{case}.json")
    for table, n in EXPECTED[case].items():
        assert len(net[table]) == n, table
    assert len(net["ExternalGrid"]) == 1


@pytest.mark.parametrize("case", EXPECTED)
def test_valid_and_bus_types_match_file(case):
    raw = json.loads((CASES / f"{case}.json").read_text())
    net = load_case(CASES / f"{case}.json")
    errors, _ = net.validate()
    assert errors == []
    # Our derived bus types must agree with the bus_type column of the file.
    assert net["Node"]["bus_type"].tolist() == raw["Node"]["bus_type"]


@pytest.mark.parametrize("case", EXPECTED)
def test_round_trip(case, tmp_path):
    src = CASES / f"{case}.json"
    save_case(load_case(src), tmp_path / "out.json")
    original = json.loads(src.read_text())
    saved = json.loads((tmp_path / "out.json").read_text())
    assert saved.keys() == original.keys()
    for table in original:
        for col, values in original[table].items():
            if values and isinstance(values[0], (int, float)) and not isinstance(values[0], bool):
                assert saved[table][col] == pytest.approx(values), f"{table}.{col}"
            else:
                assert saved[table][col] == values, f"{table}.{col}"


def test_reference_results_invalid_after_edit():
    net = load_case(CASES / "ieee14.json")
    assert net.reference_results_valid
    net.update_element("Load", 0, p_mw=30)
    assert net["Load"].at[0, "p_mw"] == 30
    assert not net.reference_results_valid


def test_add_generator_changes_bus_type():
    net = load_case(CASES / "ieee14.json")
    assert net.derive_bus_types()["Bus 14"] == "pq"
    gid = net.add_element("Generator", node="Bus 14", p_mw=10, vm_pu=1.02)
    assert gid == 4
    assert net["Node"].set_index("name").at["Bus 14", "bus_type"] == "pv"
    net.remove_element("Generator", gid)
    assert net["Node"].set_index("name").at["Bus 14", "bus_type"] == "pq"


def test_add_line_and_bus():
    net = load_case(CASES / "ieee14.json")
    net.add_element("Node", name="Bus 15", base_kv=135)
    lid = net.add_element("Line", from_node="Bus 14", to_node="Bus 15",
                          r_ohm_per_km=5.0, x_ohm_per_km=15.0)
    assert lid == 15
    assert net.validate()[0] == []


def test_bad_edits_are_rejected():
    net = load_case(CASES / "ieee14.json")
    with pytest.raises(NetworkError):
        net.add_element("Load", node="Bus 99", p_mw=1, q_mvar=1)        # bus does not exist
    with pytest.raises(NetworkError):
        net.add_element("Load", node="Bus 2", p_mw=1)                   # q_mvar missing
    with pytest.raises(NetworkError):
        net.update_element("Line", 0, r_ohm_per_km="abc")               # not a number
    with pytest.raises(NetworkError):
        net.remove_element("Node", 1)                                   # Bus 2 still in use
    with pytest.raises(NetworkError):
        net.add_element("Node", name="Bus 1", base_kv=135)              # duplicate name


def test_rename_bus_updates_references():
    net = load_case(CASES / "ieee14.json")
    net.update_element("Node", 1, name="Gen Bus 2")
    assert "Gen Bus 2" in net["Generator"]["node"].tolist()
    assert "Bus 2" not in net["Line"]["from_node"].tolist()
    assert net.validate()[0] == []
