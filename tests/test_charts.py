"""Voltage profile charts (built off-screen, no window needed)."""

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtCharts")

from PySide6.QtWidgets import QApplication  # noqa: E402

from gui.charts import angle_profile_chart, bus_tooltip, profile_frame, voltage_profile_chart  # noqa: E402
from loadflow import load_case  # noqa: E402
from loadflow.solver import run_load_flow  # noqa: E402

CASES = Path(__file__).parent.parent / "cases" / "json"
app = QApplication.instance() or QApplication([])


def ieee14_result(isolate_bus8=False):
    net = load_case(CASES / "ieee14.json")
    if isolate_bus8:                       # Bus 8 hangs on one transformer from Bus 7
        tr = net["Transformer"]
        tid = int(tr.loc[(tr.hv_node == "Bus 7") & (tr.lv_node == "Bus 8"), "id"].iloc[0])
        net.update_element("Transformer", tid, in_service=False)
    return run_load_flow(net)


def test_buses_outside_their_limits_are_red():
    chart, (ok, bad) = voltage_profile_chart(ieee14_result())
    assert ok.count() + bad.count() == 14
    assert sorted(p.x() for p in bad.points()) == [6, 7, 8]       # above 1.06 pu in the given case
    assert "(3)" in bad.name()


def test_angle_chart_has_every_bus():
    chart, (dots,) = angle_profile_chart(ieee14_result())
    assert dots.count() == 14
    assert dots.points()[0].y() == pytest.approx(0.0)             # slack angle


def test_de_energized_bus_is_left_out_and_said_so():
    res = ieee14_result(isolate_bus8=True)
    _, (ok, bad) = voltage_profile_chart(res)
    assert ok.count() + bad.count() == 13
    assert 8 not in [p.x() for p in ok.points() + bad.points()]
    assert "de-energized" in bus_tooltip(profile_frame(res).iloc[7])


def test_tooltip_shows_name_values_and_violation():
    text = bus_tooltip(profile_frame(ieee14_result()).iloc[7])
    assert text.startswith("Bus 8") and "1.0900 pu" in text and "OUTSIDE LIMITS" in text
