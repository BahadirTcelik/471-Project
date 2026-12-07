"""Network diagram: automatic layout (pure Python) and the Qt drawing (off-screen)."""

import os
from pathlib import Path

import pytest

from gui.diagram_layout import DOWN_ZONE, GAP, GEN_ZONE, LABEL, LOAD_ZONE, ROW_H, SAME_ZONE, build_layout
from loadflow import load_case
from loadflow.solver import run_load_flow

CASES = Path(__file__).parent.parent / "cases" / "json"
ALL = ["ieee14", "ieee30", "ieee57", "ieee118", "ieee300"]


@pytest.mark.parametrize("case", ALL)
def test_layout_is_complete_and_orthogonal(case):
    net = load_case(CASES / f"{case}.json")
    L = build_layout(net)
    assert set(L.buses) == set(net["Node"]["name"])
    assert L.buses[L.slack].row == 0
    assert len(L.branches) == len(net["Line"]) + len(net["Transformer"])
    for br in L.branches:
        a, b = L.buses[br.a], L.buses[br.b]
        assert abs(a.row - b.row) <= 1                      # never across a bus bar row
        pts = br.points
        for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
            assert abs(x1 - x2) < 1e-9 or abs(y1 - y2) < 1e-9   # right angles only
        for x, y in (pts[0], pts[-1]):
            on = [bx for bx in (a, b) if abs(bx.y - y) < 1e-9 and bx.left < x < bx.right]
            assert on, f"{br.kind} {br.id} does not end on a bar"
            assert all(abs(x - bx.device_x) > 1e-9 for bx in on if bx.has_device)   # never through a device


@pytest.mark.parametrize("case", ALL)
def test_bars_and_labels_do_not_overlap(case):
    L = build_layout(load_case(CASES / f"{case}.json"))
    rows = {}
    for box in L.buses.values():
        rows.setdefault(box.row, []).append(box)
    for boxes in rows.values():
        boxes.sort(key=lambda b: b.x)
        for left_box, right_box in zip(boxes, boxes[1:]):
            assert left_box.right + GAP <= right_box.left - LABEL + 1e-9


def test_routing_zones_are_separate():
    # loads | channels going down | channels inside the lower row | generators: no overlap
    assert LOAD_ZONE < DOWN_ZONE[0] < DOWN_ZONE[1] < ROW_H - SAME_ZONE[1]
    assert ROW_H - SAME_ZONE[0] < ROW_H - GEN_ZONE
    L = build_layout(load_case(CASES / "ieee118.json"))
    for br in L.branches:
        if len(br.points) == 4:
            ya = min(L.buses[br.a].y, L.buses[br.b].y)
            yc = br.points[1][1]
            if L.buses[br.a].row == L.buses[br.b].row:
                assert SAME_ZONE[0] < ya - yc < SAME_ZONE[1]
            else:
                assert DOWN_ZONE[0] < yc - ya < DOWN_ZONE[1]


def test_layout_is_stable():
    net = load_case(CASES / "ieee30.json")
    first = build_layout(net)
    net.update_element("Line", int(net["Line"]["id"].iloc[3]), in_service=False)   # an outage
    second = build_layout(net)
    assert {n: (b.x, b.y) for n, b in first.buses.items()} == {n: (b.x, b.y) for n, b in second.buses.items()}


def test_unconnected_bus_gets_its_own_row():
    net = load_case(CASES / "ieee14.json")
    net.add_element("Node", name="Lonely", base_kv=135.0)
    L = build_layout(net)
    assert L.buses["Lonely"].row == 1 + max(b.row for n, b in L.buses.items() if n != "Lonely")


# ------------------------------------------------------------------ Qt drawing
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def qt_app():
    pytest.importorskip("PySide6.QtWidgets")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_drawing_shows_the_result(qt_app):
    from PySide6.QtGui import QColor
    from PySide6.QtWidgets import QGraphicsRectItem

    from gui.diagram import RED, NetworkDiagram
    net = load_case(CASES / "ieee14.json")
    d = NetworkDiagram()
    d.show_network(net, run_load_flow(net), refit=True)
    rects = [i for i in d.scene.items() if isinstance(i, QGraphicsRectItem)]
    tips = [i.toolTip() for i in rects if i.toolTip().startswith("Bus ")]
    assert len(tips) == 14 and any("|V| = 1.0900 pu" in t for t in tips)
    red_bars = [i for i in rects if i.brush().color() == RED and i.rect().height() == 6]
    assert len(red_bars) == 3                          # Bus 6, 7, 8 are above 1.06 pu in the case


def test_drawing_without_result_and_with_an_outage(qt_app):
    from PySide6.QtCore import Qt

    from gui.diagram import NetworkDiagram, _WirePath
    net = load_case(CASES / "ieee14.json")
    net.update_element("Line", int(net["Line"]["id"].iloc[0]), in_service=False)
    d = NetworkDiagram()
    d.show_network(net)
    wires = [i for i in d.scene.items() if isinstance(i, _WirePath)]
    assert len(wires) == 20
    assert sum(w.pen().style() == Qt.DashLine for w in wires) == 1
