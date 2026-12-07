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


# ------------------------------------------------------------------ moving buses (step 2)
def test_moved_bus_keeps_right_angles_and_others_stay():
    from gui.diagram_layout import snap
    net = load_case(CASES / "ieee30.json")
    auto = build_layout(net)
    name = list(auto.buses)[7]
    x, row = snap(auto.buses[name].x + 4.1, auto.buses[name].row + 2.4)
    L = build_layout(net, {name: (x, row), "No such bus": (0.0, 0)})     # unknown names are ignored
    box = L.buses[name]
    assert (box.x, box.row, box.y) == (x, 2 + auto.buses[name].row, row * ROW_H)
    assert row == auto.buses[name].row + 2
    for n, b in L.buses.items():
        if n != name:
            assert (b.x, b.y) == (auto.buses[n].x, auto.buses[n].y)
    for br in L.branches:
        pts = br.points
        for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
            assert abs(x1 - x2) < 1e-9 or abs(y1 - y2) < 1e-9
        for px, py in (pts[0], pts[-1]):
            ends = [L.buses[br.a], L.buses[br.b]]
            assert any(abs(e.y - py) < 1e-9 and e.left < px < e.right for e in ends)


def test_snap_grid():
    from gui.diagram_layout import GRID_X, snap
    x, r = snap(1.07, 2.6)
    assert r == 3 and abs(x / GRID_X - round(x / GRID_X)) < 1e-9 and abs(x - 1.07) <= GRID_X / 2


def test_positions_file_round_trip(tmp_path):
    from gui.diagram_layout import load_positions, save_positions
    f = tmp_path / "ieee14.layout.json"
    save_positions(f, {"Bus 3": (2.4, 1), "Bus 7": (-0.3, 4)}, "IEEE 14")
    assert load_positions(f) == {"Bus 3": (2.4, 1), "Bus 7": (-0.3, 4)}
    assert load_positions(tmp_path / "missing.json") == {}
    (tmp_path / "bad.json").write_text("not json")
    assert load_positions(tmp_path / "bad.json") == {}


def test_drag_a_bus_with_the_mouse_saves_the_layout(qt_app, tmp_path):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    from gui.diagram import S, NetworkDiagram
    net = load_case(CASES / "ieee14.json")
    d = NetworkDiagram()
    d.resize(1000, 700)
    d.show()
    f = tmp_path / "ieee14.layout.json"
    d.set_layout_file(f, net.name)
    d.show_network(net, run_load_flow(net), refit=True)
    box = d.layout_.buses["Bus 9"]
    start = d.view.mapFromScene(box.x * S, box.y * S)
    assert d.view.bus_at(start) == "Bus 9"
    free = max(b.right for b in d.layout_.buses.values() if b.row == box.row + 1) + 10 - box.x   # empty spot
    step = d.view.mapFromScene((box.x + free) * S, (box.y + ROW_H) * S) - start
    vp = d.view.viewport()
    QTest.mousePress(vp, Qt.LeftButton, Qt.NoModifier, start)
    QTest.mouseMove(vp, start + QPoint(step.x() // 2, step.y() // 2))
    QTest.mouseMove(vp, start + step)
    QTest.mouseRelease(vp, Qt.LeftButton, Qt.NoModifier, start + step)
    moved = d.layout_.buses["Bus 9"]
    assert moved.row == box.row + 1 and abs(moved.x - (box.x + free)) <= 0.3
    assert f.exists() and "Bus 9" in f.read_text()

    # a new widget reading the same file draws the bus at the saved place
    d2 = NetworkDiagram()
    d2.set_layout_file(f, net.name)
    L = d2.show_network(net)
    assert (L.buses["Bus 9"].x, L.buses["Bus 9"].row) == (moved.x, moved.row)

    # dragging the background pans and moves nothing
    empty = d.view.mapFromScene((box.x - 30) * S, (box.y - 30) * S)
    before = {n: (b.x, b.row) for n, b in d.layout_.buses.items()}
    QTest.mousePress(vp, Qt.LeftButton, Qt.NoModifier, empty)
    QTest.mouseMove(vp, empty + QPoint(40, 40))
    QTest.mouseRelease(vp, Qt.LeftButton, Qt.NoModifier, empty + QPoint(40, 40))
    assert {n: (b.x, b.row) for n, b in d.layout_.buses.items()} == before

    d.reset_layout()                                    # back to the automatic layout, file removed
    assert not f.exists() and d.positions == {}
    assert d.layout_.buses["Bus 9"].x == box.x


def test_layout_follows_save_as(qt_app, tmp_path):
    from gui.diagram import NetworkDiagram
    net = load_case(CASES / "ieee14.json")
    d = NetworkDiagram()
    d.set_layout_file(tmp_path / "a.layout.json", net.name)
    d.show_network(net)
    assert d.move_bus("Bus 4", 9.0, 0)
    d.set_layout_file(tmp_path / "b.layout.json", net.name, keep_positions=True)
    assert (tmp_path / "b.layout.json").exists()


def test_layout_file_location():
    import sys

    from gui.main_window import layout_file_for
    p = layout_file_for(CASES / "ieee14.json")
    assert p.name == "ieee14.layout.json" and p.parent == CASES.resolve()
    sys._MEIPASS = str(CASES.parent.parent)            # pretend the cases are inside the .exe
    try:
        p = layout_file_for(CASES / "ieee14.json")
        assert ".ee471_loadflow" in p.parts and p.name == "ieee14.layout.json"
    finally:
        del sys._MEIPASS


def test_dropped_bus_does_not_cover_another(qt_app):
    from gui.diagram import NetworkDiagram
    net = load_case(CASES / "ieee14.json")
    d = NetworkDiagram()
    d.show_network(net)
    target = d.layout_.buses["Bus 10"]
    d.move_bus("Bus 14", target.x, target.row)          # straight onto Bus 10
    a, b = d.layout_.buses["Bus 14"], d.layout_.buses["Bus 10"]
    assert a.row == b.row
    assert a.right + GAP <= b.left - LABEL + 1e-9 or b.right + GAP <= a.left - LABEL + 1e-9


# ------------------------------------------------------------------ flow arrows (step 3)
def _arrows(d):
    from PySide6.QtWidgets import QGraphicsPolygonItem

    from gui.diagram import FLOW_KEY
    return {i.data(FLOW_KEY): i for i in d.scene.items()
            if isinstance(i, QGraphicsPolygonItem) and i.data(FLOW_KEY) is not None}


def _arrow_direction(item):
    poly = item.polygon()
    tip, b1, b2 = poly[0], poly[1], poly[2]
    return tip.x() - (b1.x() + b2.x()) / 2, tip.y() - (b1.y() + b2.y()) / 2


@pytest.mark.parametrize("case", ["ieee14", "ieee118"])
def test_every_arrow_points_where_the_power_goes(qt_app, case):
    from gui.diagram import MIN_FLOW_MW, S, NetworkDiagram
    net = load_case(CASES / f"{case}.json")
    res = run_load_flow(net)
    d = NetworkDiagram()
    L = d.show_network(net, res)
    arrows = _arrows(d)
    p_at_a = {("line", i): p for i, p in zip(res.line["id"], res.line["p_from_mw"])}
    p_at_a.update({("trafo", i): p for i, p in zip(res.transformer["id"], res.transformer["p_hv_mw"])})
    assert set(arrows) == {k for k, p in p_at_a.items() if abs(p) > MIN_FLOW_MW}
    for br in L.branches:
        key = (br.kind, br.id)
        if key not in arrows:
            continue
        dx, dy = _arrow_direction(arrows[key])
        c = arrows[key].polygon().boundingRect().center()
        # the segment the arrow sits on, and the end of the polyline it points to
        pts = [(x * S, y * S) for x, y in br.points]
        for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
            if min(x1, x2) - 1 <= c.x() <= max(x1, x2) + 1 and min(y1, y2) - 1 <= c.y() <= max(y1, y2) + 1:
                forward = dx * (x2 - x1) + dy * (y2 - y1) > 0
                break
        else:
            pytest.fail(f"arrow of {key} is not on its wire")
        receiving = br.points[-1] if forward else br.points[0]
        end_bus = br.b if (br.start == br.a) == forward else br.a
        assert abs(L.buses[end_bus].y - receiving[1]) < 1e-9
        assert (end_bus == br.b) == (p_at_a[key] > 0)


def test_no_arrows_without_result_or_on_an_outage(qt_app):
    from gui.diagram import NetworkDiagram
    net = load_case(CASES / "ieee14.json")
    d = NetworkDiagram()
    d.show_network(net)
    assert _arrows(d) == {}
    line_id = int(net["Line"]["id"].iloc[2])
    net.update_element("Line", line_id, in_service=False)
    d.show_network(net, run_load_flow(net))
    assert ("line", line_id) not in _arrows(d) and len(_arrows(d)) == 18   # 20 branches: outage, Bus 7–8 at 0 MW


def test_p_labels(qt_app):
    from PySide6.QtWidgets import QGraphicsSimpleTextItem

    from gui.diagram import FLOW_KEY, NetworkDiagram
    net = load_case(CASES / "ieee14.json")
    d = NetworkDiagram()
    d.show_network(net, run_load_flow(net))

    def labels():
        return [i.text() for i in d.scene.items() if isinstance(i, QGraphicsSimpleTextItem) and i.data(FLOW_KEY)]
    assert labels() == []
    d.p_box.setChecked(True)
    assert len(labels()) == 19 and "156.9" in labels()        # Bus 1 → Bus 2


def test_diagram_image_and_report_page(qt_app, tmp_path):
    from gui.diagram import diagram_image
    from gui.report import DIAGRAM_H, DIAGRAM_W, fit_diagram, report_html, save_report_pdf
    from loadflow.solver import SolverOptions
    net = load_case(CASES / "ieee14.json")
    res = run_load_flow(net)
    img = diagram_image(net, res, {"Bus 9": (30.0, 5)})
    assert max(img.width(), img.height()) >= 3600
    turned, (w, h, rotated) = fit_diagram(img)
    assert w <= DIAGRAM_W and h <= DIAGRAM_H
    assert rotated == (img.width() > 1.3 * img.height())
    if rotated:
        assert (turned.width(), turned.height()) == (img.height(), img.width())
    html = report_html("IEEE 14", "ieee14.json", SolverOptions(), res, "not enforced", diagram=(w, h, rotated))
    assert "diagram:net" in html and "Network diagram" in html
    assert "diagram:net" not in report_html("IEEE 14", "ieee14.json", SolverOptions(), res, "not enforced")
    out = save_report_pdf(tmp_path / "r.pdf", "IEEE 14", "ieee14.json", SolverOptions(), res, "not enforced", net=net)
    assert out.stat().st_size > 50_000
