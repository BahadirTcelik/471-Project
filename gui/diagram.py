"""Network diagram tab: the automatic single-line diagram drawn with Qt's graphics scene.

The positions come from diagram_layout.build_layout (pure topology); this module only draws them:
bus bars with their names, generators (G in a circle), the external grid (hatched box), loads
(arrows), shunts (capacitor), lines and transformers (two circles), all with right angles.
After a run the drawing carries the result: bars outside their voltage limits in red, line width
growing with loading, overloaded branches in red, out-of-service elements dashed, and an arrow on
every branch in the direction of its active power (optionally with the MW sent). Hovering any
element shows its values. Scroll to zoom, drag the background to pan.

Buses can be dragged: press on a bar, its name or one of its symbols and move. The bus snaps to the
grid (see diagram_layout.snap) and slides aside if another bar is in the way, the wires are re-routed while dragging, and on release the positions
are written to the layout file of the case, so the drawing comes back the same next time.
"Auto layout" forgets the moved positions.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPainterPath, QPainterPathStroker, QPen, QPolygonF
from PySide6.QtWidgets import (QCheckBox, QGraphicsEllipseItem, QGraphicsPathItem, QGraphicsPolygonItem,
                               QGraphicsRectItem, QGraphicsScene, QGraphicsSimpleTextItem, QGraphicsView,
                               QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget)

from .diagram_layout import ROW_H, Layout, build_layout, free_x, load_positions, save_positions, snap

S = 50.0                                   # pixels per layout unit
INK = QColor("#1d1d1d")
RED = QColor("#c62828")
GREY = QColor("#9aa3ad")
WIRE = QColor("#4d5966")
CLEAR = QColor(0, 0, 0, 0)
BUS_KEY = 0                                # QGraphicsItem.data key: name of the bus an item belongs to
FLOW_KEY = 1                               # data key on flow arrows / P labels: (kind, id) of the branch
P_BLUE = QColor("#1f4e9c")
ARROW_LEN, ARROW_HALF = 0.24, 0.11         # flow arrow size (layout units)
MIN_FLOW_MW = 1e-3                         # smaller flows get no arrow


def _pen(color: QColor, width: float = 1.5, dashed: bool = False) -> QPen:
    p = QPen(color, width)
    p.setCapStyle(Qt.FlatCap)
    p.setJoinStyle(Qt.MiterJoin)
    if dashed:
        p.setStyle(Qt.DashLine)
    return p


def _fmt(x, digits=2, unit="") -> str:
    return "–" if x is None or not np.isfinite(x) else f"{x:.{digits}f}{unit}"


class _WirePath(QGraphicsPathItem):
    """A wire that is easy to hover: its hit area is 10 px wide, whatever its pen."""

    def shape(self):
        stroker = QPainterPathStroker()
        stroker.setWidth(10)
        return stroker.createStroke(self.path())


class DiagramView(QGraphicsView):
    """Zoom with the wheel, pan by dragging the background, move a bus by dragging the bus."""

    def __init__(self, scene, owner: "NetworkDiagram"):
        super().__init__(scene)
        self.owner = owner
        self._drag = None        # (bus name, press point in scene, bus x, bus row) while moving a bus
        self.setRenderHint(QPainter.Antialiasing)
        self.setRenderHint(QPainter.TextAntialiasing)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setBackgroundBrush(QBrush(QColor("white")))

    def bus_at(self, view_pos) -> str | None:
        item = self.itemAt(view_pos)
        name = item.data(BUS_KEY) if item is not None else None
        return name if isinstance(name, str) else None

    def mousePressEvent(self, event):
        name = self.bus_at(event.position().toPoint()) if event.button() == Qt.LeftButton else None
        box = self.owner.layout_.buses.get(name) if name and self.owner.layout_ else None
        if box is None:
            super().mousePressEvent(event)            # background: pan
            return
        self._drag = (name, self.mapToScene(event.position().toPoint()), box.x, box.row)
        self.viewport().setCursor(Qt.ClosedHandCursor)
        event.accept()

    def mouseMoveEvent(self, event):
        if self._drag is None:
            super().mouseMoveEvent(event)
            return
        name, start, x0, row0 = self._drag
        d = self.mapToScene(event.position().toPoint()) - start
        self.owner.move_bus(name, x0 + d.x() / S, row0 + d.y() / (S * ROW_H))
        event.accept()

    def mouseReleaseEvent(self, event):
        if self._drag is None:
            super().mouseReleaseEvent(event)
            return
        name = self._drag[0]
        self._drag = None
        self.viewport().setCursor(Qt.OpenHandCursor)
        self.owner.finish_move(name)
        event.accept()

    def wheelEvent(self, event):
        factor = 1.15 ** (event.angleDelta().y() / 120)
        self.scale(factor, factor)

    def fit(self):
        rect = self.scene().itemsBoundingRect().adjusted(-20, -20, 20, 20)
        self.fitInView(rect, Qt.KeepAspectRatio)


class NetworkDiagram(QWidget):
    """Tab widget: a small tool bar and the diagram view."""

    status = Signal(str)                    # one-line messages for the main window's status bar

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene = QGraphicsScene(self)
        self.view = DiagramView(self.scene, self)
        self.layout_: Layout | None = None
        self.positions: dict[str, tuple[float, int]] = {}   # buses moved by the user
        self.layout_file: Path | None = None
        self.case_name = ""
        self._net = self._result = None
        self._moved = False
        self._bus = None                     # bus whose symbols are being drawn (item tag)
        self._data = None                    # tables prepared for drawing (see _prepare)
        bar = QHBoxLayout()
        for text, slot, tip in (("Fit", self.view.fit, "Zoom to the whole diagram"),
                                ("+", lambda: self.view.scale(1.25, 1.25), "Zoom in"),
                                ("−", lambda: self.view.scale(0.8, 0.8), "Zoom out"),
                                ("Auto layout", self.reset_layout, "Forget the moved buses and draw the "
                                                                   "automatic layout again")):
            b = QPushButton(text)
            b.setMaximumWidth(60 if len(text) < 4 else 110)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            bar.addWidget(b)
        self.show_p = False
        self.p_box = QCheckBox("P values (MW)")
        self.p_box.setToolTip("Write the active power sent into each branch next to its flow arrow")
        self.p_box.toggled.connect(self.set_show_p)
        bar.addWidget(self.p_box)
        self.legend = QLabel("Arrow: direction of active power · drag a bus to move it (snaps to the grid, saved with the case) · drag the background "
                             "to pan · scroll to zoom · hover for values.  Red bar: |V| outside its limits · "
                             "red line: loading > 100 % · wider line: more loaded · dashed: out of service")
        self.legend.setStyleSheet("color:#555")
        self.legend.setWordWrap(True)
        bar.addWidget(self.legend, 1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addLayout(bar)
        lay.addWidget(self.view)

    # ------------------------------------------------------------------ layout file
    def set_layout_file(self, path, case_name: str = "", keep_positions: bool = False):
        """Use `path` for the moved positions. Normally reads it (a missing file means no moved buses);
        keep_positions=True keeps the current positions and writes them there (case saved under a new name)."""
        self.layout_file = Path(path) if path else None
        self.case_name = case_name
        if keep_positions:
            if self.positions:
                self._save()
        else:
            self.positions = load_positions(self.layout_file) if self.layout_file else {}

    def _save(self) -> bool:
        if self.layout_file is None:
            return False
        try:
            self.layout_file.parent.mkdir(parents=True, exist_ok=True)
            save_positions(self.layout_file, self.positions, self.case_name)
            return True
        except OSError as e:
            self.status.emit(f"Could not save the diagram layout: {e}")
            return False

    # ------------------------------------------------------------------ moving buses
    def move_bus(self, name: str, x: float, row: float) -> bool:
        """Put bus `name` at the grid point nearest to (x, row) and redraw. True if it moved."""
        if self._net is None or self.layout_ is None or name not in self.layout_.buses:
            return False
        x, r = snap(x, row)
        new = (free_x(self.layout_, name, x, r), r)          # never on top of another bar
        box = self.layout_.buses[name]
        if abs(new[0] - box.x) < 1e-9 and new[1] == box.row:
            return False
        self.positions[name] = new
        self._moved = True
        self.show_network(self._net, self._result, keep_scene_rect=True)
        return True

    def finish_move(self, name: str):
        """End of a drag: write the layout file."""
        if not self._moved:
            return
        self._moved = False
        if self._save():
            self.status.emit(f"{name} moved; diagram layout saved to {self.layout_file.name}")

    def set_show_p(self, on: bool):
        self.show_p = bool(on)
        if self.p_box.isChecked() != self.show_p:
            self.p_box.setChecked(self.show_p)
        if self._net is not None:
            self.show_network(self._net, self._result, keep_scene_rect=True)

    def reset_layout(self):
        self.positions = {}
        if self.layout_file is not None and self.layout_file.exists():
            try:
                self.layout_file.unlink()
            except OSError as e:
                self.status.emit(f"Could not remove {self.layout_file.name}: {e}")
        if self._net is not None:
            self.show_network(self._net, self._result, refit=True)
            self.status.emit("Automatic diagram layout")

    # ------------------------------------------------------------------ drawing
    def show_network(self, net, result=None, refit: bool = False, keep_scene_rect: bool = False) -> Layout:
        """Draw `net`; with a result, colour and annotate it. refit: zoom to the whole drawing.
        keep_scene_rect: redraw while dragging a bus: reuse the prepared data and only grow the
        scrollable area, so the view does not jump."""
        if not (keep_scene_rect and self._data is not None):
            self._data = _prepare(net, result)
        self._net, self._result = net, result
        self.layout_ = L = build_layout(net, self.positions)
        D = self._data
        old_rect = self.scene.sceneRect()
        self.scene.clear()
        for br in L.branches:
            self._draw_branch(br, D)
        for box in L.buses.values():
            self._draw_bus(box, D)
        self._draw_devices(L, D)
        rect = self.scene.itemsBoundingRect().adjusted(-200, -200, 200, 200)
        self.scene.setSceneRect(rect.united(old_rect) if keep_scene_rect else rect)
        if refit:
            self.view.fit()
        return L

    def _draw_branch(self, br, D):
        pts = [QPointF(x * S, y * S) for x, y in br.points]
        path = QPainterPath(pts[0])
        for p in pts[1:]:
            path.lineTo(p)
        item = _WirePath(path)
        loading, tip = math.nan, ""
        name = f"{'Line' if br.kind == 'line' else 'Transformer'} {br.id}"
        r = (D["line_res"] if br.kind == "line" else D["trafo_res"]).get(br.id)
        p_a = math.nan
        if r is not None:
            loading = r.loading_percent
            p_a = r.p_from_mw if br.kind == "line" else r.p_hv_mw          # power into the branch at a
            src, dst = (br.a, br.b) if p_a >= 0 else (br.b, br.a)
            p_send = abs(p_a) if p_a >= 0 else abs(r.p_to_mw if br.kind == "line" else r.p_lv_mw)
            tip = (f"\nP: {src} → {dst}, {_fmt(p_send)} MW sent"
                   f"\nlosses = {_fmt(r.pl_mw, 3)} MW, {_fmt(r.ql_mvar, 3)} MVAR"
                   f"\nloading = {_fmt(loading, 1)} %")
        dead = not br.in_service
        if D["bus_res"] is not None:
            dead = dead or not (np.isfinite(D["bus_res"][br.a].vm_pu) and np.isfinite(D["bus_res"][br.b].vm_pu))
        if dead:
            pen = _pen(GREY, 1.5, dashed=True)
        else:
            lw = 1.5 + 2.5 * min(np.nan_to_num(loading) / 100, 1.5)
            pen = _pen(RED if np.nan_to_num(loading) > 100 else WIRE, lw)
        item.setPen(pen)
        item.setToolTip(f"{name}: {br.a} – {br.b}" + ("  (out of service)" if not br.in_service else "") + tip)
        item.setZValue(1)
        self.scene.addItem(item)
        if not dead and np.isfinite(p_a) and abs(p_a) > MIN_FLOW_MW:
            self._flow_arrow(br, p_a, p_send, pen.color(), item.toolTip())
        if br.kind == "trafo" and br.symbol_at:
            cx, cy = br.symbol_at[0] * S, br.symbol_at[1] * S
            r, d = 0.2 * S, 0.13 * S
            for k in (-1, 1):
                ox, oy = (0, k * d) if br.symbol_vertical else (k * d, 0)
                c = QGraphicsEllipseItem(cx + ox - r, cy + oy - r, 2 * r, 2 * r)
                c.setPen(_pen(GREY if dead else INK, 1.3))
                c.setBrush(QBrush(QColor("white")) if k == -1 else QBrush(CLEAR))
                c.setToolTip(item.toolTip())
                c.setZValue(3)
                self.scene.addItem(c)

    def _flow_arrow(self, br, p_a: float, p_send: float, color: QColor, tip: str):
        """Arrow head on the branch pointing where the active power goes (and the MW, if asked)."""
        pts = br.points
        segs = [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
        length = lambda s: abs(s[1][0] - s[0][0]) + abs(s[1][1] - s[0][1])     # noqa: E731
        horiz = [s for s in segs if abs(s[0][1] - s[1][1]) < 1e-9 and length(s) >= 2 * ARROW_LEN]
        seg = max(horiz or segs, key=length)                 # the channel if there is one
        (x1, y1), (x2, y2) = seg
        t = 0.5
        if br.symbol_at is not None:                       # keep clear of the transformer symbol
            sx, sy = br.symbol_at
            if math.hypot(x1 + (x2 - x1) * t - sx, y1 + (y2 - y1) * t - sy) < 0.5:
                t = 0.22 if math.hypot(x1 - sx, y1 - sy) > math.hypot(x2 - sx, y2 - sy) else 0.78
        cx, cy = x1 + (x2 - x1) * t, y1 + (y2 - y1) * t
        n = max(length(seg), 1e-9)
        ux, uy = (x2 - x1) / n, (y2 - y1) / n                # along the drawn polyline
        from_start = (p_a >= 0) == (br.start == br.a)        # power flows away from points[0]
        if not from_start:
            ux, uy = -ux, -uy
        tip_pt = QPointF((cx + ux * ARROW_LEN / 2) * S, (cy + uy * ARROW_LEN / 2) * S)
        bx, by = cx - ux * ARROW_LEN / 2, cy - uy * ARROW_LEN / 2
        head = QPolygonF([tip_pt, QPointF((bx - uy * ARROW_HALF) * S, (by + ux * ARROW_HALF) * S),
                          QPointF((bx + uy * ARROW_HALF) * S, (by - ux * ARROW_HALF) * S)])
        arrow = QGraphicsPolygonItem(head)
        arrow.setPen(QPen(Qt.NoPen))
        arrow.setBrush(QBrush(color))
        arrow.setToolTip(tip)
        arrow.setZValue(2)
        arrow.setData(FLOW_KEY, (br.kind, br.id))
        self.scene.addItem(arrow)
        if self.show_p:
            label = QGraphicsSimpleTextItem(f"{p_send:.1f}")
            label.setFont(self._data["font_p"])
            label.setBrush(QBrush(P_BLUE))
            w, h = label.boundingRect().width(), label.boundingRect().height()
            if abs(uy) < 1e-9:                             # horizontal: above the arrow
                label.setPos(cx * S - w / 2, cy * S - ARROW_HALF * S - h - 1)
            else:                                          # vertical: to the right
                label.setPos(cx * S + ARROW_HALF * S + 3, cy * S - h / 2)
            label.setToolTip(tip)
            label.setZValue(2)
            label.setData(FLOW_KEY, (br.kind, br.id))
            self.scene.addItem(label)

    def _draw_bus(self, box, D):
        x0, y = box.left * S, box.y * S
        color, lines = INK, [box.name]
        tip = f"{box.name}"
        r = D["bus_res"].get(box.name) if D["bus_res"] is not None else None
        if r is not None:
            if not np.isfinite(r.vm_pu):
                color = GREY
                lines.append("de-energized")
                tip += f" ({r.type})\nde-energized"
            else:
                outside = not (r.min_vm_pu - 1e-9 <= r.vm_pu <= r.max_vm_pu + 1e-9)
                color = RED if outside else INK
                lines.append(f"{r.vm_pu:.3f} pu ∠{r.va_degree:.1f}°")
                tip += (f" ({r.type})\n|V| = {r.vm_pu:.4f} pu,  θ = {r.va_degree:.3f}°"
                        f"\nP = {_fmt(r.p_mw)} MW, Q = {_fmt(r.q_mvar)} MVAR (net consumed)"
                        f"\nlimits {r.min_vm_pu:g} – {r.max_vm_pu:g} pu" + ("\nOUTSIDE LIMITS" if outside else ""))
        elif not D["bus_on"].get(box.name, True):
            color = GREY
        bar = QGraphicsRectItem(x0, y - 3, box.width * S, 6)
        bar.setPen(QPen(Qt.NoPen))
        bar.setBrush(QBrush(color))
        bar.setZValue(4)
        bar.setData(BUS_KEY, box.name)
        self.scene.addItem(bar)
        texts = []
        for i, (t, f) in enumerate(zip(lines, (D["font_b"], D["font_s"]))):
            item = QGraphicsSimpleTextItem(t)
            item.setFont(f)
            item.setBrush(QBrush(color if i == 1 and color == RED else (GREY if color == GREY else INK)))
            w, h = item.boundingRect().width(), item.boundingRect().height()
            item.setPos(x0 - 8 - w, y - h - 1 if i == 0 else y + 1)
            item.setZValue(4)
            item.setData(BUS_KEY, box.name)
            self.scene.addItem(item)
            texts.append(item)
        # an invisible hover target covering the bar and its labels; also the handle for dragging
        left = min([x0] + [t.pos().x() for t in texts])
        hover = QGraphicsRectItem(left, y - 24, x0 + box.width * S - left, 46)
        hover.setPen(QPen(Qt.NoPen))
        hover.setBrush(QBrush(CLEAR))
        hover.setToolTip(tip + "\n(drag to move)")
        hover.setZValue(5)
        hover.setData(BUS_KEY, box.name)
        hover.setCursor(Qt.SizeAllCursor)
        self.scene.addItem(hover)

    def _draw_devices(self, L: Layout, D):
        self._bus = None
        for name, box in L.buses.items():
            if not box.has_device:
                continue
            self._bus = name                       # tag for the symbols drawn below
            x, y = box.device_x * S, box.y * S
            dead = D["bus_res"] is not None and not np.isfinite(D["bus_res"][name].vm_pu)
            ink = GREY if dead else INK
            here_g = D["gens"].get(name, [])
            if name == L.slack and D["eg"] is not None:
                eg = D["eg"]
                tip = f"External grid (slack) at {name}\nset |V| = {eg.vm_pu:g} pu, θ = {eg.va_degree:g}°"
                e = D["eg_res"].get(int(eg.id))
                if e is not None:
                    tip += f"\nP = {_fmt(e.p_mw)} MW, Q = {_fmt(e.q_mvar)} MVAR"
                if here_g:
                    tip += f"\n+ {len(here_g)} generator(s) on this bus"
                self._stem(x, y, -0.5, ink)
                box_item = QGraphicsRectItem(x - 0.3 * S, y - 1.1 * S, 0.6 * S, 0.6 * S)
                box_item.setPen(_pen(ink, 1.3))
                box_item.setBrush(QBrush(ink, Qt.DiagCrossPattern))
                self._add(box_item, tip)
            elif here_g:
                tip = "\n".join(self._gen_tip(g, D["gen_q"]) for g in here_g)
                self._stem(x, y, -0.5, ink)
                c = QGraphicsEllipseItem(x - 0.3 * S, y - 1.1 * S, 0.6 * S, 0.6 * S)
                c.setPen(_pen(ink, 1.3))
                c.setBrush(QBrush(QColor("white")))
                self._add(c, tip)
                g = QGraphicsSimpleTextItem("G")
                g.setFont(D["font_g"])
                g.setBrush(QBrush(ink))
                br = g.boundingRect()
                g.setPos(x - br.width() / 2, y - 0.8 * S - br.height() / 2)
                self._add(g, tip, z=7)
            here_l = D["loads"].get(name, [])
            if here_l:
                tip = "\n".join(f"Load {l.id}: P = {l.p_mw:g} MW, Q = {l.q_mvar:g} MVAR" for l in here_l)
                self._stem(x, y, 0.55, ink)
                head = QPolygonF([QPointF(x - 0.16 * S, y + 0.55 * S), QPointF(x + 0.16 * S, y + 0.55 * S),
                                  QPointF(x, y + 0.85 * S)])
                tri = QGraphicsPolygonItem(head)
                tri.setPen(QPen(Qt.NoPen))
                tri.setBrush(QBrush(ink))
                self._add(tri, tip)
            here_s = D["shunts"].get(name, [])
            if here_s:
                tip = "\n".join(f"Shunt {s.id}: Q = {s.q_mvar:g} MVAR at {s.nom_u_kv:g} kV"
                                + (f" (×{s.sections})" if s.sections != 1 else "") for s in here_s)
                sx = x + 0.28 * S
                self._stem(sx, y, 0.5, ink)
                for dy in (0.5, 0.62):
                    plate = QGraphicsPathItem()
                    p = QPainterPath(QPointF(sx - 0.15 * S, y + dy * S))
                    p.lineTo(QPointF(sx + 0.15 * S, y + dy * S))
                    plate.setPath(p)
                    plate.setPen(_pen(ink, 2.0))
                    self._add(plate, tip)

    def _gen_tip(self, g, gen_q) -> str:
        lim = f"Q limits {_fmt(g.min_q_mvar, 1)} … {_fmt(g.max_q_mvar, 1)} MVAR"
        t = f"Generator {g.id}: P set = {g.p_mw:g} MW, |V| set = {g.vm_pu:g} pu, {lim}"
        if int(g.id) in gen_q:
            t += f"\n   result: Q = {_fmt(gen_q[int(g.id)])} MVAR"
        return t

    def _stem(self, x, y, length, color):
        p = QPainterPath(QPointF(x, y))
        p.lineTo(QPointF(x, y + length * S))
        item = QGraphicsPathItem(p)
        item.setPen(_pen(color, 1.3))
        item.setZValue(5)
        item.setData(BUS_KEY, self._bus)
        self.scene.addItem(item)

    def _add(self, item, tip, z=6):
        item.setToolTip(tip)
        item.setZValue(z)
        item.setData(BUS_KEY, self._bus)
        item.setCursor(Qt.SizeAllCursor)
        self.scene.addItem(item)


def diagram_image(net, result=None, positions=None, show_p: bool = False,
                  min_px: int = 3600, max_px: int = 9000) -> QImage:
    """The diagram as a picture (for the PDF report): the same drawing as the tab, with the moved
    bus positions. Its longer side is 1.5x the on-screen size, kept between min_px and max_px pixels,
    so small systems are sharp and large ones stay readable when the PDF is zoomed."""
    d = NetworkDiagram()
    d.positions = dict(positions or {})
    d.show_p = show_p
    d.show_network(net, result)
    src = d.scene.itemsBoundingRect().adjusted(-15, -15, 15, 15)
    longest = max(src.width(), src.height())
    k = min(max(1.5 * longest, min_px), max_px) / longest
    img = QImage(max(1, int(src.width() * k)), max(1, int(src.height() * k)), QImage.Format_ARGB32)
    img.fill(Qt.white)
    painter = QPainter(img)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setRenderHint(QPainter.TextAntialiasing)
    d.scene.render(painter, QRectF(0, 0, img.width(), img.height()), src)
    painter.end()
    d.deleteLater()
    return img


def _group(df, key="node") -> dict:
    out: dict = {}
    for r in df.itertuples(index=False):
        out.setdefault(getattr(r, key), []).append(r)
    return out


def _prepare(net, result) -> dict:
    """Everything the drawing reads, taken out of the tables once (plain dicts are fast to look up,
    which matters while a bus is being dragged and the diagram is redrawn on every grid step)."""
    by = lambda df, key: {getattr(r, key): r for r in df.itertuples(index=False)}   # noqa: E731
    eg = net["ExternalGrid"]
    font_b, font_s, font_g, font_p = QFont(), QFont(), QFont(), QFont()
    font_p.setPointSizeF(7.5)
    font_b.setPointSizeF(10)
    font_b.setBold(True)
    font_s.setPointSizeF(8.5)
    font_g.setPointSizeF(10)
    return {
        "bus_res": by(result.bus, "name") if result is not None else None,
        "line_res": by(result.line, "id") if result is not None else {},
        "trafo_res": by(result.transformer, "id") if result is not None else {},
        "eg_res": by(result.external_grid, "id") if result is not None else {},
        "gen_q": dict(zip(result.generator["id"].astype(int), result.generator["q_mvar"])) if result is not None else {},
        "bus_on": dict(zip(net["Node"]["name"], net["Node"]["in_service"])),
        "eg": next(eg.itertuples(index=False)) if len(eg) else None,
        "gens": _group(net["Generator"]),
        "loads": _group(net["Load"]),
        "shunts": _group(net["Shunt"]),
        "font_b": font_b, "font_s": font_s, "font_g": font_g, "font_p": font_p,
    }
