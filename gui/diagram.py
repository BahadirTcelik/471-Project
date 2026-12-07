"""Network diagram tab: the automatic single-line diagram drawn with Qt's graphics scene.

The positions come from diagram_layout.build_layout (pure topology); this module only draws them:
bus bars with their names, generators (G in a circle), the external grid (hatched box), loads
(arrows), shunts (capacitor), lines and transformers (two circles), all with right angles.
After a run the drawing carries the result: bars outside their voltage limits in red, line width
growing with loading, overloaded branches in red, out-of-service elements dashed. Hovering any
element shows its values. Scroll to zoom, drag to move.
"""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPainterPathStroker, QPen, QPolygonF
from PySide6.QtWidgets import (QGraphicsEllipseItem, QGraphicsPathItem, QGraphicsPolygonItem,
                               QGraphicsRectItem, QGraphicsScene, QGraphicsSimpleTextItem, QGraphicsView,
                               QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget)

from .diagram_layout import Layout, build_layout

S = 50.0                                   # pixels per layout unit
INK = QColor("#1d1d1d")
RED = QColor("#c62828")
GREY = QColor("#9aa3ad")
WIRE = QColor("#4d5966")
CLEAR = QColor(0, 0, 0, 0)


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
    def __init__(self, scene):
        super().__init__(scene)
        self.setRenderHint(QPainter.Antialiasing)
        self.setRenderHint(QPainter.TextAntialiasing)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setBackgroundBrush(QBrush(QColor("white")))

    def wheelEvent(self, event):
        factor = 1.15 ** (event.angleDelta().y() / 120)
        self.scale(factor, factor)

    def fit(self):
        rect = self.scene().itemsBoundingRect().adjusted(-20, -20, 20, 20)
        self.fitInView(rect, Qt.KeepAspectRatio)


class NetworkDiagram(QWidget):
    """Tab widget: a small tool bar and the diagram view."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene = QGraphicsScene(self)
        self.view = DiagramView(self.scene)
        self.layout_: Layout | None = None
        bar = QHBoxLayout()
        for text, slot in (("Fit", self.view.fit), ("+", lambda: self.view.scale(1.25, 1.25)),
                           ("−", lambda: self.view.scale(0.8, 0.8))):
            b = QPushButton(text)
            b.setMaximumWidth(60)
            b.clicked.connect(slot)
            bar.addWidget(b)
        self.legend = QLabel("Scroll to zoom, drag to move, hover for values.  Red bar: |V| outside its "
                             "limits · red line: loading > 100 % · wider line: more loaded · dashed: out of service")
        self.legend.setStyleSheet("color:#555")
        bar.addWidget(self.legend, 1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addLayout(bar)
        lay.addWidget(self.view)

    # ------------------------------------------------------------------ drawing
    def show_network(self, net, result=None, refit: bool = False) -> Layout:
        """Draw `net`; with a result, colour and annotate it. refit: zoom to the whole drawing."""
        self.layout_ = L = build_layout(net)
        self.scene.clear()
        bus_res = result.bus.set_index("name") if result is not None else None
        line_res = result.line.set_index("id") if result is not None else None
        trafo_res = result.transformer.set_index("id") if result is not None else None
        bus_on = dict(zip(net["Node"]["name"], net["Node"]["in_service"]))

        for br in L.branches:
            self._draw_branch(br, line_res if br.kind == "line" else trafo_res, bus_res)
        for name, box in L.buses.items():
            self._draw_bus(net, box, bus_res, bus_on.get(name, True))
        self._draw_devices(net, L, result, bus_res)
        self.scene.setSceneRect(self.scene.itemsBoundingRect().adjusted(-200, -200, 200, 200))
        if refit:
            self.view.fit()
        return L

    def _draw_branch(self, br, res, bus_res):
        pts = [QPointF(x * S, y * S) for x, y in br.points]
        path = QPainterPath(pts[0])
        for p in pts[1:]:
            path.lineTo(p)
        item = _WirePath(path)
        loading, tip = math.nan, ""
        name = f"{'Line' if br.kind == 'line' else 'Transformer'} {br.id}"
        if res is not None and br.id in res.index:
            r = res.loc[br.id]
            loading = r.loading_percent
            p_send = r.p_from_mw if br.kind == "line" else r.p_hv_mw
            tip = (f"\nP sent = {_fmt(p_send)} MW\nlosses = {_fmt(r.pl_mw, 3)} MW, {_fmt(r.ql_mvar, 3)} MVAR"
                   f"\nloading = {_fmt(loading, 1)} %")
        dead = not br.in_service
        if bus_res is not None:
            dead = dead or not (np.isfinite(bus_res.at[br.a, "vm_pu"]) and np.isfinite(bus_res.at[br.b, "vm_pu"]))
        if dead:
            pen = _pen(GREY, 1.5, dashed=True)
        else:
            lw = 1.5 + 2.5 * min(np.nan_to_num(loading) / 100, 1.5)
            pen = _pen(RED if np.nan_to_num(loading) > 100 else WIRE, lw)
        item.setPen(pen)
        item.setToolTip(f"{name}: {br.a} – {br.b}" + ("  (out of service)" if not br.in_service else "") + tip)
        item.setZValue(1)
        self.scene.addItem(item)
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

    def _draw_bus(self, net, box, bus_res, in_service):
        x0, y = box.left * S, box.y * S
        color, lines = INK, [box.name]
        tip = f"{box.name}"
        if bus_res is not None and box.name in bus_res.index:
            r = bus_res.loc[box.name]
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
        elif not in_service:
            color = GREY
        bar = QGraphicsRectItem(x0, y - 3, box.width * S, 6)
        bar.setPen(QPen(Qt.NoPen))
        bar.setBrush(QBrush(color))
        bar.setZValue(4)
        self.scene.addItem(bar)
        font_b, font_s = QFont(), QFont()
        font_b.setPointSizeF(10)
        font_b.setBold(True)
        font_s.setPointSizeF(8.5)
        texts = []
        for i, (t, f) in enumerate(zip(lines, (font_b, font_s))):
            item = QGraphicsSimpleTextItem(t)
            item.setFont(f)
            item.setBrush(QBrush(color if i == 1 and color == RED else (GREY if color == GREY else INK)))
            w, h = item.boundingRect().width(), item.boundingRect().height()
            item.setPos(x0 - 8 - w, y - h - 1 if i == 0 else y + 1)
            item.setZValue(4)
            self.scene.addItem(item)
            texts.append(item)
        # an invisible hover target covering the bar and its labels
        left = min([x0] + [t.pos().x() for t in texts])
        hover = QGraphicsRectItem(left, y - 24, x0 + box.width * S - left, 46)
        hover.setPen(QPen(Qt.NoPen))
        hover.setBrush(QBrush(CLEAR))
        hover.setToolTip(tip)
        hover.setZValue(5)
        self.scene.addItem(hover)

    def _draw_devices(self, net, L: Layout, result, bus_res):
        gen_res = result.generator.set_index("id") if result is not None else None
        eg_res = result.external_grid.set_index("id") if result is not None else None
        gens = net["Generator"]
        loads = net["Load"]
        shunts = net["Shunt"]
        for name, box in L.buses.items():
            if not box.has_device:
                continue
            x, y = box.device_x * S, box.y * S
            dead = bus_res is not None and not np.isfinite(bus_res.at[name, "vm_pu"])
            ink = GREY if dead else INK
            here_g = gens[gens.node == name]
            if name == L.slack:
                eg = net["ExternalGrid"].iloc[0]
                tip = f"External grid (slack) at {name}\nset |V| = {eg.vm_pu:g} pu, θ = {eg.va_degree:g}°"
                if eg_res is not None and int(eg.id) in eg_res.index:
                    e = eg_res.loc[int(eg.id)]
                    tip += f"\nP = {_fmt(e.p_mw)} MW, Q = {_fmt(e.q_mvar)} MVAR"
                if len(here_g):
                    tip += f"\n+ {len(here_g)} generator(s) on this bus"
                self._stem(x, y, -0.5, ink)
                box_item = QGraphicsRectItem(x - 0.3 * S, y - 1.1 * S, 0.6 * S, 0.6 * S)
                box_item.setPen(_pen(ink, 1.3))
                box_item.setBrush(QBrush(ink, Qt.DiagCrossPattern))
                self._add(box_item, tip)
            elif len(here_g):
                tip = "\n".join(self._gen_tip(g, gen_res) for g in here_g.itertuples(index=False))
                self._stem(x, y, -0.5, ink)
                c = QGraphicsEllipseItem(x - 0.3 * S, y - 1.1 * S, 0.6 * S, 0.6 * S)
                c.setPen(_pen(ink, 1.3))
                c.setBrush(QBrush(QColor("white")))
                self._add(c, tip)
                g = QGraphicsSimpleTextItem("G")
                f = QFont()
                f.setPointSizeF(10)
                g.setFont(f)
                g.setBrush(QBrush(ink))
                br = g.boundingRect()
                g.setPos(x - br.width() / 2, y - 0.8 * S - br.height() / 2)
                self._add(g, tip, z=7)
            here_l = loads[loads.node == name]
            if len(here_l):
                tip = "\n".join(f"Load {l.id}: P = {l.p_mw:g} MW, Q = {l.q_mvar:g} MVAR" for l in here_l.itertuples(index=False))
                self._stem(x, y, 0.55, ink)
                head = QPolygonF([QPointF(x - 0.16 * S, y + 0.55 * S), QPointF(x + 0.16 * S, y + 0.55 * S),
                                  QPointF(x, y + 0.85 * S)])
                tri = QGraphicsPolygonItem(head)
                tri.setPen(QPen(Qt.NoPen))
                tri.setBrush(QBrush(ink))
                self._add(tri, tip)
            here_s = shunts[shunts.node == name]
            if len(here_s):
                tip = "\n".join(f"Shunt {s.id}: Q = {s.q_mvar:g} MVAR at {s.nom_u_kv:g} kV"
                                + (f" (×{s.sections})" if s.sections != 1 else "") for s in here_s.itertuples(index=False))
                sx = x + 0.28 * S
                self._stem(sx, y, 0.5, ink)
                for dy in (0.5, 0.62):
                    plate = QGraphicsPathItem()
                    p = QPainterPath(QPointF(sx - 0.15 * S, y + dy * S))
                    p.lineTo(QPointF(sx + 0.15 * S, y + dy * S))
                    plate.setPath(p)
                    plate.setPen(_pen(ink, 2.0))
                    self._add(plate, tip)

    def _gen_tip(self, g, gen_res) -> str:
        lim = f"Q limits {_fmt(g.min_q_mvar, 1)} … {_fmt(g.max_q_mvar, 1)} MVAR"
        t = f"Generator {g.id}: P set = {g.p_mw:g} MW, |V| set = {g.vm_pu:g} pu, {lim}"
        if gen_res is not None and int(g.id) in gen_res.index:
            t += f"\n   result: Q = {_fmt(gen_res.at[int(g.id), 'q_mvar'])} MVAR"
        return t

    def _stem(self, x, y, length, color):
        p = QPainterPath(QPointF(x, y))
        p.lineTo(QPointF(x, y + length * S))
        item = QGraphicsPathItem(p)
        item.setPen(_pen(color, 1.3))
        item.setZValue(5)
        self.scene.addItem(item)

    def _add(self, item, tip, z=6):
        item.setToolTip(tip)
        item.setZValue(z)
        self.scene.addItem(item)
