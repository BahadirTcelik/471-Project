"""Bus voltage profile charts built from a LoadFlowResult.

Kept apart from the main window so the same charts can be shown on screen and rendered into the
report. The x axis is the bus number = position of the bus in the Node table (1, 2, …), the same
numbering the solver uses; the bus name is shown in the tooltip.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from PySide6.QtCharts import QAreaSeries, QChart, QLineSeries, QScatterSeries, QValueAxis
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPen

BLUE = QColor("#1f6fd1")
RED = QColor("#c62828")
GREY = QColor("#9aa3ad")
BAND_FILL = QColor(46, 139, 87, 60)          # light green, transparent
BAND_EDGE = QColor("#2e8b57")


def profile_frame(result) -> pd.DataFrame:
    """Bus table with the bus number (x) and a flag for buses outside their voltage limits."""
    b = result.bus.reset_index(drop=True)
    b = b.assign(x=np.arange(1, len(b) + 1, dtype=float))
    vm = b["vm_pu"]
    b["outside"] = vm.notna() & ((vm < b["min_vm_pu"] - 1e-9) | (vm > b["max_vm_pu"] + 1e-9))
    return b


def bus_tooltip(row) -> str:
    if not np.isfinite(row.vm_pu):
        return f"{row['name']} (bus {int(row.x)}): de-energized"
    return (f"{row['name']}  (bus {int(row.x)}, {row.type})\n"
            f"|V| = {row.vm_pu:.4f} pu,  θ = {row.va_degree:.3f}°\n"
            f"limits {row.min_vm_pu:g} – {row.max_vm_pu:g} pu"
            + ("\nOUTSIDE LIMITS" if row.outside else ""))


def _bus_axis(n: int, max_ticks: int = 15) -> QValueAxis:
    ax = QValueAxis()
    ax.setTitleText("bus number (row in the Node table)")
    ax.setLabelFormat("%d")
    ax.setRange(0.5, n + 0.5)
    step = next(s for s in (1, 2, 5, 10, 20, 25, 50, 100, 250, 500, 1000, 10 ** 9) if n / s <= max_ticks)
    ax.setTickType(QValueAxis.TicksDynamic)
    ax.setTickAnchor(0)
    ax.setTickInterval(step)
    return ax


def _value_axis(title: str, values: np.ndarray, fmt: str, min_pad: float) -> QValueAxis:
    values = values[np.isfinite(values)]
    lo, hi = (float(values.min()), float(values.max())) if values.size else (0.0, 1.0)
    pad = max(0.08 * (hi - lo), min_pad)
    ax = QValueAxis()
    ax.setTitleText(title)
    ax.setLabelFormat(fmt)
    ax.setRange(lo - pad, hi + pad)
    ax.applyNiceNumbers()
    return ax


def _dots(name: str, color: QColor, size: float) -> QScatterSeries:
    s = QScatterSeries()
    s.setName(name)
    s.setColor(color)
    s.setBorderColor(color)
    s.setMarkerSize(size)
    return s


def _finish(chart: QChart, series: list, ax_x: QValueAxis, ax_y: QValueAxis) -> None:
    chart.addAxis(ax_x, Qt.AlignBottom)
    chart.addAxis(ax_y, Qt.AlignLeft)
    for s in series:
        s.attachAxis(ax_x)
        s.attachAxis(ax_y)


def voltage_profile_chart(result, small: bool = False) -> tuple[QChart, list[QScatterSeries]]:
    """|V| of every bus, its min/max_vm_pu band, buses outside the band in red.
    Returns the chart and the dot series (the window attaches tooltips to them)."""
    b = profile_frame(result)
    n = len(b)
    size = 5 if n > 150 or small else 7
    chart = QChart()
    chart.setTitle("Bus voltage magnitude")
    chart.legend().setAlignment(Qt.AlignTop)
    series = []

    lim_ok = np.isfinite(b["min_vm_pu"]).all() and np.isfinite(b["max_vm_pu"]).all()
    if lim_ok:
        upper, lower = QLineSeries(), QLineSeries()
        for x, lo, hi in zip(b.x, b.min_vm_pu, b.max_vm_pu):
            upper.append(QPointF(x, hi))
            lower.append(QPointF(x, lo))
        band = QAreaSeries(upper, lower)
        upper.setParent(band)                    # the area series does not own its edge lines:
        lower.setParent(band)                    # give them a Qt parent so Python cannot delete them
        band.setName("allowed band (min/max_vm_pu)")
        band.setColor(BAND_FILL)
        pen = QPen(BAND_EDGE); pen.setStyle(Qt.DashLine); pen.setWidthF(1.0)
        band.setPen(pen)
        chart.addSeries(band); series.append(band)

    on = b[b["vm_pu"].notna()]
    line = QLineSeries()
    pen = QPen(GREY); pen.setWidthF(1.0)
    line.setPen(pen)
    for x, v in zip(on.x, on.vm_pu):
        line.append(QPointF(x, v))
    chart.addSeries(line); series.append(line)

    ok = _dots("|V| within limits", BLUE, size)
    bad = _dots(f"|V| outside limits ({int(b.outside.sum())})", RED, size + 2)
    for x, v, out in zip(on.x, on.vm_pu, on.outside):
        (bad if out else ok).append(QPointF(x, v))
    chart.addSeries(ok); chart.addSeries(bad); series += [ok, bad]
    chart.legend().markers(line)[0].setVisible(False)

    values = np.concatenate([on.vm_pu.to_numpy(float),
                             b.min_vm_pu.to_numpy(float) if lim_ok else [],
                             b.max_vm_pu.to_numpy(float) if lim_ok else []])
    _finish(chart, series, _bus_axis(n), _value_axis("|V| (pu)", values, "%.3f", 0.005))
    return chart, [ok, bad]


def angle_profile_chart(result, small: bool = False) -> tuple[QChart, list[QScatterSeries]]:
    """Voltage angle of every bus (degrees)."""
    b = profile_frame(result)
    on = b[b["va_degree"].notna()]
    n = len(b)
    chart = QChart()
    chart.setTitle("Bus voltage angle")
    chart.legend().setVisible(False)
    line = QLineSeries()
    pen = QPen(GREY); pen.setWidthF(1.0)
    line.setPen(pen)
    dots = _dots("θ", BLUE, 5 if n > 150 or small else 7)
    for x, a in zip(on.x, on.va_degree):
        line.append(QPointF(x, a))
        dots.append(QPointF(x, a))
    chart.addSeries(line); chart.addSeries(dots)
    _finish(chart, [line, dots], _bus_axis(n, max_ticks=8),
            _value_axis("θ (degrees)", on.va_degree.to_numpy(float), "%.1f", 0.5))
    return chart, [dots]
