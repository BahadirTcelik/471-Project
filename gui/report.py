"""One-click load flow report (PDF).

First page: settings, result, losses and power balance, voltages with the voltage profile chart,
limit violations, the most loaded branches and the Q-limit notes. Then an appendix with the
result of every bus. Built as HTML in a QTextDocument and printed with QPdfWriter (part of QtGui),
so nothing outside PySide6 is needed and it works the same in the .exe.
"""

from __future__ import annotations

import datetime as dt
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
from PySide6.QtCharts import QChartView
from PySide6.QtCore import QMarginsF, QRectF, QSizeF, Qt, QUrl
from PySide6.QtGui import QFont, QImage, QPageLayout, QPageSize, QPainter, QPdfWriter, QTextDocument

from .charts import profile_frame, voltage_profile_chart

TOP_BRANCHES = 5
MAX_VIOLATIONS = 25
PAGE_WIDTH = 720.0                   # page width in document pixels; scaled to the A4 text width
CHART_W, CHART_H = 700, 280          # chart size on the page (document pixels)
CHART_SCALE = 3                      # rendered at 3x for a sharp image in the PDF


def chart_image(chart, w: int = CHART_W, h: int = CHART_H, scale: int = CHART_SCALE) -> QImage:
    """Render a chart off-screen at `scale` times its page size, so it stays sharp when printed."""
    view = QChartView(chart)
    view.setRenderHint(QPainter.Antialiasing)
    view.resize(w, h)
    view.grab()                          # lays the hidden view out (sizes the chart to w × h)
    img = QImage(w * scale, h * scale, QImage.Format_ARGB32)
    img.fill(Qt.white)
    painter = QPainter(img)
    painter.setRenderHint(QPainter.Antialiasing)
    view.scene().render(painter, QRectF(0, 0, w * scale, h * scale), QRectF(0, 0, w, h))
    painter.end()
    return img


def _table(rows, header=None, widths=None, align=None) -> str:
    """Small HTML table; rows are lists of already formatted cells."""
    def cells(row, tag):
        out = []
        for i, c in enumerate(row):
            a = f" align={align[i]}" if align else ""
            w = f" width='{widths[i]}'" if widths else ""
            out.append(f"<{tag}{a}{w}>{c}</{tag}>")
        return "".join(out)
    head = f"<tr style='background:#e8edf3'>{cells(header, 'th')}</tr>" if header else ""
    body = "".join(f"<tr>{cells(r, 'td')}</tr>" for r in rows)
    return f"<table border=1 cellspacing=0 cellpadding=3 width='100%'>{head}{body}</table>"


def _fmt(x, digits=2) -> str:
    if x is None or not np.isfinite(x):
        return "–"
    if abs(x) < 0.5 * 10 ** -digits:          # no "-0.00"
        x = 0.0
    return f"{x:.{digits}f}"


def most_loaded_branches(result, n: int = TOP_BRANCHES) -> pd.DataFrame:
    ln = result.line.assign(kind="Line", a=result.line.from_node, b=result.line.to_node, p=result.line.p_from_mw)
    tr = result.transformer.assign(kind="Transformer", a=result.transformer.hv_node,
                                   b=result.transformer.lv_node, p=result.transformer.p_hv_mw)
    both = pd.concat([ln[["kind", "id", "a", "b", "p", "pl_mw", "loading_percent"]],
                      tr[["kind", "id", "a", "b", "p", "pl_mw", "loading_percent"]]], ignore_index=True)
    both = both[np.isfinite(both.loading_percent)]
    return both.sort_values("loading_percent", ascending=False).head(n)


def report_html(case_name: str, case_file: str, options, result, q_limits_text: str,
                comparison=None, created: dt.datetime | None = None) -> str:
    r, t = result, result.totals
    created = created or dt.datetime.now()
    ok = r.converged
    status = (f"<b style='color:#1b7f2a'>CONVERGED</b>" if ok else f"<b style='color:#b00020'>NOT CONVERGED</b>")
    h = [f"<h2>Load flow report — {escape(case_name)}</h2>",
         f"<p style='color:#555'>Case file: {escape(case_file)} &nbsp;·&nbsp; {created:%d %B %Y, %H:%M}"
         f" &nbsp;·&nbsp; EE471 Load Flow</p>"]

    h.append("<h3>Settings and result</h3>")
    h.append(_table([
        ["Method", escape(options.method), "Status", status],
        ["Tolerance", f"{options.tolerance:g}".replace("e-0", "e-") + " pu", "Iterations", str(r.solver.iterations)],
        ["Max iterations", str(options.max_iterations), "Solve time", f"{r.solver.elapsed_s * 1000:.1f} ms"],
        ["Start", "flat" if options.flat_start else "previous solution", "Generator Q limits", q_limits_text],
    ], widths=["18%", "32%", "18%", "32%"]))
    h.append(f"<p><i>{escape(r.solver.message)}</i></p>")
    if not ok:
        h.append("<p style='color:#b00020'><b>The load flow did not converge: the numbers below are those of "
                 "the last iterate (or last converged round) and must not be used as a solution.</b></p>")

    h.append("<h3>Losses and power balance</h3>")
    h.append(_table([
        ["<b>Total losses</b>", f"<b>{_fmt(t['p_loss_mw'], 4)}</b>", f"<b>{_fmt(t['q_loss_mvar'], 4)}</b>"],
        ["Generation", _fmt(t["p_generation_mw"]), _fmt(t["q_generation_mvar"])],
        ["&nbsp;&nbsp;of which slack", _fmt(t["p_slack_mw"]), _fmt(t["q_slack_mvar"])],
        ["Load", _fmt(t["p_load_mw"]), _fmt(t["q_load_mvar"])],
        ["Shunts", _fmt(t["p_shunt_mw"]), _fmt(t["q_shunt_mvar"])],
    ], header=["", "P (MW)", "Q (MVAR)"], widths=["40%", "30%", "30%"], align=["left", "right", "right"]))

    b = profile_frame(r)
    on = b[b.vm_pu.notna()]
    h.append("<h3>Bus voltages</h3>")
    if len(on):
        lo, hi = on.loc[on.vm_pu.idxmin()], on.loc[on.vm_pu.idxmax()]
        line = (f"Lowest |V| <b>{lo.vm_pu:.4f} pu</b> at {escape(lo['name'])}, highest <b>{hi.vm_pu:.4f} pu</b> "
                f"at {escape(hi['name'])}. <b>{int(b.outside.sum())}</b> of {len(b)} buses outside their "
                f"min/max_vm_pu limits")
        dead = len(b) - len(on)
        line += f"; {dead} bus(es) de-energized." if dead else "."
        h.append(f"<p>{line}</p>")
    if comparison is not None and comparison.usable:
        color = "#1b7f2a" if comparison.all_ok else "#b00020"
        h.append(f"<p><b>Reference check:</b> <span style='color:{color}'>{escape(comparison.headline())}</span>"
                 + (f" <i>{escape(comparison.note)}</i>" if comparison.note else "") + "</p>")
    h.append(f"<p align=center><img src='chart:vprofile' width='{CHART_W}' height='{CHART_H}'></p>")

    h.append(f"<h3>Operating limit violations ({len(r.violations)})</h3>")
    if r.violations:
        shown = r.violations[:MAX_VIOLATIONS]
        more = len(r.violations) - len(shown)
        h.append("<ul>" + "".join(f"<li>{escape(v)}</li>" for v in shown) + "</ul>")
        if more:
            h.append(f"<p>… and {more} more (all of them are in the Messages tab and the Excel export).</p>")
    else:
        h.append("<p>None: every bus voltage, branch loading and generator Q is within its limits.</p>")

    h.append("<h3>Most loaded branches</h3>")
    top = most_loaded_branches(r)
    if len(top):
        h.append(_table([[f"{k} {i}", f"{escape(str(a))} – {escape(str(c))}", f"{lp:.1f}", _fmt(p), _fmt(pl, 3)]
                         for k, i, a, c, p, pl, lp in top[["kind", "id", "a", "b", "p", "pl_mw",
                                                           "loading_percent"]].itertuples(index=False)],
                        header=["Branch", "From – to", "Loading (%)", "P sent (MW)", "Losses (MW)"],
                        widths=["20%", "34%", "15%", "16%", "15%"],
                        align=["left", "left", "right", "right", "right"]))
    else:
        h.append("<p>No branch has a current rating (max_i_ka), so loadings cannot be computed.</p>")

    if r.solver.notes:
        h.append("<h3>Generator Q limits</h3><ul>"
                 + "".join(f"<li>{escape(n)}</li>" for n in r.solver.notes) + "</ul>")

    # Appendix: every bus
    rows = []
    for row in b.itertuples(index=False):
        bg = " style='background:#ffd6d6'" if row.outside else ""
        rows.append(f"<tr{bg}><td align=right>{int(row.x)}</td><td>{escape(str(row.name))}</td><td>{row.type}</td>"
                    f"<td align=right>{_fmt(row.vm_pu, 4)}</td><td align=right>{_fmt(row.va_degree, 3)}</td>"
                    f"<td align=right>{_fmt(row.p_mw)}</td><td align=right>{_fmt(row.q_mvar)}</td></tr>")
    h.append("<div style='page-break-before: always'></div>")
    h.append("<h3>Appendix: bus results</h3>"
             "<p style='color:#555'>P and Q are the net injections (generation − load − shunt), "
             "as in the Bus voltages tab. Red rows: |V| outside the bus limits.</p>")
    h.append("<table border=1 cellspacing=0 cellpadding=2 width='100%'>"
             "<tr style='background:#e8edf3'><th>No.</th><th>Bus</th><th>Type</th><th>|V| (pu)</th>"
             "<th>θ (deg)</th><th>P (MW)</th><th>Q (MVAR)</th></tr>" + "".join(rows) + "</table>")
    return "\n".join(h)


def save_report_pdf(path: str | Path, case_name: str, case_file: str, options, result, q_limits_text: str,
                    comparison=None) -> Path:
    path = Path(path)
    chart, _ = voltage_profile_chart(result)
    image = chart_image(chart)
    writer = QPdfWriter(str(path))
    writer.setPageSize(QPageSize(QPageSize.A4))
    writer.setPageMargins(QMarginsF(15, 15, 15, 15), QPageLayout.Millimeter)
    writer.setTitle(f"Load flow report — {case_name}")
    writer.setCreator("EE471 Load Flow")

    doc = QTextDocument()
    font = QFont(); font.setPointSize(9)
    doc.setDefaultFont(font)
    doc.setDocumentMargin(0)
    # A page of PAGE_WIDTH document pixels with the shape of the printable A4 area; print_() scales
    # it to fit, so tables (width 100 %) and the chart line up with the page margins.
    area = writer.pageLayout().paintRectPoints()
    doc.setPageSize(QSizeF(PAGE_WIDTH, PAGE_WIDTH * area.height() / area.width()))
    doc.addResource(QTextDocument.ImageResource, QUrl("chart:vprofile"), image)
    doc.setHtml(report_html(case_name, case_file, options, result, q_limits_text, comparison))
    doc.print_(writer)
    return path
