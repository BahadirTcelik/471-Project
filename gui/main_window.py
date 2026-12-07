"""Main window: case tables on top, results below, solver settings and summary on the right."""

from __future__ import annotations

import sys
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
from PySide6.QtCharts import QChart, QChartView, QLineSeries, QLogValueAxis, QScatterSeries, QValueAxis
from PySide6.QtCore import QPointF, Qt, QUrl
from PySide6.QtGui import QAction, QCursor, QDesktopServices, QKeySequence, QPainter
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QHeaderView, QInputDialog, QLabel,
                               QLineEdit, QMainWindow, QMessageBox, QPushButton, QSpinBox,
                               QSplitter, QTableView, QTabWidget, QTextBrowser, QToolBar,
                               QToolTip, QVBoxLayout, QWidget)

from loadflow import CaseFormatError, Network, NetworkError, load_case, save_case
from loadflow.compare import Comparison, compare_with_reference
from loadflow.newton import SolverOptions
from loadflow.results import LoadFlowResult
from loadflow.schema import INPUT_TABLES
from loadflow.solver import METHODS, run_load_flow

from .charts import angle_profile_chart, bus_tooltip, profile_frame, voltage_profile_chart
from .diagram import NetworkDiagram
from .dialogs import AddElementDialog
from .report import save_report_pdf
from .table_models import RED, YELLOW, DataFrameModel, NetworkTableModel, delegates_for

APP_NAME = "EE471 Load Flow"
COLORS = ["#1f6fd1", "#d9822b", "#2e8b57"]      # convergence plot: one colour per method


def resource_path(relative: str) -> Path:
    """Path to a bundled file, both when run from source and from the PyInstaller .exe."""
    base = getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent)
    return Path(base) / relative


def layout_file_for(case_path: Path) -> Path:
    """Where the moved diagram positions of a case are kept: next to the case file, except for the
    examples inside the .exe (a temporary folder), whose layouts go to the user's home folder."""
    case_path = Path(case_path).resolve()
    bundle = getattr(sys, "_MEIPASS", None)
    if bundle and Path(bundle).resolve() in case_path.parents:
        return Path.home() / ".ee471_loadflow" / "layouts" / f"{case_path.stem}.layout.json"
    return case_path.with_name(case_path.stem + ".layout.json")


def make_view(model, editable=False) -> QTableView:
    v = QTableView()
    v.setModel(model)
    v.setAlternatingRowColors(True)
    v.setSelectionBehavior(QAbstractItemView.SelectRows)
    v.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
    v.horizontalHeader().setDefaultSectionSize(95)
    v.verticalHeader().setDefaultSectionSize(22)
    if editable:
        v.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed
                          | QAbstractItemView.AnyKeyPressed)
    return v


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.net: Network | None = None
        self.path: Path | None = None
        self.result: LoadFlowResult | None = None
        self.result_stale = False
        self.resize(1500, 920)

        self._build_actions()
        self._build_input_tabs()
        self._build_result_tabs()
        self._build_side_panel()

        left = QSplitter(Qt.Vertical)
        left.addWidget(self.input_tabs)
        left.addWidget(self.result_tabs)
        left.setSizes([430, 470])
        main = QSplitter(Qt.Horizontal)
        main.addWidget(left)
        main.addWidget(self.side)
        main.setSizes([1130, 370])
        self.setCentralWidget(main)
        self._update_title()
        self.statusBar().showMessage("Open a case: File → Open case… or File → Open example")

    # ================================================================== construction
    def _build_actions(self):
        mb = self.menuBar()
        m_file = mb.addMenu("&File")
        self.act_open = QAction("&Open case…", self, shortcut=QKeySequence.Open, triggered=self.open_case)
        m_file.addAction(self.act_open)
        m_ex = m_file.addMenu("Open &example")
        for p in sorted(resource_path("cases/json").glob("*.json"), key=lambda p: int("".join(filter(str.isdigit, p.stem)) or 0)):
            m_ex.addAction(QAction(p.stem.upper(), self, triggered=lambda _=False, p=p: self.load(p)))
        self.act_save = QAction("&Save case as…", self, shortcut=QKeySequence.Save, triggered=self.save_case)
        self.act_export = QAction("&Export results to Excel…", self, shortcut="Ctrl+E", triggered=self.export_results)
        self.act_report = QAction("Save &report (PDF)…", self, shortcut="Ctrl+R", triggered=self.save_report)
        self.act_report.setToolTip("One-click PDF: settings, result, losses, violations, most loaded branches,\n"
                                   "voltage profile and the result of every bus")
        m_file.addAction(self.act_save)
        m_file.addAction(self.act_export)
        m_file.addAction(self.act_report)
        m_file.addSeparator()
        m_file.addAction(QAction("E&xit", self, shortcut=QKeySequence.Quit, triggered=self.close))

        m_tools = mb.addMenu("&Tools")
        self.act_scale = QAction("Scale all loads…", self, triggered=self.scale_loads)
        self.act_validate = QAction("Validate network", self, triggered=self.validate_network)
        m_tools.addAction(self.act_scale)
        m_tools.addAction(self.act_validate)

        self.act_run = QAction("▶  Run load flow", self, shortcut="F5", triggered=self.run)
        mb.addMenu("&Run").addAction(self.act_run)
        mb.addMenu("&Help").addAction(QAction("About", self, triggered=self.about))

        tb = QToolBar("Main"); tb.setMovable(False)
        for a in (self.act_open, self.act_save, self.act_run, self.act_export, self.act_report):
            tb.addAction(a)
        self.addToolBar(tb)
        self._set_enabled(False)

    def _build_input_tabs(self):
        self.input_tabs = QTabWidget()
        self.input_models: dict[str, NetworkTableModel] = {}
        self.input_views: dict[str, QTableView] = {}
        for table in INPUT_TABLES:
            model = NetworkTableModel(lambda: self.net, table)
            model.edited.connect(self.on_edited)
            model.error.connect(self.on_edit_error)
            view = make_view(model, editable=True)
            for col, dlg in delegates_for(table, lambda: self.net, view).items():
                view.setItemDelegateForColumn(col, dlg)

            page = QWidget(); lay = QVBoxLayout(page); lay.setContentsMargins(2, 2, 2, 2)
            if table != "Network":
                bar = QHBoxLayout()
                add = QPushButton(f"Add {table}"); add.clicked.connect(lambda _=False, t=table: self.add_element(t))
                rem = QPushButton("Delete selected"); rem.clicked.connect(lambda _=False, t=table: self.delete_selected(t))
                bar.addWidget(add); bar.addWidget(rem)
                bar.addWidget(QLabel("  Double-click a cell to edit. Grey columns are read-only."))
                bar.addStretch()
                lay.addLayout(bar)
            lay.addWidget(view)
            self.input_tabs.addTab(page, table)
            self.input_models[table] = model
            self.input_views[table] = view

    def _build_result_tabs(self):
        self.result_tabs = QTabWidget()
        self.res_models: dict[str, DataFrameModel] = {}
        self.res_views: list[QTableView] = []
        for key, title in [("bus", "Bus voltages"), ("line", "Lines"), ("transformer", "Transformers"),
                           ("sources", "Generators / slack"), ("consumers", "Loads / shunts")]:
            m = DataFrameModel()
            self.res_models[key] = m
            v = make_view(m)
            self.res_views.append(v)
            self.result_tabs.addTab(v, title)

        # Reference check: our result against the Result_* tables stored in the case file
        ref_tab = QWidget()
        lay = QVBoxLayout(ref_tab)
        lay.setContentsMargins(6, 6, 6, 6)
        self.ref_label = QLabel("Run a load flow to compare it with the reference results in the case file.")
        self.ref_label.setWordWrap(True)
        self.ref_label.setTextFormat(Qt.RichText)
        self.ref_summary = DataFrameModel()
        ref_summary_view = make_view(self.ref_summary)
        self.res_views.append(ref_summary_view)
        self.ref_details = QTabWidget()
        self._ref_detail_models: list[DataFrameModel] = []
        split = QSplitter(Qt.Vertical)
        split.addWidget(ref_summary_view)
        split.addWidget(self.ref_details)
        split.setSizes([260, 320])
        lay.addWidget(self.ref_label)
        lay.addWidget(split)
        self.ref_tab = ref_tab
        self.result_tabs.addTab(ref_tab, "Reference check")
        self.comparison: Comparison | None = None

        # Convergence: chart + table
        self.chart_view = QChartView(); self.chart_view.setRenderHint(QPainter.Antialiasing)
        self._new_chart()
        cv = self.chart_view
        self.res_models["convergence"] = DataFrameModel(digits=4, clip_zero=False)
        conv = QSplitter(Qt.Horizontal)
        conv_view = make_view(self.res_models["convergence"])
        self.res_views.append(conv_view)
        conv.addWidget(cv); conv.addWidget(conv_view)
        conv.setSizes([700, 250])
        self.conv_tab = conv
        self.result_tabs.addTab(conv, "Convergence")

        # Voltage profile: |V| with the allowed band, angles next to it (right after Bus voltages)
        self.vprof_view, self.aprof_view = QChartView(), QChartView()
        prof = QSplitter(Qt.Horizontal)
        for v in (self.vprof_view, self.aprof_view):
            v.setRenderHint(QPainter.Antialiasing)
            v.setChart(QChart())
            prof.addWidget(v)
        prof.setSizes([680, 420])
        self.result_tabs.insertTab(1, prof, "Voltage profile")

        # Network diagram: automatic single-line diagram, coloured with the result after a run
        self.diagram = NetworkDiagram()
        self.diagram.status.connect(lambda msg: self.statusBar().showMessage(msg, 6000))
        self.result_tabs.insertTab(2, self.diagram, "Network diagram")

        self.messages = QTextBrowser()
        self.result_tabs.addTab(self.messages, "Messages")

    def _build_side_panel(self):
        self.side = QWidget(); lay = QVBoxLayout(self.side)

        box = QGroupBox("Solution method"); form = QFormLayout(box)
        self.method = QComboBox()
        self.method.addItems(list(METHODS))
        self.method.setToolTip("Fast Decoupled versions differ in where the series resistance is dropped:\n"
                               "XB: B' = 1/x, B'' with r (classic).  BX: B' with r, B'' = 1/x.\n"
                               "BX usually copes better with high R/X branches.")
        self.tol = QLineEdit("1e-8"); self.tol.setToolTip("Stop when max |ΔP|, |ΔQ| < tolerance (pu on system base)")
        self.max_it = QSpinBox(); self.max_it.setRange(1, 500); self.max_it.setValue(30)
        self.flat = QCheckBox("Flat start"); self.flat.setChecked(True)
        self.flat.setToolTip("Unchecked: start from the previous solution (if the bus set is unchanged)")
        form.addRow("Method", self.method)
        form.addRow("Tolerance (pu)", self.tol)
        form.addRow("Max iterations", self.max_it)
        self.qlim = QCheckBox("Enforce generator Q limits (PV↔PQ)")
        self.qlim.setToolTip("PV buses whose generators exceed min/max_q_mvar are switched to PQ with Q at the limit.\n"
                             "A bus held at a limit returns to PV when its voltage moves to the wrong side of the\n"
                             "set point (above it at Q_max, below it at Q_min).\n"
                             "Off by default: the reference results in the case files do not apply Q limits.")
        form.addRow("", self.flat)
        form.addRow("", self.qlim)
        self.run_btn = QPushButton("▶  Run load flow  (F5)")
        self.run_btn.setMinimumHeight(36)
        self.run_btn.clicked.connect(self.run)
        form.addRow(self.run_btn)
        self.cmp_btn = QPushButton("Compare methods (NR, FDLF XB, FDLF BX)")
        self.cmp_btn.setToolTip("Solve with every method from a flat start and plot all convergence curves")
        self.cmp_btn.clicked.connect(self.compare_methods)
        form.addRow(self.cmp_btn)
        lay.addWidget(box)

        sbox = QGroupBox("Summary"); sl = QVBoxLayout(sbox)
        self.summary = QTextBrowser(); sl.addWidget(self.summary)
        lay.addWidget(sbox, 1)
        self.run_btn.setEnabled(False)
        self.cmp_btn.setEnabled(False)

    # ================================================================== file handling
    def open_case(self):
        start = str(self.path.parent if self.path else resource_path("cases/json"))
        fn, _ = QFileDialog.getOpenFileName(self, "Open case", start, "Case files (*.json)")
        if fn:
            self.load(Path(fn))

    def load(self, path: Path):
        try:
            net = load_case(path)
        except (CaseFormatError, OSError, KeyError, ValueError) as e:
            QMessageBox.critical(self, "Cannot open case", f"{path.name}:\n{e}")
            return
        self.net, self.path, self.result = net, path, None
        self.result_stale = False
        self._refresh_inputs()
        for m in self.res_models.values():
            m.set_frame(pd.DataFrame())
        self._new_chart()
        self.messages.clear()
        self.comparison = None
        self.ref_summary.set_frame(pd.DataFrame())
        self.ref_details.clear()
        self.ref_label.setText("Run a load flow to compare it with the reference results in the case file.")
        self.diagram.set_layout_file(layout_file_for(path), net.name)
        self.diagram.show_network(net, None, refit=True)
        self.summary.setHtml(f"<b>{net.name}</b> loaded.<br>{net.summary()}<br><br>Press <b>Run</b>.")
        self._set_enabled(True)
        self._update_title()
        self.statusBar().showMessage(f"Loaded {path}", 5000)

    def save_case(self):
        if not self.net:
            return
        fn, _ = QFileDialog.getSaveFileName(self, "Save case as", str(self.path or "case.json"),
                                            "Case files (*.json)")
        if fn:
            save_case(self.net, fn)
            self.path = Path(fn)
            self.diagram.set_layout_file(layout_file_for(self.path), self.net.name, keep_positions=True)
            self._update_title()
            self.statusBar().showMessage(f"Saved {fn}", 5000)

    def export_results(self):
        if not self.result:
            QMessageBox.information(self, APP_NAME, "Run a load flow first.")
            return
        default = (self.path.with_name(self.path.stem + "_results.xlsx") if self.path else "results.xlsx")
        fn, _ = QFileDialog.getSaveFileName(self, "Export results", str(default), "Excel (*.xlsx)")
        if not fn:
            return
        r = self.result
        summary = pd.DataFrame({"quantity": list(r.totals), "value": list(r.totals.values())})
        o = self.run_options
        summary = pd.concat([pd.DataFrame({
            "quantity": ["case", "method", "tolerance_pu", "enforce_q_limits", "converged", "iterations", "message"],
            "value": [self.net.name, o.method, o.tolerance, o.enforce_q_limits, r.converged,
                      r.solver.iterations, r.solver.message]}), summary])
        with pd.ExcelWriter(fn) as xw:
            summary.to_excel(xw, sheet_name="Summary", index=False)
            for name, df in [("Bus", r.bus), ("Line", r.line), ("Transformer", r.transformer),
                             ("ExternalGrid", r.external_grid), ("Generator", r.generator),
                             ("Load", r.load), ("Shunt", r.shunt),
                             ("Convergence", self.res_models["convergence"].frame())]:
                df.to_excel(xw, sheet_name=name, index=False)
            if r.violations:
                pd.DataFrame({"violation": r.violations}).to_excel(xw, sheet_name="Violations", index=False)
            if r.solver.notes:
                pd.DataFrame({"note": r.solver.notes}).to_excel(xw, sheet_name="Q limits", index=False)
            if self.comparison is not None and self.comparison.usable:
                self.comparison.summary.to_excel(xw, sheet_name="Reference check", index=False)
        self.statusBar().showMessage(f"Results exported to {fn}", 5000)

    def save_report(self):
        """One-click PDF report of the last run (asks to run again if the case changed since)."""
        if not self.result:
            QMessageBox.information(self, APP_NAME, "Run a load flow first.")
            return
        if self.result_stale:
            ans = QMessageBox.question(self, APP_NAME, "The system was modified after the last run.\n"
                                       "Run the load flow again before making the report?")
            if ans != QMessageBox.Yes:
                return
            self.run()
            if self.result_stale:          # the run was refused (e.g. invalid network)
                return
        default = (self.path.with_name(self.path.stem + "_report.pdf") if self.path else Path("report.pdf"))
        fn, _ = QFileDialog.getSaveFileName(self, "Save report", str(default), "PDF (*.pdf)")
        if not fn:
            return
        try:
            save_report_pdf(fn, self.net.name, self.path.name if self.path else "(not saved)",
                            self.run_options, self.result,
                            self._q_limit_text().replace(" (see Messages)", ""), self.comparison,
                            net=self.net, positions=self.diagram.positions, show_p=self.diagram.show_p)
        except OSError as e:
            QMessageBox.critical(self, "Cannot save report", str(e))
            return
        self.statusBar().showMessage(f"Report saved to {fn}", 8000)
        if QMessageBox.question(self, APP_NAME, f"Report saved:\n{fn}\n\nOpen it now?") == QMessageBox.Yes:
            QDesktopServices.openUrl(QUrl.fromLocalFile(fn))

    # ================================================================== editing
    def add_element(self, table: str):
        dlg = AddElementDialog(self.net, table, self)
        if dlg.exec():
            self.on_edited()
            v = self.input_views[table]
            v.scrollToBottom(); v.selectRow(self.input_models[table].rowCount() - 1)
            self.statusBar().showMessage(f"Added {table} {dlg.new_id}", 5000)

    def delete_selected(self, table: str):
        view, model = self.input_views[table], self.input_models[table]
        rows = sorted({i.row() for i in view.selectionModel().selectedRows()})
        if not rows:
            QMessageBox.information(self, APP_NAME, "Select one or more rows first (click the row number).")
            return
        ids = [model.element_id(r) for r in rows]
        if QMessageBox.question(self, "Delete", f"Delete {table} id(s) {ids}?") != QMessageBox.Yes:
            return
        try:
            for i in ids:
                self.net.remove_element(table, i)
        except NetworkError as e:
            QMessageBox.warning(self, "Cannot delete", str(e))
        self.on_edited()

    def scale_loads(self):
        if not self.net:
            return
        k, ok = QInputDialog.getDouble(self, "Scale all loads", "Multiply every load P and Q by:", 1.1, 0, 100, 3)
        if ok:
            for lid in self.net["Load"]["id"].tolist():
                row = self.net["Load"].set_index("id").loc[lid]
                self.net.update_element("Load", lid, p_mw=row.p_mw * k, q_mvar=row.q_mvar * k)
            self.on_edited()
            self.statusBar().showMessage(f"All loads scaled by {k}", 5000)

    def validate_network(self):
        if not self.net:
            return
        errors, warnings = self.net.validate()
        text = ("No problems found." if not errors and not warnings else
                "\n".join([f"ERROR: {e}" for e in errors] + [f"Warning: {w}" for w in warnings]))
        QMessageBox.information(self, "Validation", text)

    def on_edited(self):
        self._refresh_inputs()
        self.diagram.show_network(self.net, None)       # topology may have changed; results are stale
        if self.result is not None:
            self.result_stale = True
            self.summary.setHtml("<p style='background:#fff0be;padding:4px'><b>The system has been modified "
                                 "since the last run.</b> Press Run to update the results.</p>"
                                 + self._summary_html())
        self._update_title()

    def on_edit_error(self, msg: str):
        self.statusBar().showMessage("Rejected: " + msg, 8000)
        QMessageBox.warning(self, "Invalid value", msg)

    def _refresh_inputs(self):
        for t, m in self.input_models.items():
            m.refresh()
            n = m.rowCount()
            self.input_tabs.setTabText(INPUT_TABLES.index(t), t if t == "Network" else f"{t} ({n})")
            self.input_views[t].resizeColumnsToContents()

    # ================================================================== solving
    def _options(self, method: str | None = None, flat_start: bool | None = None) -> SolverOptions | None:
        try:
            tol = float(self.tol.text())
            if tol <= 0:
                raise ValueError
        except ValueError:
            QMessageBox.warning(self, APP_NAME, "Tolerance must be a positive number, e.g. 1e-8")
            return None
        return SolverOptions(method=method or self.method.currentText(), tolerance=tol,
                             max_iterations=self.max_it.value(),
                             flat_start=self.flat.isChecked() if flat_start is None else flat_start,
                             enforce_q_limits=self.qlim.isChecked())

    def run(self):
        if not self.net:
            return
        opts = self._options()
        if opts is None:
            return
        V0 = None
        if not opts.flat_start and self.result is not None and len(self.result.solver.V) == len(self.net["Node"]):
            V0 = self.result.solver.V
        self.ref_valid_at_run = self.net.reference_results_valid
        try:
            self.result = run_load_flow(self.net, opts, V0)
        except ValueError as e:
            QMessageBox.critical(self, "Cannot run load flow", str(e))
            return
        self.run_options = opts
        self.result_stale = False
        self._show_results()
        self._offer_newton_raphson()

    def _offer_newton_raphson(self):
        """FDLF failed: offer to solve the same case with Newton-Raphson (exact Jacobian).
        Not offered when Q limits leave no solution at all, since NR cannot help there."""
        r = self.result
        if r.converged or not self.run_options.method.startswith("Fast Decoupled") \
                or r.solver.message.startswith("No solution with generator Q limits"):
            return
        ans = QMessageBox.question(
            self, "Fast Decoupled did not converge",
            f"{r.solver.message}\n\nNewton-Raphson uses the exact Jacobian and does not rely on the "
            f"decoupling assumptions. Solve this case with Newton-Raphson now?")
        if ans == QMessageBox.Yes:
            self.method.setCurrentText("Newton-Raphson")
            self.run()

    def compare_methods(self):
        """Solve with every method from a flat start; show the selected method's results and
        both convergence curves on one chart (the picture used in the presentation)."""
        if not self.net:
            return
        runs = {}
        self.ref_valid_at_run = self.net.reference_results_valid
        for name in METHODS:
            opts = self._options(method=name, flat_start=True)
            if opts is None:
                return
            try:
                runs[name] = (opts, run_load_flow(self.net, opts))
            except ValueError as e:
                QMessageBox.critical(self, "Cannot run load flow", str(e))
                return
        self.run_options, self.result = runs[self.method.currentText()]
        self.result_stale = False
        self._show_results()

        hist = {n: r.solver.history for n, (_, r) in runs.items()}
        width = max(len(h) for h in hist.values())
        table = {"iteration": list(range(width))}
        for n, h in hist.items():
            table[n] = h + [np.nan] * (width - len(h))
        self.res_models["convergence"].set_frame(pd.DataFrame(table))
        self._plot_convergence(hist)
        rows = "".join(
            f"<tr><td>{n}</td><td align=right>{r.solver.iterations}</td>"
            f"<td align=right>{r.solver.elapsed_s * 1000:.1f} ms</td>"
            f"<td align=right>{r.totals['p_loss_mw']:.4f}</td><td>{'yes' if r.converged else 'NO'}</td></tr>"
            for n, (_, r) in runs.items())
        self.messages.setHtml("<p><b>Method comparison (flat start, same tolerance)</b></p>"
                              "<table border=1 cellpadding=4 cellspacing=0><tr><th>Method</th><th>Iterations</th>"
                              "<th>Time</th><th>P loss (MW)</th><th>Converged</th></tr>" + rows + "</table>"
                              + self._msg_html)
        for v in self.res_views:
            v.resizeColumnsToContents()
        self.result_tabs.setCurrentWidget(self.conv_tab)

    def _show_results(self):
        r = self.result
        vm_low = lambda row: RED if np.isfinite(row.vm_pu) and not (row.min_vm_pu - 1e-9 <= row.vm_pu <= row.max_vm_pu + 1e-9) else None
        loaded = lambda row: RED if row.loading_percent > 100 else (YELLOW if row.loading_percent > 80 else None)

        def q_limit(row):
            if "max_q_mvar" in row and np.isfinite(row.max_q_mvar) and row.q_mvar > row.max_q_mvar + 1e-6:
                return RED
            if "min_q_mvar" in row and np.isfinite(row.min_q_mvar) and row.q_mvar < row.min_q_mvar - 1e-6:
                return RED
            return None

        def bus_color(row):
            return vm_low(row) or (YELLOW if row.type == "pq (Q limit)" else None)

        self.res_models["bus"].set_frame(r.bus, bus_color)
        self.res_models["line"].set_frame(r.line, loaded)
        self.res_models["transformer"].set_frame(r.transformer, loaded)
        slack = r.external_grid.assign(kind="ExternalGrid (slack)", vm_pu=np.nan, va_degree=np.nan,
                                       min_q_mvar=np.nan, max_q_mvar=np.nan)
        src = pd.concat([slack, r.generator.assign(kind="Generator")], ignore_index=True)
        self.res_models["sources"].set_frame(src[["kind", "id", "name", "node", "p_mw", "q_mvar", "vm_pu",
                                                  "va_degree", "min_q_mvar", "max_q_mvar"]], q_limit)
        cons = pd.concat([r.load.assign(kind="Load"), r.shunt.assign(kind="Shunt")], ignore_index=True)
        self.res_models["consumers"].set_frame(cons[["kind", "id", "name", "node", "p_mw", "q_mvar"]])
        self._show_reference()

        h = r.solver.history
        self.res_models["convergence"].set_frame(pd.DataFrame({"iteration": range(len(h)),
                                                               "max |mismatch| (pu)": h}))
        self._plot_convergence({self.run_options.method: h})
        self._plot_profiles()
        self.diagram.show_network(self.net, self.result)

        msgs = [f"<p><b>{self.run_options.method}: {r.solver.message}</b></p>"]
        if r.solver.notes:
            msgs.append("<b>Generator Q limits</b><ul>" + "".join(f"<li>{n}</li>" for n in r.solver.notes) + "</ul>")
        if r.model.warnings:
            msgs.append("<br><b>Model warnings</b><ul>" + "".join(f"<li>{w}</li>" for w in r.model.warnings) + "</ul>")
        _, val_warn = self.net.validate()
        if val_warn:
            msgs.append("<b>Validation warnings</b><ul>" + "".join(f"<li>{w}</li>" for w in val_warn) + "</ul>")
        if r.violations:
            msgs.append(f"<b>Operating limit violations ({len(r.violations)})</b><ul>"
                        + "".join(f"<li>{v}</li>" for v in r.violations) + "</ul>")
        self._msg_html = "".join(msgs)
        self.messages.setHtml(self._msg_html)
        self.summary.setHtml(self._summary_html())
        for v in self.res_views:
            v.resizeColumnsToContents()
        self.result_tabs.setCurrentIndex(0)
        self.statusBar().showMessage(r.solver.message, 8000)

    def _show_reference(self):
        """Reference check tab: a verdict, one row per compared quantity, and per-element details."""
        c = self.comparison = compare_with_reference(self.net, self.result, self.ref_valid_at_run,
                                                     self.run_options.enforce_q_limits)
        color = "#1b7f2a" if c.all_ok else ("#b00020" if c.usable else "#555555")
        text = f"<b style='color:{color}'>{escape(c.headline())}</b>"
        if c.usable and c.note:
            text += f"<br><span style='color:#a15c00'>{escape(c.note)}</span>"
        if c.usable:
            text += ("<br><span style='color:#555555'>Each row: the largest difference between this program "
                     "and the reference solution stored in the case file, and where it occurs. Tolerances: "
                     "1e-6 pu, 1e-5°, 1e-4 MW / MVAR / %, 1e-6 kA. Element by element below; red rows differ."
                     "</span>")
        self.ref_label.setText(text)
        s = c.summary
        if len(s):
            show = pd.DataFrame({
                "table": s.table, "quantity": s.quantity, "unit": s.unit, "elements": s.elements,
                "max |difference|": ["–" if not np.isfinite(x) else f"{x:.2e}" for x in s.max_abs_diff],
                "where": s["where"], "tolerance": [f"{t:g}" for t in s.tolerance],
                "result": np.where(s.ok, "match", "DIFFERENT")})
            self.ref_summary.set_frame(show, lambda row: RED if row["result"] != "match" else None)
        else:
            self.ref_summary.set_frame(pd.DataFrame())
        self.ref_details.clear()
        self._ref_detail_models = []
        for title, det in c.details.items():
            m = DataFrameModel()
            m.set_frame(det, lambda row: None if row["match"] else RED)
            v = make_view(m)
            v.resizeColumnsToContents()
            self._ref_detail_models.append(m)
            n_bad = int((~det["match"]).sum())
            self.ref_details.addTab(v, title + (f" ({n_bad} differ)" if n_bad else ""))

    def _new_chart(self):
        """A fresh chart for every run (simpler and more reliable than removing old axes)."""
        self.chart = QChart(); self.chart.legend().setAlignment(Qt.AlignTop)
        self.chart.setTitle("Max |mismatch| (pu) per iteration")
        self.chart_view.setChart(self.chart)

    def _plot_convergence(self, histories: dict[str, list[float]]):
        """One line (with dots) per method on a log axis."""
        self._new_chart()
        series = []
        for color, (name, h) in zip(COLORS, histories.items()):
            line, dots = QLineSeries(), QScatterSeries()
            line.setName(name); line.setColor(color)
            dots.setMarkerSize(7); dots.setColor(color); dots.setBorderColor(color)
            for i, v in enumerate(h):
                p = QPointF(i, max(v, 1e-16))
                line.append(p); dots.append(p)
            self.chart.addSeries(line); self.chart.addSeries(dots)
            self.chart.legend().markers(dots)[0].setVisible(False)
            series += [line, dots]
        allh = [v for h in histories.values() for v in h if np.isfinite(v)] or [1.0]
        n_it = max(len(h) for h in histories.values())
        ax_x = QValueAxis(); ax_x.setTitleText("iteration"); ax_x.setLabelFormat("%d")
        ax_x.setRange(0, max(n_it - 1, 1)); ax_x.setTickCount(min(max(n_it, 2), 11))
        lo = int(np.floor(np.log10(max(min(allh), 1e-16))))
        hi = int(np.ceil(np.log10(max(max(allh), 1e-16)))) + 1
        base = 10 if hi - lo <= 8 else 100          # one label per decade, or per two decades
        if base == 100:
            lo -= (lo % 2); hi += (hi % 2)
        ax_y = QLogValueAxis(); ax_y.setLabelFormat("%.0e"); ax_y.setBase(base)
        ax_y.setMinorTickCount(0); ax_y.setRange(10.0 ** lo, 10.0 ** hi)
        self.chart.addAxis(ax_x, Qt.AlignBottom); self.chart.addAxis(ax_y, Qt.AlignLeft)
        for s in series:
            s.attachAxis(ax_x); s.attachAxis(ax_y)

    def _plot_profiles(self):
        """Voltage magnitude and angle per bus; hovering a dot shows the bus name and its values."""
        frame = profile_frame(self.result)
        self.profile_charts = []                 # keep the Python objects alive while shown
        for view, make in ((self.vprof_view, voltage_profile_chart), (self.aprof_view, angle_profile_chart)):
            chart, dots = make(self.result)
            view.setChart(chart)
            self.profile_charts.append(chart)
            for d in dots:
                d.hovered.connect(lambda point, state, f=frame: self._bus_tip(f, point, state))

    @staticmethod
    def _bus_tip(frame, point, state):
        if not state:
            QToolTip.hideText()
            return
        i = int(round(point.x())) - 1
        if 0 <= i < len(frame):
            QToolTip.showText(QCursor.pos(), bus_tooltip(frame.iloc[i]))

    def _q_limit_text(self) -> str:
        r = self.result
        if not self.run_options.enforce_q_limits:
            return "not enforced"
        if not r.converged:
            return "enforced — <b>no solution</b> (see Messages)"
        n_held = int((r.bus["type"] == "pq (Q limit)").sum())
        n_back = sum("switched back PQ→PV" in note for note in r.solver.notes)
        return f"enforced, {n_held} bus(es) held at a limit" + (f", {n_back} returned to PV" if n_back else "")

    def _summary_html(self) -> str:
        r = self.result
        if r is None:
            return ""
        t = r.totals
        ok = r.converged
        color = "#1b7f2a" if ok else "#b00020"
        rows = [
            ("Case", self.net.name), ("Method", self.run_options.method),
            ("Q limits", self._q_limit_text()),
            ("Status", f"<span style='color:{color}'><b>{'CONVERGED' if ok else 'NOT CONVERGED'}</b></span>"),
            ("Iterations", r.solver.iterations), ("Solve time", f"{r.solver.elapsed_s * 1000:.1f} ms"),
            ("", ""),
            ("<b>Total P loss</b>", f"<b>{t['p_loss_mw']:.4f} MW</b>"),
            ("<b>Total Q loss</b>", f"<b>{t['q_loss_mvar']:.4f} MVAR</b>"),
            ("", ""),
            ("Generation", f"{t['p_generation_mw']:.2f} MW, {t['q_generation_mvar']:.2f} MVAR"),
            ("&nbsp;&nbsp;&nbsp;of which slack", f"{t['p_slack_mw']:.2f} MW, {t['q_slack_mvar']:.2f} MVAR"),
            ("Load", f"{t['p_load_mw']:.2f} MW, {t['q_load_mvar']:.2f} MVAR"),
            ("Shunts", f"{t['p_shunt_mw']:.2f} MW, {t['q_shunt_mvar']:.2f} MVAR"),
        ]
        vm = r.bus["vm_pu"]
        if vm.notna().any():
            lo, hi = r.bus.loc[vm.idxmin()], r.bus.loc[vm.idxmax()]
            rows += [("", ""), ("Lowest |V|", f"{lo.vm_pu:.4f} pu at {lo['name']}"),
                     ("Highest |V|", f"{hi.vm_pu:.4f} pu at {hi['name']}")]
        c = self.comparison
        if c is not None and c.usable:
            verdict = (f"<span style='color:#1b7f2a'>all {c.n_quantities} quantities match</span>" if c.all_ok else
                       f"<span style='color:#b00020'>{c.n_quantities - c.n_ok} of {c.n_quantities} differ</span>")
            rows += [("", ""), ("Reference check", verdict + " (see tab)"),
                     ("Max |ΔV|, |Δθ| vs reference", f"{c.max_diff('Buses', 'vm_pu'):.1e} pu, "
                                                     f"{c.max_diff('Buses', 'va_degree'):.1e}°")]
        rows += [("", ""), ("Limit violations", f"{len(r.violations)} (see Messages)")]
        html = "<table cellspacing=3>" + "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in rows) + "</table>"
        return html

    # ================================================================== misc
    def _set_enabled(self, on: bool):
        for a in (self.act_save, self.act_export, self.act_report, self.act_run, self.act_scale, self.act_validate):
            a.setEnabled(on)
        if hasattr(self, "run_btn"):
            self.run_btn.setEnabled(on)
            self.cmp_btn.setEnabled(on)

    def _update_title(self):
        if self.net is None:
            self.setWindowTitle(APP_NAME)
            return
        mod = "" if self.net.reference_results_valid else "  [modified]"
        self.setWindowTitle(f"{APP_NAME} — {self.net.name} ({self.path.name if self.path else ''}){mod}")

    def about(self):
        QMessageBox.about(self, APP_NAME, "<b>EE471 Load Flow</b><br>Newton–Raphson load flow tool<br>"
                                          "METU EE471 Power System Analysis I — 2026–2027 Fall term project")
