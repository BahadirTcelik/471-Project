"""One-click PDF report (built off-screen)."""

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtCharts")

from PySide6.QtWidgets import QApplication  # noqa: E402

from gui.report import _fmt, most_loaded_branches, report_html, save_report_pdf  # noqa: E402
from loadflow.compare import compare_with_reference  # noqa: E402
from loadflow import load_case  # noqa: E402
from loadflow.newton import SolverOptions  # noqa: E402
from loadflow.solver import run_load_flow  # noqa: E402

CASES = Path(__file__).parent.parent / "cases" / "json"
app = QApplication.instance() or QApplication([])


def test_report_html_has_the_key_numbers():
    opts = SolverOptions()
    res = run_load_flow(load_case(CASES / "ieee14.json"), opts)
    html = report_html("IEEE 14", "ieee14.json", opts, res, "not enforced")
    for text in ["13.3933", "30.1224",                     # total losses
                 "CONVERGED", "Newton-Raphson", "1e-8 pu",
                 "Operating limit violations (3)", "Voltage at Bus 8",
                 "Most loaded branches", "Appendix: bus results", "page-break-before"]:
        assert text in html, text


def test_most_loaded_branches_sorted_and_limited():
    res = run_load_flow(load_case(CASES / "ieee118.json"))
    top = most_loaded_branches(res, 5)
    assert len(top) == 5
    assert list(top.loading_percent) == sorted(top.loading_percent, reverse=True)
    assert top.iloc[0].loading_percent == pytest.approx(355.39, abs=0.01)     # Transformer 0


def test_report_warns_when_not_converged():
    opts = SolverOptions(enforce_q_limits=True)
    res = run_load_flow(load_case(CASES / "ieee300.json"), opts)
    assert not res.converged
    html = report_html("IEEE 300", "ieee300.json", opts, res, "enforced — no solution")
    assert "NOT CONVERGED" in html and "must not be used as a solution" in html


def test_pdf_is_written(tmp_path):
    opts = SolverOptions()
    res = run_load_flow(load_case(CASES / "ieee30.json"), opts)
    out = save_report_pdf(tmp_path / "ieee30_report.pdf", "IEEE 30", "ieee30.json", opts, res, "not enforced")
    data = out.read_bytes()
    assert data.startswith(b"%PDF") and len(data) > 20_000         # text plus the chart image


def test_no_negative_zero():
    assert _fmt(-0.0001) == "0.00" and _fmt(-0.004, 2) == "0.00" and _fmt(-0.006, 2) == "-0.01"
    assert _fmt(float("nan")) == "–"


def test_report_states_the_reference_check():
    opts = SolverOptions()
    net = load_case(CASES / "ieee14.json")
    res = run_load_flow(net, opts)
    cmp = compare_with_reference(net, res, case_unmodified=True)
    html = report_html("IEEE 14", "ieee14.json", opts, res, "not enforced", cmp)
    assert "Reference check:" in html and "All 34 quantities match" in html
