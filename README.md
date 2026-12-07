# EE471 Load Flow Tool

Load flow tool (Newton–Raphson and Fast Decoupled, XB and BX) with a PySide6 user interface, for the METU
EE471 Power System Analysis I 2026–2027 Fall term project.

## Setup and running

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python main.py                         :: user interface
python main.py cases\json\ieee14.json  :: open a case directly
python -m pytest -q                    :: 168 tests, all cases against the reference results
python benchmark.py                    :: NR vs Fast Decoupled XB/BX table (iterations, time)
run_app.bat                            :: double-click: creates .venv, installs packages, starts the UI
build_exe.bat                          :: standalone release\EE471LoadFlow.exe (tests run first)
```

## Using the tool

1. **File → Open case…** (or **Open example**) loads a JSON case.
2. The upper tabs show the input tables. **Double-click a cell** to edit it, tick `in_service` to switch
   a line or transformer on/off, use **Add …** / **Delete selected** to add or remove elements.
   Bus names are chosen from a drop-down; invalid values are rejected with a message.
   **Tools → Scale all loads** multiplies every load by a factor.
3. Choose the method (**Newton-Raphson**, **Fast Decoupled (XB)** or **Fast Decoupled (BX)**), tolerance
   and maximum iterations on the right and press **Run** (F5). If Fast Decoupled does not converge, the
   message names the branch with the highest R/X ratio and the tool offers to solve with Newton-Raphson.
   Tick **Enforce generator Q limits** to switch PV buses whose generators exceed `min/max_q_mvar`
   to PQ (Q fixed at the limit; off by default because the reference results do not apply limits).
   A bus held at Q_max whose voltage later rises above its set point (or at Q_min, below it) returns to PV.
   **Compare methods** solves with all three methods and plots the convergence curves on one chart.
4. Results: bus voltages (pu, degrees) as a table and as a **voltage profile** chart (|V| per bus with
   the allowed min/max_vm_pu band, buses outside it in red, angles beside it; hover a dot for the bus
   name and values), line and transformer flows/losses/loadings, generator and
   slack powers, loads/shunts, convergence plot and limit violations (red rows).
   The **Network diagram** tab draws the system as an angular single-line diagram, computed from the
   topology alone (rows by distance from the slack, right-angle wiring): bus bars with |V|, generators,
   the external grid, loads, shunts, lines and transformers. After a run, bars outside their limits
   turn red, lines get wider with loading and red above 100 %, outages are dashed, and an arrow on
   every branch shows the direction of its active power (tick **P values (MW)** to write the MW sent
   next to it); hover for values.
   Drag a bus to move it: it snaps to the grid (whole rows, half-slot steps), slides aside if another
   bar is in the way, and the wires are re-routed while you drag. The positions are saved next to the
   case as `<case>.layout.json` (examples opened from the .exe: in `~/.ee471_loadflow/layouts`) and
   come back the next time the case is opened; **Auto layout** returns to the automatic drawing.
   The **Reference check** tab compares the result with the Result_* tables stored in the case file:
   a verdict, the largest difference of each of 34 quantities (losses, bus voltages and powers, branch
   flows, currents and loadings, source, load and shunt powers) with where it occurs, and every element
   side by side (ours, reference, difference; red rows differ). It is skipped once the case is edited,
   and warns that differences are expected when generator Q limits are enforced.
   The summary shows the **total active (MW) and reactive (MVAR) losses**.
5. **File → Save case as…** writes the modified system; **Export results to Excel** writes all results;
   **Save report (PDF)** (Ctrl+R) writes a one-click report: settings, result, losses and power balance,
   voltage profile, limit violations, most loaded branches, Q-limit notes, the network diagram with the
   flow arrows (your bus positions; turned on its page when that makes it bigger), and every bus in an appendix.

The Windows executable is larger than GitHub's 100 MB file limit, so it is not in the repository:
download it from the repository's **Releases** page, or build it with `build_exe.bat`.

## Structure

```
loadflow/                 calculation code (no user interface code, fully tested)
  schema.py               table and column definitions of the case format
  network.py              network model: tables, editing, bus types, validation
  case_io.py              read / write JSON case files
  ybus.py                 per-unit element models, Ybus, islands, specified injections
  newton.py               Newton–Raphson solver (sparse Jacobian + textbook version for checking)
  fdlf.py                 Fast Decoupled solver, XB and BX versions (B' and B'' factorized once)
  results.py              flows, currents, loadings, losses, limit checks
  solver.py               run_load_flow(): method selection, generator Q limits (PV↔PQ loop)
  compare.py              comparison with the reference results stored in the case file
gui/                      PySide6 user interface
  main_window.py          window, menus, solver panel, result tabs, convergence chart
  charts.py               voltage profile charts (|V| with limit band, angles)
  diagram_layout.py       single-line diagram layout (rows, ordering, right-angle routing, moved buses)
  diagram.py              Network diagram tab (Qt drawing, results, flow arrows, dragging, image for the report)
  report.py               one-click PDF report (QTextDocument + QPdfWriter, no extra packages)
  table_models.py         editable table model for input tables, read-only model for results
  dialogs.py              "Add element" form generated from the schema
main.py                   program start
benchmark.py              NR vs Fast Decoupled (XB, BX) comparison table
tests/                    pytest: case I/O, Ybus, NR, Fast Decoupled, Q limits, all Result_* tables,
                          edge cases (no reactance, high R/X, limits given the wrong way round)
cases/json/               IEEE 14/30/57/118/300 (course repository)
```

## Verification

For all five cases the tool reproduces every reference table in the case files:
bus voltages within 1e-6 pu and 1e-5°, all powers and losses within 1e-4 MW/MVAR, currents within 1e-6 kA.
All methods reach this accuracy from a flat start:

| Case | NR iterations | NR time (ms) | FDLF XB iterations | FDLF XB time (ms) | FDLF BX iterations | FDLF BX time (ms) |
|---|---:|---:|---:|---:|---:|---:|
| IEEE 14 | 4 | 4.5 | 8 | 0.6 | 10 | 0.7 |
| IEEE 30 | 4 | 4.8 | 8 | 0.7 | 9 | 0.7 |
| IEEE 57 | 5 | 6.8 | 13 | 1.0 | 16 | 1.1 |
| IEEE 118 | 4 | 6.0 | 11 | 1.1 | 9 | 1.0 |
| IEEE 300 | 5 | 10.6 | 15 | 2.2 | 15 | 2.2 |

(Solver time only, median of 25 runs; `python benchmark.py` reproduces it on your computer.)

With generator Q limits enforced, IEEE 30 and 118 switch 5 and 6 buses to PQ and converge. IEEE 300
has no solution with all limits enforced (23 PV buses exceed their limits; moving them towards the
limits together collapses the voltages), and the tool reports this instead of diverged numbers.

## Progress

- [x] Case reading/writing, network model, editing, validation
- [x] Ybus (lines, transformers with off-nominal taps, shunts), verified with reference voltages
- [x] Newton–Raphson, verified on all cases
- [x] Flows, losses, loadings, limit checks
- [x] User interface
- [x] Fast Decoupled load flow (XB), method comparison
- [x] BX scheme for high R/X branches; branches without reactance; inverted limits detected
- [x] Generator Q limits (PV→PQ switching, and back to PV when the voltage allows)
- [ ] First review
- [ ] Final .exe tested on a clean Windows 11 machine
