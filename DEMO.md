# Review demo (about 7 minutes)

All numbers below were produced by the tool itself (flat start, tolerance 1e-8 pu).

## 1. Correctness — IEEE 14 against the reference (1.5 min)

1. **File → Open example → IEEE14**, press **Run** (F5), Newton-Raphson.
2. Summary: converged in **4 iterations**; total losses **13.393 MW** and **30.122 MVAR**.
3. **Reference check** tab: the green line says *all 34 quantities match* the reference solution in the
   case file (largest differences ~6e-12 pu and ~4e-10°). The table lists each quantity with its largest
   difference and where it occurs; the tabs below show every bus, line and transformer side by side.
4. **Bus voltages** tab: Bus 6, 7 and 8 are red — they are above their 1.06 pu limit
   *in the given case itself*, not because of the tool. The **Voltage profile** tab shows the same at a
   glance: three red dots above the green band (hover a dot for its name and values).
   The **Network diagram** tab shows the same three buses as red bars in the single-line diagram;
   hover a bar, a line or a generator for its values.

Say: "Every Result_* table in all five case files is reproduced: voltages within 1e-6 pu, powers and
losses within 1e-4 MW. 156 automatic tests check this on every change."

## 2. Two methods — Compare methods (1.5 min)

1. Press **Compare methods (NR, FDLF XB, FDLF BX)** → Convergence tab.
2. NR: 4 iterations, the curve bends down ever more steeply (quadratic convergence).
   Fast Decoupled XB: 8 iterations, a straight line on the log axis (linear convergence).
   BX: 10 iterations here; it differs from XB only in where the resistance r is dropped.
3. Messages tab: the comparison table (iterations, time, losses — identical losses).

Say: "FDLF needs more iterations, but each one is about 15 times cheaper, because B' and B'' are
constant and factorized only once. Overall it is 5–7 times faster on these cases."

## 3. Editing and a contingency (2 min)

1. **Line** tab: untick `in_service` of line 0 (Bus 1 – Bus 2).
2. **Tools → Scale all loads… → 1.1**. The window title shows *[modified]*; the reference check is disabled.
3. **Run**: NR converges in **5 iterations**. Losses jump to **57.38 MW / 218.25 MVAR**:
   all slack power now flows through line Bus 1 – Bus 5. Lowest voltage 0.979 pu at Bus 5.
4. Select **Fast Decoupled (XB)** and Run: **24 iterations** — under stress, the FDLF assumptions
   (small angles, |V| ≈ 1) hold less well, so it slows down; NR barely notices.

## 4. Generator Q limits (1 min)

1. Tick **Enforce generator Q limits** and Run.
2. Result: *No solution* — Buses 2, 3, 6 and 8 all exceed Q_max (Bus 2 needs 102.6 MVAR, limit 50).
   With all four held at their limits the voltages collapse. The tool shows the last converged round
   and explains why, instead of diverged numbers.

Say: "The same happens in the unmodified IEEE 300 case: 23 generators exceed their limits and no
solution exists with all limits enforced. I checked this is not a solver problem by moving the
reactive outputs towards the limits in small steps: the voltages collapse at about 60 % of the way."

## Extra if there is time: where FDLF breaks (1 min)

1. Reopen IEEE14. **Line** tab, line 5 (Bus 3 – Bus 4): change `r_ohm_per_km` from 12.21 to **122.1**
   (R/X ≈ 3.9, like a distribution line).
2. **Fast Decoupled (XB)**, Run: not converged in 30 iterations. The message names line 5 and its R/X,
   and the tool offers Newton-Raphson (4 iterations).
3. **Fast Decoupled (BX)**, Run: converges in **11 iterations** to the same answer.

Say: "FDLF assumes r << x. XB keeps r only in B'', BX keeps it only in B'; with high R/X, BX copes
better. The answer is the same whenever it converges, because the mismatch is always computed exactly."

## 5. Output (0.5 min)

**File → Save report (PDF)** (Ctrl+R): one click gives a report with the settings, losses, voltage
profile, violations and most loaded branches on the first page and every bus in an appendix — this is
what I would hand in for the random case at the final.

**File → Export results to Excel** (all tables, method, settings, Q-limit notes) and
**File → Save case as…** (the modified system as a JSON case file).

---

# Likely questions

**Why is Ybus tested on its own?**
If NR does not converge you cannot tell whether the model or the solver is wrong. Putting the
reference voltages into our Ybus and comparing S = V·conj(Ybus·V) with the reference bus powers
checks the element models alone.

**How is the transformer modelled?**
Ideal t:1 transformer on the HV side, then the T-circuit z_k/2 – Y_m – z_k/2 referred to the LV side,
converted to a π-circuit. t combines tap position, rated-voltage/base mismatch and phase shift.
Both π shunts are behind the ideal transformer, so the HV-side terms are divided by |t|².

**Why is the bus type not read from the file?**
It is derived from what is connected (external grid → slack, generator → PV, else PQ), so adding
or removing a generator in the editor changes the bus type correctly.

**Why does a PV bus have no Q equation?**
Its |V| is fixed by the generator and its Q is whatever is needed to hold it — Q is an output, not
a specified value.

**Why are the reactive losses of IEEE 118 negative (−228 MVAR)?**
Line charging (shunt capacitance) of the long high-voltage lines produces more reactive power than
the series reactances absorb.

**What happens if a line outage splits the network?**
Buses no longer connected to the slack are found with a graph search, left de-energized and reported;
the rest is solved.

**Can a bus switched to PQ by a Q limit become PV again?**
Yes. A bus held at Q_max should end with its voltage below the set point (the generator could not
hold it). If other switches lift its voltage above the set point instead, the generator no longer
needs Q_max, so the bus returns to PV. Example: IEEE 14 with Bus 2 limited to 36 MVAR and Bus 3 forced
to give at least 44 MVAR — Bus 2 returns to PV and settles at 29.2 MVAR. A bus that returns and hits
its limit again stays PQ, so the loop cannot go back and forth forever.

**Why is the Jacobian implemented twice?**
`jacobian_explicit` is the textbook element-by-element formula (for understanding and testing);
`jacobian` builds the same matrix from complex derivatives as a sparse matrix, which is what makes
IEEE 300 solve in about 10 ms. A test checks the two are identical.
