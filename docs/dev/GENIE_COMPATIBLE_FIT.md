# GENIE-compatible KNO domain and fresh descent

The fit now treats numerical compatibility with the unmodified GENIE KNO
implementation as a **hard feasibility constraint**, separate from priors.
The [earlier moving-cut endpoint](MOVING_WCUT_FIT.md) remains a recorded failed
native comparison; it is not used to initialize this experiment. GENIE and the
scanner are unchanged.

## Additional native-cap restriction from the longer fit

The [long Gauss-Newton audit](LONG_GAUSS_NEWTON.md) found another limitation in
the locked `AGKYLowW2019`: `fForceNeuGenLimit` is read at line 410 but is not
initialized by either constructor or configuration loading. Identical native
inputs produced both the 10-particle and 18-particle multiplicity prescriptions.
The discrepant result matches the cap-10 calculation within 6.7e-16; replaying
the same inputs matches cap 18. A finite result from one process is insufficient
to establish compatibility in that region.

The default guard therefore also requires
`Wcut <= M_neutron + 10*M_charged_pion - 1e-8 GeV`, or **2.335267203 GeV**
for the locked constants. Multiplicity first exceeds ten at 2.335267213 GeV.
Below this threshold both cap choices use the same bins. Above Wcut the native
histogram is normalized without suppression, so its integrated factor is one
for either cap. The existing arithmetic checks still cover the full native W
range. Wcut remains fitted within the admitted domain; no GENIE implementation,
XML parameter, interpolation, or standalone prediction kernel is changed.

This excludes the observed ambiguity rather than repairing GENIE or validating
all its behavior. The historical extended-Wcut diagnostic below is no longer
an admissible fit domain. The eleven-control endpoint reported here has
Wcut=1.6979255437 GeV and remains below the added limit.

## Constraint and scope

`inference.native_kno.NativeKNOConstraints` keeps alpha, beta, Levy c and Wcut
variable. It constrains their combinations using

```
mean(W) = 1.5 * (alpha + 2*beta*log(W))
x(n,W) = 1 + c*n/mean(W)
```

The default conservative policy requires x <= 160. At fixed W the equivalent
inequality `mean(W) >= c*n/159` is linear in alpha, beta and c. The implementation
splits at each native multiplicity threshold, uses both interval endpoints
(also handling negative beta), and includes every allowed multiplicity up to
the native cap of 18. Since mean is monotone within an interval, these endpoint
constraints bound x continuously, not just at quadrature samples.

The checked W range extends from the onset of three-hadron multiplicities to
`max(KNO2PYTHIA-Wmax, Wcut+0.1)`. The resolved G21 transition upper limit is
3.0 GeV; it is an explicit policy input for other configurations. Below the
three-hadron threshold GENIE fixes multiplicity to two. Checking above Wcut is
essential: GENIE still calculates/normalizes multiplicities there while
building its joining cache, before deciding whether to apply low-multiplicity
weights. Both electron proton/neutron coefficient sets are checked.

Independent conservative interval bounds also check the actual intermediate
`exp`, `pow`, numerator product, Gamma, divisions and normalized histogram
sum. They keep a margin of 32 natural-log units from the normal double range.
This rejects overflow, subnormal/zero probability normalization and extreme
weights even when the mean is positive. The stable log-normalized prediction
kernel is retained; it cannot authorize an incompatible accepted step.

The default x cap is a conservative arithmetic policy, not the exact machine
failure boundary or a fitted physics prior. For this fit's fixed neutron alpha
and Levy c it implies beta >= 0.6715736665. That number is **derived**, not a
hard-coded beta bound: changing either coefficient changes the coupled domain.
The lower bound is not claimed to be the largest domain GENIE can evaluate.

Box/half-space projection moves available KNO coefficients jointly. Remaining
arithmetic failures trigger backtracking; every accepted checkpoint stores the
guard result and its limiting margin. Invalid warm starts are refused rather
than silently altered. The guard costs about 0.064 ms in a 100-call local
measurement. This implementation covers the named G21 electron branch, not
every possible failure in GENIE or every other tune/process configuration.

## Native qualification

The development adapter `reference/kno_domain.cxx` calls the installed private
`AGKYLowW2019::MultiplicityProb` through test-only C++ member access. No GENIE
header, source, object or library is changed. The same locked GENIE/ROOT runtime
as the scanner comparisons is verified before the checks.

Seven admitted cases cover nominal settings, proton/neutron constraint
boundaries, a changed Levy coefficient, negative beta, an extended Wcut and
the current fit's beta-only boundary. Dense W grids, the 300 cache knots, and
both sides of multiplicity thresholds are checked for both species. All are
finite and agree with the standalone suppression calculation within 2.4e-15
absolute. The eighth case is the previous broken endpoint: the new guard
rejects it and the native calculation reproduces its nonfinite result.

Native checks at fresh-fit steps 0, 101, 259 and the final resumed checkpoint
also pass. Step 101 has the tightest recorded compatibility margin. Across
these checks the largest absolute suppression-factor difference is 2.61e-15.
The independent scanner fold at step 101 and the endpoint is finite; for the
three retained comparison points the final component errors are at most
0.00586% RES and 0.00307% DIS. These are component spot checks, not a blanket
validation of arbitrary kinematics or all event-generation behavior.

## Fresh fit on the same four spectra

The eleven-control fit starts at nominal G21 and uses the same 250 point-data
values, diagonal random errors, no priors and no normalization nuisances.
All 500 accepted steps pass the compatibility guard. The fit touches the
conservative KNO boundary during descent and ends inside it, with
KNO-Beta-vn=0.6817841175 and Wcut=1.6979255437 GeV.

The first 259 steps reach a MEC interpolation kink at a C12 removal energy
of 0.0035 GeV. A central finite difference fails there and is preserved as a
failure. The same checkpoint is resumed with explicit smooth regions for
`q0 + 2*Eb` relative to the native tensor knots, inward differences and
neighboring-region checks. The native interpolation remains unchanged. The
subsequent 241 steps finish with passing refinement and one-sided derivatives.
The labelled dotted line at step 259 records this numerical repair.

| Quantity | Result |
| --- | --- |
| Initial / final chi2/N | 10.912564 / 2.747917 |
| Final chi2 | 686.979199 |
| Conditional effective dof / chi2 per dof | 242 / 2.838757 |
| Final worst value / scaled-gradient refinement error | 6.22e-5 / 5.99e-5 random-error units |
| Final whole-loss finite-difference discrepancy | 4.54e-10 absolute |
| Median loss and all eleven gradients | 30.91 ms |
| Recorded work inside 500 accepted steps | 119.82 s |
| Successful 241-step continuation, including periodic refinement | 93.58 s |
| Plan loading/assembly / JIT for that continuation | 0.94 s / 5.19 s |
| Focused tests | 34 passed, 59.56 s |

Preparation is reused only after source, asset and per-point hash verification;
its separate cost is in the earlier moving-cut report. The combined accepted-
step timing excludes setup, periodic checks and external native checks. A
single uninterrupted wall time is intentionally not invented across the failed
and resumed stages. CPU/x64 measurements use the Apple M5 Pro and JAX 0.12.0.1.

The final projected gradient norm is 3.46e-5 and the run stops at its step
budget. No global or statistical convergence is claimed. Wcut and removal
energy lie at edges of smooth numerical regions; the displayed local-linear
dof are conditional on those active regions. DIS/NRB are still degenerate at
this cut. Parameter values are a numerical diagnostic, not precision physical
estimates; the fit is not a reproduction of the student's full objective.

## Reproduce and inspect

```bash
# Fresh nominal-G21 start; omit --start-from.
.venv/bin/python -u scripts/run_cut_fit.py \
  --preparation out/moving-cut-2026-10-30/preparation-v2 \
  --spec config/xml-fit-moving-cut.json --steps 500 --out out/compatible-new

# A selected checkpoint is compared without repeating its descent.
source /Users/pbarham/opt/genie-dev/setup_m5.sh >/dev/null
unset GXMLPATH GENIE_REWEIGHT GENIE_PDG_TABLE
.venv/bin/python scripts/build_kno_reference.py
.venv/bin/python -u scripts/validate_native_kno.py --out out/kno-domain-new
.venv/bin/python -u scripts/validate_native_kno.py \
  --fit out/compatible-new --out out/kno-endpoint-new
.venv/bin/python -u scripts/check_cut_endpoint.py \
  --fit out/compatible-new --step 100 --out out/scanner-checkpoint-new
.venv/bin/python -u scripts/check_cut_endpoint.py \
  --fit out/compatible-new --out out/scanner-endpoint-new
```

The current driver handles MEC regions from the start, so its trajectory can
differ from the archived two-stage experiment. Every fit emits progress and
saves each accepted step. Identical-input runs resume their own history;
`--start-from` permits a new, validated continuation with its own identity.

- [Evidence and historical failure](../../audit/native-compatible-2026-10-30/README.md)
- [Four spectra with per-panel chi2/dof](../../output/pdf/native-compatible-2026-10-30/four-spectra.pdf)
- [Descent history](../../output/pdf/native-compatible-2026-10-30/chi2-history.pdf)
- [Parameter history](../../output/pdf/native-compatible-2026-10-30/parameter-history.pdf)
