# Current-state Rein diffraction integrals

`models.diffractive_rein_integrals` implements an explicit stationary, on-shell
free-H1 current-state total in GeV⁻² per proton. The bounded qualification is
νμ CC and νμ NC at E=3 GeV in the struck-proton rest frame, with Ma=1.1 GeV,
β=7 GeV⁻² and a shared phase/integrator |t| maximum of0.35 GeV². It is separate
from the [native history-dependent DFRXSec contract](DIFFRACTIVE_NATIVE_STATE.md)
and complements the [sealed point profile](DIFFRACTIVE_REIN_PORT.md).

The integral preserves the native x/y integration rectangle, W/Q² limits,
charged-pion y opening, current-specific pion mass and t≥tmin support. The
positive-pion-energy chart requires the effective t cap below4 M mπ. Outside
that explicit chart it reports unqualified, since the native Eπ² table lookup
can re-enter at negative pion energy. Missing assets, malformed input, physical
zero and unqualified profiles remain distinct. No nuclear folding, event
sampling, historical-state contamination or default native numerical Integral
is represented by this profile. The [bounded evidence seal](../../audit/full-port-execution-2026-10-31/diffractive/integrals-muon-seal-v1/seal.json) verifies20 native vectors,374 runtime/configuration files,12 focused tests and two isolated total/JVP/VJP cases.

All three selected continuous XML coordinates are live: model `DFR-Ma`, model
`DFR-Beta`, and common `phase::DFR-t-max`. `shared_tmax=True` explicitly binds
the latter to the independently consumed integrator t cap. Both native
consumers are overridden and read back in each finite-difference configuration.
`shared_tmax=False` requires a fourth `integrator::DFR-t-max` coordinate; exact
equal independent caps have undefined partials, and that independent-binding
profile is not included in this qualification. The native GSL/Vegas numerical
controls and integrator beta importance-sampling parameter do not become physics
coordinates of this deterministic current-state operator.

The t/Pπ chart uses the Jacobian Pπ/(2 M E ν Eπ), native pion-table panels and
a correctly endpoint-gated inverse of tmin. At fixed t and Pπ the sole Q²
response factor is [Ma²/(Ma²+Q²)]². Its exact live-bound integral is
Ma⁴(qhi−qlo)/[(Ma²+qlo)(Ma²+qhi)]. This contraction agrees with the previous
32-point Q² rule in three total/gradient bridge cases to2.25e-15 on the recorded
scale, while preserving every boundary's parameter dependence. Independent
source reviews verify the contraction, measure and t inversion.

The accepted muon rules are64×64 and96×96 in t/Pπ. Maximum value and scaled
XML-gradient changes are2.24e-7 and4.49e-7, against unchanged2e-6 and2e-5 gates.
A separate C++ adapter recomputes native phase boundaries and evaluates native
`XSec` at the Q² midpoint, contracting only its known axial factor analytically.
All nine pilot Gaussian totals (including the unpromoted tau case) agree with
the pure implementation to1.01e-15 relative. Fresh native two-step variations
of all three selected XML coordinates pass for both accepted currents:12 checks,
maximum scaled discrepancy4.17e-8 against2e-5.

An independently adaptive two-dimensional native calculation passes both1e-5
and1e-7 requested tolerances with per-panel status, actual evaluation counts and
caps recorded. Fine comparisons to the pure96-point totals are9.36e-8(CC) and
9.08e-9(NC). These checks preserve the first failed three-dimensional adaptive
attempt, whose tighter rule exhausted its evaluation budget. Neither the
requested tolerance nor a successful raw status alone is treated as convergence.
Raw fixed-rule numerical errors remain NaN. Raw general gradient status is
unqualified; the selected XML acceptance lives in the explicit evidence, not a
global geometry/energy/table derivative certificate. A status-only source bridge
preserves all three pilot values and XML partials bit-for-bit.

The numerical records are [the reduced pilot](../../audit/full-port-execution-2026-10-31/diffractive/reduced-pilot-v2/summary.json),
[muon XML qualification](../../audit/full-port-execution-2026-10-31/diffractive/integrals-muon-xml-v1/summary.json),
[status bridge](../../audit/full-port-execution-2026-10-31/diffractive/integral-status-bridge-v1/result.json),
and [isolated execution](../../audit/full-port-execution-2026-10-31/diffractive/standalone-integrals-muon-v1/result.json).
Portable pion tables and construction constants are explicit inputs; production
calls use no native libraries or reference-repository reads.

The ντ CC E=5 total is not promoted: its values refine, but the original
cap-gradient rule fails the declared gate. Preserved follow-ups introduce live
support-crossing polynomial cuts and a two-body onset cut, without adding any
physical veto. That separate developing profile, independent cap bindings,
other energies/flavors/bins, negative-pion-energy charts and the remaining P16
algorithms remain open. No full-family or named-tune closure follows.
