# Checked current-state Rein diffraction

`compile_model` now exposes `genie::ReinDFRPXSec/Default` for an actual stationary
free proton and weak CC/NC interactions. Set process `DFR`, hit PDG 2212, and a
nucleon target with PDG 2212. The current-state convention uses the requested
kinematics directly; it does not reproduce the native history-dependent
`DFRXSec::Integral`. See the [native state diagnosis](DIFFRACTIVE_NATIVE_STATE.md).

| Observable | Input columns | Measure per proton |
| --- | --- | --- |
| `d3Sigma_dxdy_dt` | energy_GeV, x, y, abs_t_GeV2 | GeV⁻⁴ per x per y per GeV² of absolute t |
| `current_state_total` | energy_GeV | GeV⁻² |

The [shared-cap manifest](../../config/diffractive-rein-shared.json) exposes
`DFR-Ma`, `DFR-Beta`, and `phase::DFR-t-max`. For totals its last coordinate
explicitly controls both phase-service and integrator consumers. The
[independent-cap manifest](../../config/diffractive-rein-independent.json) adds
`integrator::DFR-t-max`; both consumers remain live even though only the smaller
one governs a particular regular profile. Exact equal independent caps retain
undefined partial derivatives. The integrator's separate beta parameter belongs
to its importance-sampling procedure, not this deterministic density integral.
The point manifest has only its own phase cut.

The portable pion table, construction inputs, phase constants, couplings and
masses are explicit, pinned inputs. Asset loading verifies both the declared and
accepted digest. No GENIE/ROOT runtime or implicit native data lookup is needed.
Resolve relative asset paths from the checkout root or provide an absolute path
with the same digest. Table-construction derivatives remain phase-two work.

The raw density retains native support, pion-table branches and status rules,
including its squared-pion-energy convention. Totals retain the separately
qualified positive-pion-energy chart and reject effective caps at or above
`4 M mπ`, rather than discard possible negative-pion-energy reentry. Muon totals
use 64→96 Gaussian orders in t and pion momentum. Tau CC uses the existing
support-crossing and onset-split 48→64 rule. The axial Q² dependence is integrated
analytically with live endpoints. No low-level physics kernel was changed.

`raw_prediction` preserves the raw Result's value/gradient statuses and unknown
error. `evaluate` checks both rules for totals, with value budget
`1e-30 + 2e-6 |F|`. Full/selected Jacobian, JVP and VJP separately check derivative
refinement with the budget `(1e-30 + 2e-5 |F|)/max(|p|, .1)` per Jacobian column;
contractions use absolute-weighted budgets. These are numerical diagnostics,
not rigorous errors or physical uncertainties. `DiffractiveNumerics` permits
explicit alternative rules and gates. Total derivatives require the reviewed
64→96 muon or 48→64 tau rule pair; alternative rules remain value-only until
their node geometry is checked.

Total derivative availability is conservatively confined to the reviewed
energy/cap geometries: νμ CC/NC E=3 GeV with shared cap 0.35 GeV²; ντ CC E=5 GeV
with shared cap 0.35 GeV²; and νμ CC E=3 GeV with independent caps (0.3,0.35) or
(0.35,0.3) GeV². Ma and beta affect only the smooth integrand and may vary subject
to domain/refinement checks. No allowed neighborhood is inferred from native
FD step widths. Other finite, converged total values retain `UNQUALIFIED`
gradients. Proven open empty-support regions retain zero derivatives; malformed
inputs and exact support/cap ties retain their distinct failures. Native
qualification remains limited to the recorded vectors even where numerical
operators are available.

The [tranche evidence](../../audit/continuous-campaign-2026-11-09/integral-adapter-tranche/diffractive/acceptance.json)
reuses the original [point](DIFFRACTIVE_REIN_PORT.md),
[muon-total](DIFFRACTIVE_REIN_INTEGRALS.md), [tau-total](DIFFRACTIVE_REIN_TAU_INTEGRAL.md),
and independently configured cap receipts. The matrix includes 192 native point
rows, 300 point FD comparisons, five totals and 34 total FD comparisons. All
represented coordinates and ordered subsets use the actual public operators.
Requests, native payloads, scalar stencils and unchanged model sources are
verified before reuse. Raw unknown statuses remain visible; checked component
composition preserves the adapter's status and selection contract. The native
history-dependent integral, nuclear folding, wider total geometries, finite bins
and complete tune closure remain open.

## Heading 14 manifests

The `heading14-dfr-v1` manifests accept native H1 with hit proton and the
existing stationary free-proton alias. `physical_d3Sigma_dxdy_dt` restricts
the point to the positive-energy pion sheet. `xyt_bin` takes the incident
energy and lower/upper pairs for x, y and absolute t. The physical
`current_state_total` and `xyt_bin` retain the source support and separate
phase and owner cap inputs without an anchor allowlist. The active t cap
uses its exact Leibniz face for the XML derivative. Independent equal active
caps are undefined for a selected cap direction. Smooth Ma and Beta
selections are separate. The raw native point and stale-W owner observations
remain available under their existing distinct contracts.
[Shared cap](../../config/diffractive-rein-shared-heading14.json) ·
[Independent caps](../../config/diffractive-rein-independent-heading14.json)

The independent manifest also describes point calls. The phase cap alone
acts on the point and the owner cap is listed as inactive there. At a
nonzero point exactly on the phase cap, its XML derivative is undefined.
Fixed-geometry Ma and Beta partials remain ordinary at that point. At the
strict incident-energy threshold the total is zero for every fixed-energy
XML direction.

`full_support_total` and `physical_xyt_bin` integrate the fresh positive-pion
point domain with the phase cap live. The native W and Q² guards and the
kinematic lower t root remain authoritative. These observables have no
independent owner rectangle. `current_state_total` and `xyt_bin` instead
keep the native owning x/y bounds and its positive lower t floor. The
independent owner cap is active only for those two owner-rectangle calls.

The [direct-current manifest](../../config/diffractive-rein-direct-heading14.json)
binds the complete native probe-mass snapshot. In addition to weak CC/NC,
use the exact WeakMix marker `Weak[CC+NC+interference]` on
`Current.MIXED`, `Current.EM` for direct electromagnetic phase space, or
`Current.EXOTIC` with the exact native channel `DarkMatter` or `Dark[NC]`.
An unavailable final-lepton mass fails at compile time. In the pinned
runtime the latter channel lacks the required dark-neutrino PDG entry.
The other literal non-CC amplitudes retain the neutral response.

The direct EM profile exposes `phase::EM-Q2-min`. It is inactive in the
other profiles. Its integral derivative is the negative active Q²-face
measure, with exact point jumps and a positive-measure zero-floor tie
reported for selected derivatives. The default value is the pinned native
fallback of 0.02 GeV². An inactive t-cap tie retains its zero XML partials.
