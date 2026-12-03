# Original Rein–Sehgal coherent pion profile

This new profile implements `genie::ReinSehgalCOHPiPXSec/Default` with its
`COHXSec` xy measure. The bounded direct-model qualification below passes;
this does not qualify a complete family or named tune. Berger–Sehgal, finite-mass
Berger–Sehgal and Alvarez-Ruso are separate models and remain separate work.
Rein diffraction is distinct and is being developed under an explicit
current-state contract; its native history defect is recorded separately in
[DIFFRACTIVE_NATIVE_STATE.md](DIFFRACTIVE_NATIVE_STATE.md).

The qualification uses JAX x64 on CPU. Callers must enable x64.

The pure entry points in `models/coherent_rs.py` are `density` (d²σ/dxdy),
`integral` and `nodes`. Both density and total use GeV⁻² per nucleus. Beam energy
is in the laboratory/nuclear rest frame. The caller supplies integer A>1,
nuclear mass, final-lepton mass, weak current and discrete modified-PCAC choice.
The checked native profile constructs stationary nuclei and all six ν/anti-ν
flavors; the original equations have no separate neutrino-sign factor.

All three continuous active model XML controls remain live: `COH-Ma`, `COH-Ro`
and `COH-ReImAmpl`. `COH-UseModifiedPCAC` is discrete. The latter affects CC
only, multiplying by twice the source PCAC correction. Without the correction,
CC is twice NC for otherwise identical supported states. No fitted coefficient
or event-sampling weight enters this implementation.

`COHXSec` also reads `COH-Q2-min`, `COH-Q2-max` and `COH-t-max`; those controls
are inactive in its original RS branch, which integrates x and y. Its numerical
algorithm/tolerance/evaluation limits describe native numerical execution, not
continuous physics coordinates. The default XML selects Vegas. A separately
identified deterministic adaptive override is useful evidence for the measure;
it does not qualify the stochastic default or change native physics. The
actual scalar adaptive `COHXSec` calls at relative tolerances 1e-4 and 1e-6
returned identical values, with deviations up to 2.0862e-4 from the converged
xy integral. Their hard-coded scaled absolute tolerance is 1. These failed
accuracy diagnostics are retained; lowering a relative tolerance alone did
not establish convergence. A separate native-XSec adaptive integral uses
explicit pion-table/PCAC panels, scaled absolute tolerance 1e-14, two relative
tolerances, and per-panel status/evaluation-cap checks.

The exact native support is x ∈ [ε,1−ε] and y ∈ [mπ/E+ε,1−mℓ/E−ε], together
with the native threshold. The threshold uses neutral pion mass for NC; the
RS density and both currents' y lower bound use charged pion mass. The
point-level native guard does not impose an additional lepton-angle domain.
Modified-PCAC CC introduces its own live support x>mℓ²/[2 M E(1−y)]. The
native equality value is zero and the right limit can be nonzero; derivative
status at that point is undefined. The analytic t integral uses the source
coefficient 0.33333 exactly.

The two pion-nucleon tables and their construction constants are explicit
`PionTable` inputs. The adapter exports the pinned native header's 60 total and
60 inelastic entries. They remain differentiable numerical inputs, not native
runtime callbacks or hidden production file reads. GENIE's header attributes
the inelastic data to CERN-HERA 79-01 (1979), via Hugh Gallagher's NeuGEN
functions; the total table is likewise attributed to NeuGEN. Evidence retains
that provenance and source hashes. The [GENIE copyright notice](https://genie-mc.github.io/copyright.html) was checked for these local academic fixtures; a broader distribution license is not established by this validation. Low momentum uses P/0.1059; the first-knot
jump and the native high-end selection of entry 59 are preserved. Native
internal/table-construction physics is phase-two scope, separate from the
three XML-control qualification.

The deterministic rule integrates in log pion momentum and log x. Every native
pion-table breakpoint is explicit, as are the live modified-PCAC boundary and
its crossing with the lower x limit. All bounds and transformations are inside
autodiff. Exact duplicate numerical cuts share one tangent so discarded
zero-width panels do not lose boundary cancellation; nearby cuts are not
merged. This is a numerical rule for the native xy integral, not a new physical
normalization.

A `Result` has scalar or point-shaped `value`, `value_status`,
`gradient_status`, and `numerical_error`; it is deliberately not the shared
component-axis `Prediction`. Raw fixed-rule error is NaN. Status reports input,
support and finite-value checks; it does not certify quadrature convergence.
Missing table input has `MISSING_ASSET`; malformed active inputs have
`INVALID_INPUT` even below threshold. Unsupported currents/targets/discrete
selectors raise explicitly. Pion interpolation knots and physical point
boundaries do not receive an accepted derivative status. The total additionally
flags exact/roundoff-near table-jump endpoint coincidences and the NC rectangle
opening. NC's neutral-pion threshold and charged-pion rectangular opening are
distinct native surfaces. Status-only bridges prove all accepted values and
XML gradients unchanged after these guards.

Current evidence lives under
`audit/full-port-execution-2026-10-31/coherent-rs/`. The direct oracle selects
this concrete algorithm under normal G21 XML lookup; this is **not** a claim
that G21's selected coherent component is the original RS model. Full P16 and
full named-tune closure remain open.

The accepted CPU x64 evidence is:

- [192 native points](../../audit/full-port-execution-2026-10-31/coherent-rs/pilot-v3/summary.json): C12/Ar40, all six neutrino/antineutrino flavors, CC/NC and both modified-PCAC selectors; maximum scaled difference 1.20e-15. All 192 native support metadata rows also agree.
- Three full xy totals: C12 νμ CC at 1 GeV, Ar40 anti-νμ NC at 5 GeV, C12 ντ CC at 5 GeV. Orders 8/12/20 refine the live measure; the finest separate native adaptive totals agree within 3.39e-10 relative, with every panel status zero and below its evaluation cap. Native values sampled at all finest-rule nodes independently verify the measure.
- [All three XML coordinates](../../audit/full-port-execution-2026-10-31/coherent-rs/xml-v2/summary.json), each at two fresh-process finite-difference steps across three points and three totals: maximum accepted scaled error 2.28e-7, gate 2e-6. The original Ro coarse stencil failed at 3.65e-6. Two factor-four step reductions improve that error by factors 16.0006 and 16.0966, reaching 1.42e-8; no model or gate changed. The original failed stencil and its native receipts remain available.
- [Three interior beam-energy derivatives](../../audit/full-port-execution-2026-10-31/coherent-rs/energy-v1/summary.json), two steps each, using freshly remapped native nodes and weights: maximum scaled error 4.50e-9. This does not certify arbitrary geometry or table-construction derivatives.
- [Fourteen focused tests and the final status bridge](../../audit/full-port-execution-2026-10-31/coherent-rs/status-bridge-v2/result.json), including invalid/missing inputs, physical-zero gradients, table conventions, live-support analytic measures and the two geometry-status findings.
- [Isolated standalone values/JVP/VJP](../../audit/full-port-execution-2026-10-31/coherent-rs/standalone-v1/result.json), using the explicit portable table fixture, no native environment, native imports, native library images or native-file access. The [seal](../../audit/full-port-execution-2026-10-31/coherent-rs/seal.json) verifies source, runtime/configuration, receipts and lossless raw archives.

These are bounded direct-algorithm claims. Unchecked energies, target/mass
geometry, arbitrary supplied table deformations, the default Vegas procedure,
other coherent algorithms and full named-tune component closure remain outside
this qualification. Raw-rule status does not turn any such case into a
convergence certificate.
