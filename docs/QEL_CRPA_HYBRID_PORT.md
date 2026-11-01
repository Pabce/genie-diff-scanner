# Developing microscopic and hybrid QE profiles

`qel_crpa_hybrid` is a separate raw pure implementation of the native
`SuSAv2QELPXSec` configurations CRPA, HF, CRPAPW, HFPW, their SuSAv2 hybrids
and SuSAv2Blend (Model-Config 2–10). All nine named point profiles pass
432 values across nominal/optional-shifter configurations. CRPA and HF each pass their nine selected XML coordinates at two native
finite-difference steps. The other seven named profiles remain in derivative qualification. Four explicit
linear-hybrid profiles now have a separate bounded derivative seal. No full model or tune
qualification is claimed.

The unshifted native guard q0 selects Low below .060 GeV, Medium below .150 GeV,
and High above. The table interpolation receives the live removal/Q-value
translation only after that selection. Reference targets are C12 for A<15,
exact Ar40 for A40/Z18, and O16 otherwise. Signed Ar40 blend assets remain
separate. Missing selected tensors are explicit missing inputs.

Microscopic and blend tables are per atom. Dividing by reference active N/Z
precedes target species multiplication and the native proton-kF reference/target
ratio when the reference differs. Target/reference removal energies and selected
optional QvalueShifter are live, including cancellation for an exact target.
Hybrids use either source-order linear q0 mixing or separate sin²/cos² weights
from the unshifted guard q3 logistic angle. Their selected XML start/end or
reference/width controls are explicit. Signed nonzero spans/widths retain the
native branch order; zero spans/widths are outside this regular numerical profile.

The model returns scalar d²σ/dTl/dcos, GeV^-3 per nucleus. Value diagnostics
preserve finite signed densities; gradient status remains `UNQUALIFIED` and
numerical error is NaN. All tensor content and XML-derived quantities stay in
the pure graph. Original assets and strict loaders are used; no native callback,
asset repair or fitted normalization is introduced.

Seven focused tests pass, covering target/species normalization, q0 routing,
missing and invalid inputs, active blend derivatives and signed-width policy.
A failed eager Python-bool status test is retained under the family audit;
conversion to a JAX boolean repairs status composition before any native pilot.
The [CRPA/HF value pilot](../audit/full-port-execution-2026-10-31/qel-crpa-hybrid/point-pilot-v1/summary.json)
contains 96 nominal/optional values across C12/O16/Ar40/Ca40 and both muon signs,
three unshifted q0 selectors, with maximum relative discrepancy 4.55e-15. The [remaining seven named profiles](../audit/full-port-execution-2026-10-31/qel-crpa-hybrid/point-pilot-expanded-v1/summary.json)
add 336 values on the same recorded states, with maximum discrepancy 5.49e-15.

Finite weak guard-bin projections are being qualified separately; their numerical and XML derivative scope is not included in the point seal.

[Nine isolated point executions](../audit/full-port-execution-2026-10-31/qel-crpa-hybrid/standalone-points-v1/summary.json)
pass native-value comparison and JVP/VJP consistency without native libraries or
reference access beyond the explicitly declared original tensor files.

The [bounded point seal](../audit/full-port-execution-2026-10-31/qel-crpa-hybrid/microscopic-point-seal-v1/seal.json)
verifies 92 native vectors with 1,024 rows, 1,383 file identities, the nine
isolated executions and seven tests. Its CRPA/HF derivative proof covers eight
recorded C12/O16/Ar40/Ca40 signed-muon states per model, with nine selected XML
coordinates and 36 two-step checks in total; maximum scaled discrepancy is
3.99e-10. The point-value scope remains the separate 432 recorded points across
all nine named profiles. Later hybrid/PW/blend derivative campaigns are excluded.

The [short-phase continuation](../audit/full-port-execution-2026-10-31/qel-crpa-hybrid/short-phase-resume-v1/stopped.json)
stopped only waiting owned workers after obtaining the shared compute lock and
confirming no native child was active. A separately hashed wrapper then resumed
the unchanged scientific driver and exact processing/request identities. It
batches at most four short phases before releasing the lock; completed native
vectors and pure derivatives were not recalculated.

The [independent saved-result review](../audit/full-port-execution-2026-10-31/review-qel-crpa-hybrid/microscopic-results-v1/result.json)
recomputed all accepted values and finite differences, checked the runtime/XML
and standalone provenance, and found no issue in this bounded scope.

The [linear-hybrid point seal](../audit/full-port-execution-2026-10-31/qel-crpa-hybrid/linear-point-seal-v1/seal.json)
qualifies CRPA, HF, CRPAPW and HFPW SuSAv2 hybrids with explicit Blend-Mode=1
and live q0 blend start/end .02/.12 GeV. Each uses eight recorded E=1 GeV
C12/O16/Ar40/Ca40 signed-muon points and eleven selected XML coordinates,
including the target-specific optional shifts and represented proton-kF entries.
All 44 coordinate occurrences pass two native steps (88 checks), with maximum
scaled discrepancy 4.01e-10. Native value agreement is at most 3.22e-15.
Four additional isolated Ca40 anti-muon-neutrino points lie inside the linear
interval at q0=.0832 GeV; their full eleven-coordinate JIT/JVP/VJP results
match the accepted values and saved gradients with only the declared original
tensor inputs. The seal verifies 180 native vectors/1,440 rows, seven existing
focused tests and these four isolated proofs. This does not qualify arbitrary
blend endpoints, signed-span topology, finite bins, totals or a tune. The
separate exponential/PW/blend continuation remains outside this linear seal.

The [independent linear-profile review](../audit/full-port-execution-2026-10-31/review-qel-crpa-linear-results/result.json)
verifies all 180 native vectors, 88 reconstructed finite differences, preserved
pre-resume records and the four isolated proofs against their exact nominal
rows and eleven-coordinate Jacobians. It introduces no additional domain.
