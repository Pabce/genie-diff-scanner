# Full-support NP and PP single-kaon contributions

This candidate package extends the independently accepted NN contribution
without changing its source or observations. Qualification is bounded to C12,
positive muon neutrino, E=2 GeV and the recorded six owning XML parameters.
No complete inclusive prediction, named tune or native stochastic `Integral`
equivalence is claimed.

The six owning XML controls are CKM-Vus, PionDecayConstant, SU3-D, SU3-F,
AnomMagnMoment-P and AnomMagnMoment-N. They remain explicit inputs, including
the native full proton magnetic moment consumed before subtracting one.

The source inventory in
`audit/full-port-execution-2026-10-31/strange-kaon-reaction-integrals/source-plan.json`
binds the pinned native source and defines three disjoint positive-neutrino
CC SingleKaon channels: PP (p to p K+), NN (n to n K+) and NP (n to p K0).
The interaction-list generator rejects antineutrinos before reaching its dead
else branch. Both C12 species exist; this permits a component-first reaction
sum only after all three required contributions succeed.

`strange_kaon_reaction_integrals.py` preserves the literal event geometry.
NP uses neutron event/matrix/recoil-cosine mass and neutral kaon mass, while
its separate global native threshold uses a proton final recoil and the
incoming neutron hit mass. PP uses proton event mass and charged kaon.
No physically motivated replacement is made. The load-time magnetic
form-factor denominators remain the neutron mass through the accepted density.

For event mass m, kaon mass mk, lepton mass ml, set r=m+mk and s=m²+2mE.
The outer momentum endpoints and full-angle/backward partition follow the
same two-body W² >= r² derivation as NN, with these reaction-specific masses.
Each momentum panel uses a sine-square map. The forward angular cap uses
cos(theta)=cmin+(1-cmin)u². Live Tk endpoints intersect the separate native
energy veto. Three exact periodic azimuth nodes integrate the proven
cosine polynomial. The measure is dTl dTk dcos(theta) dphi; output is
GeV^-2 per nucleus. N or Z is already included by the density, exactly once.

Six focused tests independently verify NP/PP recoil geometry at 0.8, 2 and
4 GeV, the distinct threshold and energy veto, ordinary volume from an
independent energy-coordinate quadratic oracle, all-six polynomial
derivatives with unequal target N and Z, and explicit probe/input/status
bounds. They pass. The oracle uses neither the model's outer support nor
its boosted kaon endpoints.

The initial pure v1 attempt preserves a 180-second NP full-Jacobian timeout.
No scientific discrepancy was observed before that timeout. NP's literal
matrix is substantially larger than NN. The fresh v2 runner keeps the same
16/16/32 to 32/32/64 all-axis pair and unchanged gates, adds atomic
source/input-bound node-value and full-Jacobian stages and a bounded
360-second unit budget. Completed stages are actually loaded and verified.
Every expensive unit takes the shared blocking flock, prints meaningful
20-second health updates and releases the lock for a two-second handoff.
Native vectors follow only after pure refinement passes.

The numerical gates remain relative value/refinement/native <2e-7 and
maximum XML-scale-weighted full six-column Jacobian refinement/two-step
five-point native FD <3e-6. Fixed-rule differences are diagnostics, not
rigorous uncertainty bounds. Mass/kinematic derivatives and generic raw
production gradients remain unqualified.

Both all-axis pure pairs pass. NP's fine value is
`4.11211153515376e-13 GeV^-2/nucleus`, with relative value refinement
`5.46396e-9` and maximum scaled full-Jacobian refinement `1.17504e-8`.
PP's fine value is `6.760700257816598e-13`, with refinements `8.71875e-9`
and `1.87500e-8`. Independent NumPy rules reproduce both complete node
weights and density/Jacobian contractions; maximum scaled coordinate
roundoff is `4.013e-12`, well below the separately recorded arithmetic gate.

The guarded standalone workers pass ordinary direct `model.prediction`
without an outer jit, JIT values, full six-column Jacobians, JVPs and full
six-entry VJPs for both profiles. Each stage runs in a fresh-HOME/cwd
`python -I` process with a minimal environment. Source/input/artifact-bound
stage receipts are actually read; separate resume-only processes perform zero
model/operator evaluations. The largest scaled operator discrepancy is
`4.321e-15`. Every process checks forbidden reads, modules and loaded images;
none are observed. Generic raw gradient statuses remain `UNQUALIFIED`.

`strange_kaon_channel_sum.combine` preserves the original scalar child rows
in fixed NN/NP/PP order, including every value, value status, gradient status
and error. `Prediction.total` alone forms a scalar when all required rows
have succeeded. The helper does not infer a common profile. The saved-data
sum driver separately proves matching target/probe/energy, six XML values,
constants, active runtime/configuration identity and complete disjoint source
channels. It reuses the accepted immutable NN package. Six geometry/measure,
three stage-identity and seven sum-contract tests pass, including a preserved
undefined derivative among unqualified children and unequal child errors.


Both native campaigns complete 49 actual-factory XML vectors, totaling
38,535,168 new ordinary-density observations. Every vector retains the exact
request SHA, consumer registry readbacks, runtime/XML/loaded-image identities
and a single compressed density archive. Temporary successful raw streams
are removed only after verified archival. Native nominal values equal the
pure fine-rule scalars at float64 precision. The maximum pointwise native
relative discrepancy is `1.57401e-12`; all 24 new two-step five-point XML
checks pass, with maximum scaled discrepancy below `3.46e-11`.
Independent NumPy readbacks regenerate the actual request text/SHA, rule,
scalar, six-column Jacobian and every FD stencil from observations.

The source-complete NN+NP+PP ordinary-density reaction sum is
`1.209859172262931e-12 GeV^-2/nucleus`. Its relative all-axis value refinement
is `8.63484e-9`, scaled six-column Jacobian refinement is `1.85695e-8`, and
maximum scaled native two-step FD discrepancy is `3.45712e-11`. It reuses the
unchanged accepted NN observations; no new native configurations are used
for the sum.

The separate saved-operator additive proof requires exactly the same shared
six-XML vector, JVP direction and VJP cotangent in all three component
artifacts. It reconstructs summed direct/JIT values, full Jacobian, JVP and
full VJP from existing component arrays. The largest scaled discrepancy is
`2.102e-15`, and the conditioned adjoint identity error is `1.134e-15`.
This numerical family evidence is distinct from the seven helper unit tests.
The public helper is also exercised on the actual saved direct component
rows, retaining their `[OK,OK,OK]` value statuses, `[UNQUALIFIED,...]`
gradient statuses and unknown errors.

The bound `GEVGDriver::XSecSum` source clamps each child spline/owning
`Integral` result at zero before adding it. All 147 retained ordinary-density
child integrals (49 per reaction, including all stencils) are explicitly
positive; the saved minima are `1.22052e-13` NN, `4.09448e-13` NP and
`6.73172e-13` PP. Thus that clamp is inactive on these retained contractions.
The owning stochastic `Integral`, spline execution and `GEVGDriver::XSecSum`
execution remain unqualified; the positivity test does not establish their
numerical equivalence.

The review candidate and selected exact-path/hash/byte manifest are
`audit/full-port-execution-2026-10-31/strange-kaon-reaction-integrals/candidate.json`
and `integration-manifest.json` in the same directory. Independent root
review remains the acceptance step. Reproducible drivers are
`qualify_strange_kaon_reaction_integrals_pure_v2.py`,
`qualify_strange_kaon_reaction_integrals_native.py`,
`qualify_strange_kaon_reaction_integrals_isolated.py`,
`readback_strange_kaon_reaction_integrals.py`,
`readback_strange_kaon_channel_sum.py` and
`seal_strange_kaon_reaction_integrals.py` under `scripts/`.
