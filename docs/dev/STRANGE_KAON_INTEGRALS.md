# Full-support single-kaon NN integral

This selected NN contribution is independently accepted for the bounded C12,
probe +14, E=2 GeV profile. See the
[independent acceptance receipt](../../audit/continuous-campaign-2026-11-02/kaon-review/acceptance.json).
It does not complete the proton/neutron or NN+NP+PP sum. No complete tune or
native stochastic `Integral` equivalence is claimed. The accepted ordinary
density and outgoing projection remain separate evidence.

`strange_kaon_integrals.py` integrates the full ordinary density over
`dTl dTk dcos(theta_l) dphi_kq`. The result is GeV^-2 per nucleus. The native
NN neutron count is applied once inside the existing density; the integral
does not multiply it again. All six owning XML controls remain explicit:
CKM-Vus, PionDecayConstant, SU3-D, SU3-F, AnomMagnMoment-P/N.

The geometry follows `AlamSimoAtharVacasSKPXSec2014::XSec`, retaining the
global threshold and `Tk <= E-mk-ml-Tl` veto. Set `m=mn`, `R=mn+mk`,
`s=m²+2mE`, `El=Tl+ml` and `p=sqrt(El²-ml²)`. Then

```
W² = m²+ml²+2mE-2(E+m)El+2Ep cos(theta_l)
cmin = [R²-m²-ml²-2mE+2(E+m)El]/(2Ep)
L = sqrt([s-(R+ml)²][s-(R-ml)²])
a = E(s+ml²-R²)
b = (E+m)L
p_lower = max(0,(a-b)/(2s))
p_backward = max(0,(b-a)/(2s))
p_upper = (a+b)/(2s)
```

The first partition, `[p_lower,p_backward]`, has full `[-1,1]` angular
support. The second, `[max(p_lower,p_backward),p_upper]`, has angular
support `[cmin,1]`. Empty partitions carry zero measure and safe interior
evaluation coordinates. Lepton momentum removes the `Tl -> 0` square root,
with `dTl=p/El dp`. On each momentum interval, the final map is
`p=p_lo+(p_hi-p_lo)sin²(pi*v/2)`, with exact Jacobian
`dp/dv=(p_hi-p_lo)(pi/2)sin(pi*v)`. This resolves both momentum endpoint
powers. In the forward cap, `cos(theta_l)=cmin+(1-cmin)u²`
resolves the recoil threshold with its exact Jacobian. Kaon limits use the
accepted live projection support; the native energy veto stays in that
intersection. Three equally spaced azimuth nodes use the previously proven
degree-at-most-two cosine polynomial exactly.

Four focused tests check the source geometry at 0.8, 2 and 4 GeV, the moving
backward partition and positive lower momentum near threshold, native recoil
cosines, an independent constant-density ordinary-measure integral, all six
polynomial derivatives and a single species count, and distinctions between
threshold zero, invalid, overflow and unsupported channels.

The first pure pilot uses rules `(Np,Ncos,NTk)=(8,8,16),(16,16,32)`. Gates
are fixed before running: relative value/refinement/native error `<2e-7`,
and maximum XML-scale-weighted six-column Jacobian refinement/native
two-step five-point FD error `<3e-6`. The diagnostic runner takes the blocking
`out/full-port-heavy.lock` for each bounded 180-second rule, prints a heartbeat
every 20 seconds, atomically saves compressed points, weights, node values,
node Jacobians and statuses, then releases the lock for a two-second handoff.
Resume verifies source/input/array identities and independently re-forms nodes,
weights and scalar contractions. Pure refinement precedes costly native
vectors. Initial evidence is under
`audit/resume-tranche-2026-11-01/strange-kaon-integrals/pure-pilot-v1`.

The initial linear-momentum map fails simultaneous order doubling: value
change is 8.96e-6 and six-column scaled Jacobian change is 3.69e-5. Independent
axis diagnostics isolate the momentum endpoint error. The failed v1 results,
source snapshots and verified source bridge are preserved; incomparable axis
variants are explicitly marked diagnostic only.

The final exact endpoint map passes the all-axis pair
`(16,16,32) -> (32,32,64)`: relative value change is 1.88094e-8 and maximum
scaled six-column Jacobian change is 4.04503e-8. Four independent geometry and
ordinary-measure tests pass. A second independent NumPy implementation rebuilds
both complete rules and their node-density/Jacobian contractions. Float64
sqrt(lambda) corner arithmetic differs by at most 2.18e-11 GeV between
NumPy and JAX; the maximum weight difference is 4.1e-20 and the scalar
contraction is identical. This coordinate arithmetic diagnostic does not change
the scientific refinement or native/FD gates.

The guarded isolated `python -I` run has a fresh resolved HOME/cwd and minimal
environment. Value, full six-column Jacobian, JVP and full six-entry VJP pass;
the largest operator error is 7.25e-15 on the XML-scaled value normalization.
No forbidden reference reads, native images, modules or child processes occur.

A separate guarded ordinary direct `model.prediction` call at the same accepted
fine rule also passes, with relative value error 2.06e-16. It has no outer
`jax.jit` wrapper; `lax.map` may compile internally. The completed v1 JIT
operators remain immutable. The revised worker imports that canonical artifact
through an exact fixture/core-source bridge and reads source/input-bound stage
receipts before doing work. A separate `--resume-only` process verifies both
the completed operator stage and ordinary-direct stage with zero model/operator
evaluations. Two additional tests reject changed source, changed input, and
changed artifact content. The v1 partial checkpoint was not resumable; the
revised worker's actual stage reads close that execution gap.

The native comparison reuses the accepted actual-factory ordinary-density
observer, with 393216 rows per fine-rule vector. A nominal plus 48 fresh
perturbed XML vectors provide two five-point FD step sizes for every control.
The native scalar is reconstructed from saved three-node azimuth observations
and regenerated ordinary weights. Every vector checks the owning consumer
registry readback, native masses, constants, actual XML resolution and loaded
images; source/library/PDG/XML namespace identities are hash-bound. Successful
observations have one canonical compressed copy; completed vectors resume only
after identity and scalar-reconstruction checks. No owning stochastic
`Integral` is used. The nominal result is
`1.225779929658952e-13 GeV^-2/nucleus`. All 49 fine-rule vectors complete,
with 19267584 native density observations. Independent NumPy readback obtains
zero scalar discrepancy at float64 precision and maximum six-XML scaled
two-step FD discrepancy 3.45417e-11. These refinement comparisons are numerical
diagnostics, not rigorous error bounds or model uncertainties. Independent
review accepts this bounded NN profile, including its saved arithmetic,
ordinary direct value and source-bound resume proof.

After completion, a resume-only guard repair adds comparison with the existing
actual-image hash map before reuse. Two focused tests reject both changed image
content and changed membership without overwriting the saved map. The completed
v1 driver's exact source is preserved with a verified source bridge; its
observations and science identities remain immutable. The changed driver must
use a fresh versioned native output for a future campaign. The existing saved
science is inspected through the independent readback without native reruns.

Current evidence directories are `pure-pilot-v2`, `geometry-v2`, `native-v1`
and `isolated-v1` under
`audit/resume-tranche-2026-11-01/strange-kaon-integrals/`.
`numpy-readback-v1/result.json` is the compact saved-science readback;
`resume-guard-v1` records the two guard tests.
`isolated-v3` records ordinary direct execution and demonstrated source-bound
resume; `execution-readback-v1/result.json` independently verifies these stages
and regenerates the exact native request SHA from saved points and explicit
azimuth inputs. A v2 checkpoint-only preflight failed before model evaluation
because NumPy's array-atol formatting rejected its assertion call; that source
snapshot and failed preflight are preserved in `isolated-v2`. No completed
native/JIT operator work was repeated.
The reproducible drivers are `scripts/qualify_strange_kaon_integrals_pure.py`,
`scripts/qualify_strange_kaon_integrals_native.py`,
`scripts/qualify_strange_kaon_integrals_isolated.py`, and
`scripts/readback_strange_kaon_integrals.py`. No gate is relaxed.
The repaired execution driver is
`scripts/qualify_strange_kaon_integrals_isolated_v2.py`, using the stage-aware
v2 worker; `scripts/readback_strange_kaon_execution_v2.py` checks its saved proof.
Mass/kinematic-coordinate gradient qualification and production raw-gradient
qualification remain separate from this six-XML bounded candidate.
