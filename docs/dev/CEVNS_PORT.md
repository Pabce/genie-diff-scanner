# Patton CEvNS: first P16 slice

The original bounded evidence below is retained. The [full heading 15 interface
and qualification](CEVNS_HEADING15.md) extends target, numerical and dispatch
coverage while preserving these reference results.

`models/cevns.py` implements standalone JAX/x64 differential recoil and Q2
kernels, finite recoil bins and a converged Q2 projection of the pinned native
Patton model. This promotes a direct-model numerical profile over its recorded
cases. It does not promote native default quadrature, native `Integral` numerical
parity, complete coherent-family coverage, or any tune's CEvNS dispatch.

The owning source is GENIE `b230cbdd6b35bedcd0725cd0962a9ff57d58d695`,
`Physics/Coherent/XSection/{PattonCEvNSPXSec,NuclDensityMomentIntegrand,CEvNSXSec}.cxx`,
with NuclearUtils and KPhaseSpace/KineUtils services. The implementation is
attributed to the GENIE Collaboration; the distribution/academic-use terms
checked for this local work are recorded in the
[nuclear infrastructure report](GENERAL_NUCLEAR_PORT.md). No external table
payloads are imported by this slice, and no reference repository is changed.

## Native physics and measure contracts

Several conventions differ from a generic textbook CEvNS implementation and
are preserved explicitly:

- The native moments are `2*pi*integral rho(r)*r^k dr`, for k=0,2,4,6.
  There is no extra radial-volume r² factor. Moment ratios cancel the common
  normalization, but not the configured upper limit.
- `Radius(A)` uses the numerical default `kNucRo`, which is 1.2 fm expressed in
  natural units (about 6.08 GeV^-1), times `A**0.3333333`. Patton uses that
  numerical result as an fm integration limit. The standalone profile preserves
  this behavior; it does not replace it with 1.2 times A^(1/3).
- The recoil mapping is `TA = Q2*E/(2*E*M+Q2)`, and
  `dTA/dQ2 = 2*E²*M/(2*E*M+Q2)²`. Differential units are GeV^-3 for dσ/dTA,
  GeV^-4 for dσ/dQ², and GeV^-2 for an integrated cross section, per nucleus.
- Native point kinematic validity requires positive Q² and positive neutrino
  energy. It does not apply the native total's Q² upper integration bound to
  each kernel call. Point values above 4E² therefore retain the native positive
  parts; the total and recoil-bin APIs intersect the range [1e-12,4E²].
- Native form-factor and kinematic positive-part clamps are preserved. A
  negative neutron Taylor polynomial yields zero, with no smoothing.
  Q²=0 is the native checked-kinematics zero and has an undefined point derivative.

The neutron polynomial has a unique positive zero. Its moment coefficients
satisfy the Cauchy–Schwarz moment inequality, which makes its derivative strictly
negative. `form_factor_root` bisects this root and provides its implicit JVP.
The total integrates only up to the smaller of that moving root and the native
Q² maximum. The root, the integration width, and transformed quadrature nodes
remain live in AD. Native integrals with 4E²<=1e-12 hit an assertion; the
standalone API explicitly marks that total domain invalid rather than fabricating
an accepted zero.

All six neutrino/antineutrino flavors use the same native NC kernel in the
massless-neutrino profile. Electron/positron or arbitrary probe calls are not
accepted by this supported API. Target masses are explicit inputs resolved from
the native PDG table in reference fixtures; they are not inferred from A alone.

## XML closure and numerical profiles

`nuclear-density-moment-gsl-upper-limit` is optional XML, and is an active input:
it changes the moment integrals and their ratios. It is never frozen in a table
or assigned a blanket zero derivative. Tests at multiplier .2 establish active
value and derivative dependence; multiplier 10 is also checked for values.

`WeinbergAngle` is read natively but is inactive for this exact model because
native Fp is identically zero. Independent native overrides to .1 and 1.0 radians
give identical outputs. It is classified as inactive and rejected as an active
derivative request, rather than presented as an implemented fit coordinate.

Moment relative/absolute tolerances and maximum evaluations are numerical
convergence controls, not physics derivative coordinates. The total integrator
selector and its method are discrete; its tolerance/budget settings are numerical.
The native `gsl-min-eval` is read but unused in CEvNSXSec::Integrate. Fundamental
GF, hbarc, the default radius coefficient, and the Q² floor are explicit low-level
inputs but are not claimed as XML parameters of Patton.

The qualified comparison profile tightens native moment integration to absolute
1e-12 and relative 1e-10. The independent native Q² projection uses absolute
1e-28 GeV^-2 and relative 1e-10. The standalone reference rule uses 512 moment
nodes and 64 Q² nodes; 1024/128 rules independently check values and active
upper-limit derivatives. The low-level routines accept explicit rules; their
numeric status does not certify an arbitrary caller-selected quadrature order.
Every raw fixed-rule Prediction therefore reports `errors=NaN` (unknown),
including differential values whose density moments require quadrature. Value
and gradient statuses assess the input/physics domain only. A coarse 16-node
Pb208 E=.2 GeV rule differs by 129.8% from 1024/128 despite valid inputs; it
must not be accepted as converged. The separate
[checked integration wrappers](CEVNS_INTEGRALS_PORT.md) now assess density and
transfer refinement at runtime, while this raw module and its evidence remain
unchanged. Those wrappers qualify values and the named upper-limit XML
derivative separately; a successful value never certifies every derivative.

Native default numerical behavior is retained as separate evidence:

- Default moment absolute tolerance is **1**, permitting sizeable moment errors.
  At Ar40 the first moments differ by 0.83% and 1.70% from the tightened native
  calculation; Pb208 differences reach 7.03%. Sampled default differential
  predictions differ by up to 2.99% (Ar40) and 2.11% (Pb208).
- Native `CEvNSXSec::Integral` hardcodes an absolute tolerance of 1 in units of
  1e-38 cm². Tightening its relative tolerance cannot remove that absolute-error
  allowance. At E=.2 GeV Ar40 its result differs from an independently converged
  integral of native XSec by 0.0126%.

No native integrator is patched or reproduced as a sampling/physics defect.
The standalone converged projection and native approximate `Integral` are
separate capabilities; numerical parity with the latter is not promoted.

## Evidence and bounded domain

[Final validation summary](../../audit/full-port-execution-2026-10-31/cevns/qualification-v5/summary.json)
records 26 native configuration processes, 24 point records per process. The
192 qualified baseline records cover He4, C12, Ar40 and Pb208 at upper multipliers
.2 and 10; all six probe flavors at E=.03 GeV; and muon-neutrino points at
E=.01, .03 and .2 GeV, including Q²=0, 20%, 99%, 100%, 101% and ten times the
native total upper limit. This is a bounded sampled domain, not unrestricted
energy/target or all-tune qualification.

Native values are compared independently in both differential measures. The
maximum relative point discrepancy is 2.31e-9 under a 2e-8 gate. Converged native
Q² projections agree within 2.55e-11 under a 2e-8 gate. Density moments pass the
2e-9 relative gate. Upper-limit derivatives at .2 are checked for C12, Ar40 and
Pb208 against independent native central differences at steps 1e-4 and 3e-5,
including point kernels and integrated values. The maximum scaled discrepancy
is 1.81e-6 under the declared 2e-6 gate; stronger quadrature also checks gradients.

Ten focused tests cover the analytic MHO moment identity, native recoil
Jacobian and inverse, implicit root derivative, active upper-limit derivatives,
point/total invalid domains, all supported flavors, recoil/Q² bin equality,
and refined integral convergence. The initial 256-node moment rule failed a
stronger Pb208 comparison by 2.17e-8; it was replaced by 512 nodes, with the
original test gate retained. No fit, event sample or dataset expansion was needed.

The initial native campaign took 17.10 s. Later identity and boundary-status
checks reused all completed reference cases with matching inputs, native binary,
configuration, source and output hashes. Each process receipt records actual
DYLD-loaded image hashes, including ROOT; reuse verifies these hashes again.
The final reanalysis took 6.82 s, including verification of loaded libraries.
The [identity](../../audit/full-port-execution-2026-10-31/cevns/qualification-v5/identity.json)
and individual process receipts preserve commands, source/configuration/PDG
hashes, separate numerical profiles and timing.

A historical [bounded CPU timing](../../audit/full-port-execution-2026-10-31/cevns/timing-v2.json)
for Ar40 and active multiplier .2 measures repeated differential and total values
at 25/26 microseconds, and their upper-limit derivatives at 36/38 microseconds.
First-call compilation takes 35–79 ms. These are single-profile timing probes,
not full-family performance qualification. Its identity predates the raw-error
metadata correction and is retained as historical performance evidence.

Reproduction:

```sh
.venv/bin/python scripts/build_cevns_reference.py
.venv/bin/python scripts/validate_cevns.py --output out/cevns-new
.venv/bin/python scripts/validate_cevns.py --output out/cevns-new --resume
.venv/bin/python scripts/validate_cevns.py --output out/cevns-reanalysis \
  --reuse-native-from out/cevns-new
.venv/bin/python -m pytest -q tests/test_cevns.py
```

The direct adapter bootstraps G21 configuration solely to instantiate Patton and
its services. It does not prove any G21 tune interaction-list dispatch. The
separate generic G18 CEvNS list pilot is blocked by missing/incorrect dispatch
closure involving a native optional dummy class; no GENIE XML is changed here.
Remaining P16 work includes tune dispatch, broader numerical/domain qualification,
and RS/BS/Alvarez–Ruso/diffractive families. This slice does not qualify those
models or introduce their formulas.

Independent integration review corrected the result packaging before promotion:
all results have an explicit leading component axis `(1, ...points)`, and
`.total` preserves trailing point axes. A vector-point test prevents accidental
summation over points. The final v4 audit rechecks all native comparisons after
this contract correction and the nuclear invalid-lookup fix, without rerunning
native calculations. [Updated timing](../../audit/full-port-execution-2026-10-31/cevns/timing-v2.json)
uses that component-aware API and records its exact historical module identity.
The subsequent v5 reanalysis reuses all 26 native configurations under the final
raw-error metadata and nuclear service identity. All native value, gradient and
refinement gates remain unchanged; the raw API no longer claims zero numerical
error for unassessed rules.
