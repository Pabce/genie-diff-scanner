# Free weak QE: Llewellyn–Smith CC and Ahrens NC

P11 partial vertical slice, 2026-10-31. This ports natural Q² densities for all
six neutrino/antineutrino flavors on their allowed free-nucleon targets. It does
not claim nuclear folds, full tune closure, or the LS default native total.

The standalone JAX/x64 module is `models/free_weak.py`. Its CC path implements
the native LwlynSmithFFCC CVC combinations, axial provider, pion-pole
pseudoscalar factor and massive-lepton Llewellyn–Smith contraction. The NC path
implements Ahrens' separate vector/axial dipoles, isospin and sign dependence.
Neither path calls GENIE or ROOT. New native code stays in `reference/free_weak.cxx`.

Profiles checked:

| Direct native profile | Probe/target scope | Active continuous XML coordinates |
| --- | --- | ---: |
| G21_11a_00_000, LwlynSmithQELCCPXSec/Dipole, LwlynSmithFFCC/Dipole, BBA07 + dipole axial, TE off | νe/νμ/ντ on n; antiparticles on p | 42 |
| G18_02a_00_000, AhrensNCELPXSec/Default | all six flavors/signs, p and n | 7 |

The primary [receipt](../../audit/full-port-execution-2026-10-31/weak/log-qualified/summary.json)
records source/runtime/asset identities, resolved native registries and XML
search paths, samples, parameter vectors, native derivatives, integrals and
limits. [Compact fixtures](../../audit/full-port-execution-2026-10-31/weak/fixtures.json)
retain 392 direct native points for standalone regression tests. Raw native
requests and outputs are compressed individually; their atomic receipts verify
both hashes before resume. Every changed vector runs in a fresh native process.
Ambient GXMLPATH, GENIE_PDG_TABLE and GENIE_REWEIGHT overrides are rejected.

## Native equations and distinctions

Llewellyn–Smith uses negative native FA and a neutrino interference sign of -1.
Its CC rate scale multiplies the elementary result **before** the assume-free
return. Fp is `2*M_initial^2*FA/(m_pi^2+Q²)`; initial/final nucleon masses and
all charged-lepton masses remain distinct in phase-space limits and thresholds.
The density algebra uses the initial nucleon mass exactly as native source does.
The source's strict energy threshold and inclusive Q² comparisons are preserved,
with the native internal 1e-4 GeV² minimum. Nuclear effects are not folded in.

Ahrens uses the literal native coefficient `-0.66666667*sin²(WeinbergAngle)`.
Replacing that decimal by exactly -2/3 changes the native contract. Its native
`ValidProcess` returns true unconditionally; the standalone API instead restricts
its claimed physical domain to neutrino NC elastic p/n scattering. This does
not advertise arbitrary-current values as valid physics. NC neutrinos are
massless in the pinned native PDG table; flavor independence is checked, while
sign and hit-species dependence remain explicit.

The pinned PDG charged-lepton masses are 0.0005109989461, 0.1056583745, 1.77686
GeV. Defaults use those values; reference comparisons pass the exported masses
explicitly. Native GF=1.16639e-5 GeV^-2 and charged-pion mass=.13957018 GeV
come from Constants.h. Registry entries called `FermiConstant` and
`FineStructureConstant` are **not read** by these contractions. They are not
silently made active, and are not offered as XML fit coordinates. The low-level
constant arguments are separately explicit.

The API rejects unexpected parameter keys. Loaded but inactive controls are
source-classified and separately overridden in fresh native processes. For CC,
these include CKM-Vcd/Vcs/Vud/Vus (the density uses CabibboAngle), the NC scale,
SU3-D/F and WeinbergAngle (used by other FF methods), QEL-Mv (BBA07 ignores it),
registered GF/alpha, and IntegralNuclearInfluenceCutoffEnergy. Their sampled
natural-Q² predictions are identical under the recorded overrides. Discrete
TE/axial/elastic selectors, Pauli settings and integration controls are not
ordinary fit columns. Alternate axial/elastic providers may compose
algebraically but are not certified by this named-profile check. The BBA07
zero-proton-moment native singularity is rejected rather than analytically
continued; the full native dependency domain matters even for a neutron target.

## Values, derivatives, support and integrals

CC comparisons cover 1,256 native points and NC 2,592. The grids include beam
energies .05, .5, 3, 10 GeV, physical zeros below charged-lepton thresholds,
several interior transfers and both sides of support. They also include the
32/64-node integral grids at 5 and 20 GeV. Every active XML coordinate has two
independent centered native finite differences, with perturbed forward values
checked as well. Fixed point gates are rtol=2e-10, atol=1e-24 GeV^-4; the scaled
point derivative difference over max(abs(nominal),1e-18) must be below 3e-5.

The Q² integral uses an exact log-Q² change of variable with its Jacobian and
moving endpoints inside AD. Linear-Q² remains available for independent
refinement. Native point values at the same quadrature nodes independently
check the integral, rather than borrowing standalone forward evaluations.
Integral XML finite-difference errors over nominal must be below 2e-6. The
32/64 refinement gates are 2e-6 relative for values and 2e-5 scaled derivative
error over nominal. At the checked profiles the maximum value refinements are
1.80e-9 (CC) and 1.58e-11 (NC); gradient refinements are 9.27e-8 and 4.64e-10.
The largest native integral-derivative discrepancy is below 8.78e-10. Separate
standalone tests compare log integration with a 512-node linear reference and
check an energy derivative with live boundaries.

Exact floating-point lower-bound equality is deliberately unqualified: two
initial massive-boundary inputs differed by an ULP between native/JAX limits,
changing the inclusive predicate. The failed cases are retained under
`weak/nominal/failed-exact-floating-boundaries.json`. The kernels have no added
tolerance or smoothing. Qualified boundary checks use explicit neighboring
points; the exact 1e-4 fixed cutoff is also checked. Threshold/competing-boundary
coincidences do not receive asserted two-sided gradients. Malformed/nonfinite
inputs return NaN; unsupported channel/parameter selections raise. These are
sampled local coefficient neighborhoods, not a global model-validity envelope.
Below the tau threshold, the clipped discriminant uses a safe inactive square
root so the integral's energy derivatives remain exactly zero on that open
physical-zero domain. Invalid pion-mass arguments remain NaN even there.

Natural density units are GeV^-4; a Q² integral is GeV^-2 per free nucleon.
No outgoing-lepton 2D density is fabricated from the free elastic measure. CC
outgoing-lepton bin projections remain a separate integration task.

## Native totals are separate contracts

Ahrens' native `Integral()` uses QELXSec to integrate the same Q² density. At
5 GeV all twelve flavor/sign/species total comparisons agree to better than
4e-11 relative. All seven active XML coordinates also receive two-step native
`Integral()` finite-difference checks; those results are reported separately
from point-density and quadrature checks in the receipt.

The default LS `Integral()` uses **NewQELXSec**, which integrates
`FullDifferentialXSec` in COM angles. It is not simply the source's Q² formula
with a different numerical rule. Measured differences between that total and
the integrated Q² density are about 0.034–0.174% at 5 GeV across the six
flavors/signs. No normalization factor is fitted. The native default LS total
is explicitly **unqualified**; implementing and checking its free full-
differential limit is the exact next P11 task. Nuclear averaging and binding
in NewQELXSec are further work, not hidden inside the free Q² interface.

Earlier `weak/full/` checks passed native point/FD equivalence but their
linear-Q² 32/64 rules differed by up to 0.34% in CC integrals at 20 GeV. They are
retained, and do not qualify the production integral rule. The log-Q² pilot
passed the declared gates before the fresh native campaign was launched.
Completed native configurations were preserved and reused whenever their exact
source/runtime/input hashes matched. No physics threshold, sampling defect or
native source was modified to obtain agreement.

## Reproduction and remaining work

```sh
.venv/bin/python scripts/build_free_weak_reference.py
GENIE=/Users/pbarham/opt/genie-dev .venv/bin/python scripts/validate_free_weak.py \
  --output out/free-weak-new
.venv/bin/python -m pytest -q tests/test_free_weak.py
```

The main corrected native campaign took 98.6 seconds, including 85.4 seconds of
native subprocess work; subsequent total-gradient/inactivity checks are recorded
in the cache and run history. These are validation timings. Production throughput
and a broad performance domain remain unqualified. The work uses local CPU
only, bounded pilots, progress messages and atomic checkpoints.

Remaining P11 scope includes the native LS full-differential total, outgoing
CC/NC lepton projections, alternate FF configurations, nuclear suppression/folds,
Smith–Moniz/Nieves families and full tune dispatch closure. The provider port is
source-backed by GENIE b230cbdd, principally LwlynSmithQELCCPXSec.cxx,
LwlynSmithFF{,CC}.cxx, AhrensNCELPXSec.cxx, KineUtils.cxx, KPhaseSpace.cxx and the
selected XML. Native authorship/terms remain credited to the GENIE
Collaboration (including Costas Andreopoulos and subsequent contributors);
this is local independent numerical implementation and oracle output, not
publication or a redistribution of native source/data payloads.

The subsequent [free COM implementation](FREE_WEAK_COM_PORT.md) supplies the
separate full-differential contraction and its resolved support integral.
It also distinguishes the native unsplit `Integral()` numerical behavior from
an explicitly support-split native reference. The historical Q²-density
receipts above retain their original scope and inputs.
