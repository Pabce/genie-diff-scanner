# Elastic form factors and first free-target slice

Implementation package P10 and the EM part of P11, 2026-10-31. This is a
source-locked partial delivery, not full P10/P11 or tune closure. The existing
C12 APIs and controls are unchanged.

The standalone JAX/x64 implementation supplies six elastic providers (Dipole,
Galster, BBA03, BBA05, BBA07, z expansion), three axial providers (dipole, running
axial mass, z expansion), and a free-nucleon Rosenbluth density/elastic measure.
Every implemented continuous XML dependency is an explicit dictionary entry;
model selectors, isoscalar choice, z order and Q4limit are discrete options.
The native resolved vector element spelling is `QEL-Z_AP-0`, etc. There are
133 consumer/key coordinates across the nine tested providers, including keys
shared by several consumers. This count is not 133 independent tune controls.

The primary evidence is [correct-target form-factor validation](../audit/full-port-execution-2026-10-31/elastic/full-v2/summary.json)
and [free Rosenbluth validation](../audit/full-port-execution-2026-10-31/elastic/rosenbluth-v2/summary.json).
Each directory has a runtime/source identity plus atomic, hash-verified compressed
native outputs and request receipts. The new adapter calls native public models;
production modules never import GENIE or ROOT. No event samples or fits are used.

## Source contracts preserved

- Dipole EL reads **QEL-Mv**, despite the `EL-Mv` wording in its XML comment.
- Galster reads optional `isIsoscalarNucleon`; when enabled its mass is the
  average of the resolved PDG proton/neutron masses. It is a discrete branch.
- BBA03 retains its continuous but generally nonsmooth Gep join at `BBA03-Q2Max`.
  The join coordinate remains active above the boundary. Gradients exactly on
  the join are not promoted as two-sided derivatives.
- BBA07 uses `Constants.h` proton/neutron masses, not arbitrary hit-target mass.
  Its native constants are 0.938272081 and 0.939565413 GeV. All 28 Lagrange-node
  values and eight rational coefficients remain live, along with both moments.
- The z expansion recomputes the normalization and optional Q4 constraint
  coefficients inside AD. The implementation solves the five linear constraints
  directly, independently of the native closed expressions. `T0`, `Tcut`, every
  input coefficient and the zero-transfer normalizations stay connected.
- Running axial mass uses `Ma*(1+E0/E)` only for A>2; the free/deuteron `E0`
  derivative is genuinely inactive. Both target branches are in the fixtures.
- `kIAssumeFreeNucleon` causes Rosenbluth to return **before** its EM scale.
  An actual free p/n target without that flag retains `QEL-EM-XSecScale`.
- Native free targets use ion IDs **1000010010/1000000010**, with hit PDGs
  2212/2112. The reference adapter rejects invalid native targets.

## Qualification and limitations

For form factors the native samples use Q² = 0, 1e-5, .02, .12, .7, 1.5, 6.1,
10 GeV²; proton/neutron hit masses; electron/positron probes; and free/C12
contexts. Every active XML coordinate is compared against fresh native processes
at two centered steps. The fixed value gate is rtol=5e-10, atol=3e-11; the scaled
coordinate derivative gate is rtol=1e-4, atol=2e-6. Steps are conditioned on local
response sensitivity for tiny high-power polynomial coefficients. Failed larger
step trials remain in the earlier `full/` evidence. These are sampled local
parameter neighborhoods, not a proof for arbitrary coefficient vectors or a
continuous global validity envelope.

The default axial/elastic z configurations have Q4limit=true. False-Q4limit and
Galster's isoscalar alternative have native **value** checks; their full native
XML derivative grids remain open. Other z polynomial orders are implemented
through their static shape but have not been independently native-qualified.

The native ZExpEL default cannot load: it requires `QEL-Gep0`, `QEL-Gmp0`,
`QEL-Gen0`, `QEL-Gmn0`, none of which occurs in the pinned XML. The failed native
log is retained in `nominal/cache/`. ZExpEL validation therefore uses a declared
direct-model fixture setting these to 1, 2.793, 0, -1.913042. This does not close
any default tune or silently supply missing imported parameters.

The Rosenbluth/BBA07 slice checks 50 points for e-/e+ and free p/n at beam
energies .3, 1, 3 GeV, with three interior Q² fractions and explicit sides of
both the .02 GeV² cut and the native upper support. All 39 continuous XML
coordinates (38 BBA07 plus rate scale) have two-step independent native FD
checks. Four bin comparisons use p/n at E=2 GeV, Eprime in [.9,1.5] GeV,
full cosine range, and independently sampled native Q² densities with 32/64
Gauss nodes. Values use rtol=2e-12, atol=1e-16 in natural units; each scaled
XML derivative difference divided by max(abs(nominal),1e-12) must be below 2e-6.

Rosenbluth's formula internally treats the lepton as massless, whereas native
`KPhaseSpace` applies its massive `electromagnetic::InelQ2Lim_W` prescription.
Both are reproduced separately. The default electron mass is the pinned PDG
value 0.0005109989461 GeV; callers may pass the resolved reference value. A
follow-up corrected the earlier rounded 0.00051099895 default. Because boundary-sample coordinates are generated from that mass, their exact
input identities changed slightly; 157 refreshed native configurations passed,
while four unchanged bin configurations resumed from verified checkpoints. That native upper limit is slightly different
from exact two-body kinematics. `rosenbluth_dq2` is the native natural-coordinate
contract. `elastic_energy` and `rosenbluth_elastic_measure` use exact two-body
lepton kinematics to project that density; the result is
`delta(Eprime-Eelastic)*dσ/dcosine`, not a finite ordinary two-dimensional point
density. The physical projection is checked by energy-momentum identities and
independent native Q²-bin integration; it is not claimed to reproduce a separate
native outgoing-angle projection API. Natural units are GeV^-4 for dσ/dQ² and
GeV^-2 for integrated bins or dσ/dcosine. The latter includes azimuth; divide
by 2*pi for dσ/dΩ.

Checked evaluation returns physical zero outside native support. Malformed
inputs return NaN, not zero. A follow-up fixes nonfinite bin coordinates
previously masked as an empty interval; finite checks cover all energies, masses,
bounds, couplings, scales and cuts before an empty interval is accepted. An explicit unchecked kernel is available only as
a formula diagnostic; its forward singularity and exact massless backward
endpoint are not qualified. Negative rate scales are outside the declared
physical adapter domain. A zero proton magnetic moment preserves the native undefined Gmn in BBA07
and the undefined high-Q² Gep branch in BBA03 (q>Q2Max only), rather than
continuing cancelled algebra through 0/0. The independent review probe is
[retained](../audit/full-port-execution-2026-10-31/review-core/mup-zero-native.jsonl).
Coefficient poles, BBA03 join coincidences, BBA07
Q²-coordinate derivatives at zero, and competing bin-boundary coincidences
need separate domain treatment. Native total `Integral()` parity is unqualified.

`transverse_enhancement` provides the pure already-resolved A/B equation with
analytic tests, including the nonzero amplitude derivative at A=0, B!=0.
Subsequent [LS/MK provider and native isotope/range-map qualification](QEL_FORM_FACTORS_PORT.md)
checks all 91 selected provider-coordinate occurrences and eight TE map
coefficients. The [free weak natural-Q² profiles](FREE_WEAK_PORT.md) and
[free COM profile](FREE_WEAK_COM_PORT.md) also have separate receipts. Those
certificates retain their own selectors, consumers and numerical limits;
broader TE composition, alternate providers, nuclear folds and whole-tune
closure are not inferred from them.

## Reproduce and resume

```sh
.venv/bin/python scripts/build_elastic_reference.py
GENIE=/Users/pbarham/opt/genie-dev .venv/bin/python scripts/validate_elastic_form_factors.py \
  --output out/elastic-new
GENIE=/Users/pbarham/opt/genie-dev .venv/bin/python scripts/validate_elastic_form_factors.py \
  --output out/rosenbluth-new --rosenbluth-only
.venv/bin/python -m pytest -q tests/test_elastic_form_factors.py tests/test_free_elastic.py
```

The build wrapper reuses the recorded local native compiler/link flags. The
validation rejects ambient GXMLPATH/PDG/reweight overrides. Every changed native
parameter vector gets a new process; the resolved registry, XML search order,
input points, loaded libraries and elapsed time are retained. Completed native
configurations resume only on exact request/runtime identity and output hashes.
Meaningful stdout updates occur every ten new configurations. Each raw result
is atomically saved before its receipt; interrupted raw outputs are preserved.
Production Python changes trigger recomputation of comparisons but do not alter
native inputs. No multiworker benchmark is launched by this script.

Earlier `pilot/`, `nominal/`, `full/`, `rosenbluth/` and `backward-endpoint/`
evidence is **unpromoted**: the direct adapter initially supplied hit PDGs as
native target IDs. The FF hit-mass algebra matched, but the Rosenbluth target
multiplicity was zero; this was caught by the independent native comparison
before promotion. `full-v2/` and `rosenbluth-v2/` use valid ion encodings and a
reference adapter that rejects the original mistake. Failed coarse FD trials
are also retained, with their unchanged gates and corrected step procedure.

The physics equations follow the pinned GENIE sources under
`src/Physics/QuasiElastic/XSection` and `Framework/Utils/KineUtils.cxx`, with
source hashes in each identity. Original GENIE code credits include
C. Andreopoulos, I. Kakorin, K. Kuzmin, V. Lyubushkin, V. Naumov, A. Meyer,
K. Borah and B. Coopersmith. GENIE headers refer to
http://copyright.genie-mc.org; local license/distribution clearance remains a
repository-level open task. Native implementations or data payloads are not
redistributed here; this is local independent numerical implementation and
reference-output evidence, with no publication authorized.
