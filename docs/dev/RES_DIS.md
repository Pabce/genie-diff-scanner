# G21 elementary electron RES and DIS

The standalone JAX implementation now includes both elementary components:
18 EM resonances on each of proton and neutron, and inclusive BY/GRV98 DIS
with direct AGKY low-W suppression. One shared `Common.wcut` controls both.
The production code needs Python/JAX and the external PDF asset; it does not
load GENIE, ROOT, GSL or LHAPDF.

This completes the elementary part of M4. The subsequent
[C12 nuclear implementation](NUCLEAR_RES_DIS.md) supplies the fold and complete
point interface. The elementary per-nucleon results in this report must still
not be added directly to per-nucleus QE/MEC predictions.
The student's fit, other targets and underlying tensor/PDF construction remain
separate unfinished work.

## Run and units

```bash
uv sync --locked --extra test
.venv/bin/python examples/components/res_dis.py \
  --pdf-grid /path/to/GRV98lo_patched.LHgrid
```

The example evaluates a W integral on each nucleon at E=4 GeV, Q²=.43 GeV²,
W=1.12–2.18 GeV, and reports six selected derivatives: the RES scale, Mv,
Omega, DIS scale, NRB scale and shared Wcut. QE/MEC supply the other two scales
in the original eight-parameter list. This is an elementary integration test,
not an experimental outgoing-electron energy/angle bin.

- `res_em.density`: 18 channels, ordered by `res_em.NAMES`.
- `dis_em.density`: one inclusive channel, with u/d valence, u/d antiquark and
  sea, and strange contributions counted once. No extra charm subtraction is
  active for this EM process.
- Point units: nb/(GeV³), d²σ/(dW dQ²), per struck nucleon.
- `inelastic_w.integral`: `[sum_RES, DIS]`, nb/GeV², integrated in W. It does
  not divide by W-bin width.
- `checked_integral`: compares values **and derivatives** at two quadrature
  orders. Nonconvergence, invalid inputs and nonsmooth boundaries reject the
  Jacobian with NaNs. This is an error estimate, not a rigorous error bound.

`neutron=False` selects proton; `True` selects neutron. The reference adapter
uses C12 interactions with nuclear DIS corrections explicitly disabled and
removes the six-scattering-center multiplicity. It retains native process and
kinematics checks. It does not use `kIAssumeFreeNucleon`, which would bypass the
DIS scale in this build.

## What is parameterized

The fit subset is independent of the model inputs. `Common`, `res_em.Parameters`
and `dis_em.Parameters` expose masses/constants, the RES masses and widths,
three width limits, scales, vector mass, oscillator parameter, BY coefficients,
PDF and structure-function Q² floors, Weinberg angle, and separate p/n KNO
alpha, beta, Levy-c and multiplicity-two/three weights.
`inelastic_parameters.BINDINGS` resolves 33 native parameter names. Other
explicit inputs are available through their typed parameter fields.

Selections and capabilities are deliberate:

| Dependency | Current treatment |
| --- | --- |
| RES-Mv, RES-Omega, RES scale, all 18 masses/widths and BW normalization limits | Explicit; normalization is recomputed inside AD |
| Shared Wcut | One field, exact RES veto and low-W DIS transition |
| BY-A/B, Cs/Cv, X0/X1/X2, Q² prescriptions | Explicit scaling variables, PDF modifications and structure functions |
| KNO-Alpha/Beta/LevyC-vp/vn, EM m2/m3 weights | Explicit discrete multiplicity probabilities, including normalization |
| Fundamental masses/constants | Explicit numerical inputs; not all are native XML tuning dials |
| RES axial/weak inputs, charm mass | Inactive in this selected elementary EM branch; resolver rejects requests to fit them here |
| KNO-EM-* aliases in XML | Not consumed by the pinned AGKY reader; resolver rejects them instead of inventing effects |
| Alternative form factors, weak/positron channels, optional nuclear corrections | Unsupported discrete/model alternatives |
| Microscopic PDF-fit inputs | Unsupported behind the fixed GRV98 asset; no manufactured zero derivative |
| Nuclear density/removal energy/boost/measure inputs | Await the nuclear fold; not aliases of the elementary parameters |

The numerical coefficients and algebraic selection rules defining FKR,
Whitlow R, and the selected GRV preprocessing are fixed model definitions.
Adding new phenomenological deformations would require a named model extension,
not a claim that they were native tune dials. The full scope still includes
parameterized replacements for externally fixed physics.

## Runtime findings that affect derivatives

### PDF interpolation is triangular in this build

The compiled `libGFwNum` links `TGraph2D::Interpolate`; it does not use the
alternative GSL bilinear branch. Its source has the GSL-version include
commented out. Direct PDF probes and the full DIS comparisons verified this
runtime distinction. A bilinear first implementation disagreed away from grid
axes and was rejected.

`assets/grv98.py` loads the exact external asset (SHA256
`8320112ee7446816d5352c30febdf538fffcc979f5ddbbf709ebd531909c9967`), applies
native column preprocessing, then interpolates in log(x), log(Q²) using the
ROOT 6.40 connectivity. Only the numerical triangle connectivity is packaged;
no PDF values are redistributed. `reference/grv_topology.cxx` independently
exports this connectivity from the grid axes and checks that every cell has
two consistent triangles. A different grid or interpolation backend requires
its own explicit provider and validation.

W quadrature splits at both PDF x-grid crossings and triangle-diagonal
crossings. Their positions depend on BY parameters, masses and the PDF scale,
and remain in AD. A native interpolation-knot derivative can be nonsmooth.

### The nominal PDF floor has no classical two-sided derivative

The GRV reader maps Q²<=.8 to .80001, while Q² just above .8 is evaluated at
its actual value. This is a small real jump. Consequently, varying the shared
`PDF-Q2min` about its nominal .8 at low external Q² has no classical two-sided
derivative. The implementation preserves and flags this behavior.

A full Jacobian request at this kink is rejected. A fit subset that holds the
floor fixed may still obtain derivatives of other parameters through
`checked_integral(..., parameter_names=(...))`. The example demonstrates this
at the nominal tune. `parameter_names` must be static when using JIT.
Full-input derivative tests move this one control to .9, away from the kink;
nominal-value and original-fit-subset tests retain .8. Nothing is silently
smoothed or substituted in a nominal prediction.

### Breit–Wigner normalization stays differentiable

The implementation integrates the native running-width formula from .001 to
MR + Nwidth*Gamma, including the native subthreshold contribution to the
normalization. The physical density separately applies the actual EM
kinematic support, RES width caps and Wcut. The native width-cap if/else chain
also applies the general cap to oscillator-index 0/2; that detail is retained.

JAX quadrature splits the normalization at its two pion branch points and the
resonance mass, with a sine mapping to resolve endpoint square roots. Both
endpoints and normalization depend on parameters. There is no parameter-frozen
normalization cache.

GENIE's cached Simpson normalization has a small quadrature discrepancy,
maximally about 3.9e-8 relative in these point predictions. Finite differences
of its width-limit controls amplify integration noise, particularly for L=0.
For those three controls, `reference/res_norm.cxx` independently integrates
GENIE's **own** BW function with adaptive ROOT quadrature, tolerance 1e-11
relative. The oracle comparison removes the known native numerical norm and
applies this converged norm. Raw native errors are retained in the receipt.
This is a documented numerical refinement of the same formula, not a fitted
scale adjustment. The other 30 native-control checks use unmodified native
cross sections.

### Resolved discontinuities and coincident partitions

At Wcut, RES becomes zero and DIS becomes unsuppressed, with no NRB multiplier.
The W-integral derivative therefore includes the RES left-limit density and
`DIS_bare*(NRB_scale*suppression-1)`. Their signs need not coincide.
AGKY adds multiplicity states at neutron_mass + (n-1)*pion_mass; those genuine
jumps and their moving endpoints are also resolved.

Two auxiliary partition boundaries can coincide even where the physical
integrand is smooth. Collapsed intervals must evaluate their endpoint flux at
the actual shared coordinate. An early implementation used an arbitrary safe
coordinate; that produced false resonance-mass derivatives which survived
order refinement. Independent finite differences of all explicit inputs found
the problem. A dedicated regression checks that coincident inactive RES caps
cannot create a DIS dependence on a resonance mass.

## Validation and reproduction

Accepted artifacts are in [the RES/DIS audit](../../audit/res-dis-2026-10-29/summary.json).
The preserved failed development snapshots remain under `out/`; accepted native
batches were reused only with matching runtime, commands, inputs and hashes.

- 234 nominal and 234 varied kinematic points; 38 channel values per point
  (36 resonance channels and p/n DIS), including thresholds and physical zeros.
- Native control finite differences at two steps for 33 controls. The BW-limit
  exception is described above; full-input tests use PDF-Q2min=.9.
- Proton and neutron W integrals at orders 16 and 32, plus independent native
  Wcut finite differences at steps 1e-4 and 3e-5 GeV.
- All explicit scalar inputs additionally receive JAX-integral finite-difference
  checks and value/gradient refinement. These checks establish numerical AD
  consistency, not independent native physics validation of every new variation.
- Analytic helicity zeros, multiplicity normalization, native PDF-floor kink,
  the Wcut Leibniz identity, invalid/unsupported inputs, and coincident-boundary
  derivatives are covered by offline tests.

The representative proton W integral gives RES=215.95257264 and
DIS=277.38721855 nb/GeV². Its Wcut derivative is respectively +383.06167580 and
-131.63500907 nb/GeV³. The corresponding neutron values are 171.23066612 and
214.06416466, with derivatives +304.50183719 and -155.43203481.

```bash
source /Users/pbarham/opt/genie-dev/setup_m5.sh
unset GXMLPATH GENIE_REWEIGHT GENIE_PDG_TABLE
.venv/bin/python scripts/build_res_dis_reference.py
.venv/bin/python scripts/build_res_norm_reference.py
.venv/bin/python -u scripts/validate_res_dis.py --output out/res-dis-new-run
# Resume only an identical interrupted validation:
.venv/bin/python -u scripts/validate_res_dis.py --output out/res-dis-new-run --resume
.venv/bin/python -m pytest -q
```

The large-scan reference process was observed to crash during native global
teardown after completing and flushing its outputs. The development adapters
explicitly flush checked results and terminate without ROOT singleton teardown.
They still fail on computation/input errors. This does not affect production
JAX execution and does not establish that the GENIE runtime has been repaired.

## Source and attribution

The pinned source and runtime hashes are recorded in `identity.json`. Relevant
GENIE code includes `BSKLNBaseRESPXSec2014`, `RSHelicityAmplModelEMp/EMn`,
`BWFunc`, `BaryonResUtils`, `QPMDISPXSec`, `KNOTunedQPMDISPXSec`, `BYStrucFunc`,
`QPMDISStrucFuncBase`, `BYPDF`, `GRV98LO`, `AGKYLowW2019`, `KineUtils` and
`Interpolator2D`. The formulas are expressed as independent array kernels with
this implementation as compatibility reference; upstream source was not copied
wholesale into the production package.

Physics background: [Rein and Sehgal, Annals of Physics 133 (1981)](https://www.pas.rochester.edu/~ksmcf/rein-sehgal/rein-sehgal.pdf),
and [Bodek and Yang, hep-ex/0308007](https://arxiv.org/abs/hep-ex/0308007).
The actual local G21 implementation, including its legacy F1/F2 prescription,
is the compatibility contract. Fixed tensor/PDF assets remain external, and
upstream redistribution terms still need resolution before publishing a bundle.
