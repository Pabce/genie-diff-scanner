# C12 SuSAv2 electron MEC

The second physical component is implemented in standalone JAX/x64: inclusive
C12 electron MEC, with point values, parameter Jacobians and finite-bin
integration. It uses the native response table directly, not an emulator of
scanner predictions. Production evaluation needs neither GENIE nor ROOT.

## Run

```bash
uv sync --locked --extra test
.venv/bin/python examples/components/mec_c12.py \
  --tensor-dir /path/to/external/tensors
.venv/bin/python -m pytest -q
```

Only `SuSAv2_1000060120_MEC_EM.dat` is loaded for inclusive MEC. The audited file
has all 400×400 entries, q0/q3 grids 0.005–2 GeV with 0.005-GeV spacing, and
SHA256 `3da5eb0dfb8a5965c8b01b8ab64818af39e0ded3bcdd694b4d38f298c4f48cd2`.
The loader is strict and checks that hash by default. The QE missing-tail
compatibility policy is **not** used. No table payload is redistributed.
The example explicitly chooses Q²_min=0.03 GeV² to exercise an active boundary;
the model default remains 0.02 GeV².

## Model contract and differences from QE

The provisional profile is G21_11a_00_000 / EM, electron probe 11 on C12. The
native cross-section model is `SuSAv2MECPXSec/Default`, with no optional
`MECScaleAlg` or `QvalueShifterAlg`. The reference adapter rejects those optional
algorithms; the standalone capability contract rejects requests to vary them.
Other nuclei/probes, pair fractions and tensor-internal parameters remain
unsupported by this component.

The single output channel is `MEC_inclusive`, already **per nucleus**. There is
no Z/2, N/2 or additional factor of 12. pn/pp response grids belong to native
`PairRatio`, not the inclusive XSec evaluation, and are not added to the total.
The live G21 interaction audit enumerated one inclusive EM MEC interaction with
no hit-cluster subdivision. The adapter constructs this same interaction.

For C12 the native energy shift is

```text
Delta_Q = 2 * (Eb_target - Eb_reference) - 2 * Eb_reference = -2 * Eb_C12
q0_table = (E - Eprime) - Delta_Q = (E - Eprime) + 2 * Eb_C12
```

Thus the external `RFG-NucRemovalE@Pdg=1000060120` parameter has a **nonzero MEC
shape derivative**. This is distinct from the external shift in C12 QE, where
target and reference removal energies cancel. It does not recover the binding
energy dependence of the microscopic calculation used to make the fixed table.
The physical Q² cut uses the unshifted transfer, not q0_table.

| Parameter | MEC support |
| --- | --- |
| `MEC-EM-XSecScale` | Differentiable overall normalization |
| `RFG-NucRemovalE@Pdg=1000060120` | Differentiable external shift, including moving support/knots |
| `alpha`, `electron_mass` | Explicit constants in the contraction/kinematics |
| `EM-Q2-min` | Differentiable bin boundary control; point derivative zero away from the cut |
| Tensor-internal form factors, densities, kF, binding physics | Unsupported fixed-asset dependencies |
| Fermi-momentum target scaling | Inactive for C12/reference-C12; not evidence of microscopic kF independence |
| `MECScaleAlg`, `QvalueShifterAlg`, pair-ratio and other-target parameters | Unsupported in this version |

Use `require_parameters` before selecting fit parameters. Unknown/unsupported
requests fail explicitly. The kernel exposes the full implemented parameter
set, rather than limiting its API to the original eight-parameter fit.

## Shared implementation and observables

- [mec_c12.py](../../src/genie_diff_scanner/models/mec_c12.py) owns the inclusive channel,
  strict asset identity, normalization, capabilities and energy shift.
- [tensor_em.py](../../src/genie_diff_scanner/models/tensor_em.py) provides the shared native
  EM contraction, finite-mass kinematics, physical support and status handling.
  [qe_c12.py](../../src/genie_diff_scanner/models/qe_c12.py) retains its public API and separate
  p/n normalization. No MEC assumptions are applied to QE.
- [tensor_bins.py](../../src/genie_diff_scanner/observables/tensor_bins.py) supplies common
  quadrature with model-specific shifts; [mec_bins.py](../../src/genie_diff_scanner/observables/mec_bins.py)
  binds the MEC density and single channel.

The shared prediction's `channels` property is the preferred MEC accessor;
`species` remains an alias for QE API compatibility. For MEC its length is one,
not two nucleon species. `total` sums only the provided component's channels;
it is **not** a full G21 inclusive total.

Point units are nb/(GeV unit cosine), per nucleus. Bin integrals over Eprime and
cos(theta) are in nb. Divide an integral by ΔEprime·Δcos(theta)·2π for its mean
in nb/(GeV sr). No additional nuclear folding, detector response, acceptance or
radiative correction is applied.

The native Wxx/2 convention and different outer-guard versus contraction
momentum prescriptions are retained as documented in [QE_C12.md](QE_C12.md).
Invalid input, physical zero, nonsmooth boundaries and failed refinement remain
distinct. The high-level Jacobian wrappers reject nonsmooth/invalid predictions;
checked bin integration also rejects nonconverged Jacobians.

### Additional outer-interval splitting

The first support-edge test had a converged value but a poorly converged
removal-energy derivative. Raising quadrature order alone was insufficient at
the requested gradient tolerance. The integrator now also splits Eprime where:

- finite-mass tensor q3 knots cross either angular-bin edge;
- native guard-q3 support boundaries cross those edges;
- the physical Q² cut intersects tensor knots, guard support or angular edges.

These intersections use differentiable analytic roots. Negative discriminants
are masked safely; roots outside the bin are clipped to empty subdivisions.
Parameter-dependent q0 knots and support endpoints still move with Delta_Q.
No physics boundary is smoothed and no normalization/shift is detached.

The native reference uses an independent NumPy polynomial-root construction
of the integration intervals, then evaluates GENIE at its own quadrature nodes.
An analytic test with constant responses independently verifies the moving
removal-energy boundary term, including an angular-support crossing. The added
splits improve QE integration too; its native point/bin regression was rerun.
These are resolved tensor-domain boundaries, not an implicit solver for the
future multidimensional RES/DIS nuclear fold.

## Validation and evidence

The [MEC audit](../../audit/mec-c12-2026-10-29/summary.json) contains 280 native
point evaluations, three bins and native finite differences. The
[QE regression](../../audit/qe-after-mec-2026-10-29/summary.json) repeats the prior
280-point/three-bin comparison using the shared implementation. Reference
identities, external data hashes, source/config/library hashes and per-batch
receipts are saved with each audit.

MEC point tests cover five beam energies from 0.3 to 3 GeV, nominal and changed
normalization/removal energy, angular/transfer coverage, physical zeros and
smooth-point finite differences. The 280 inclusive values include 156 physical
zeros. Maximum absolute discrepancy is 1.17e-10 nb/(GeV unit cosine); maximum
relative discrepancy for nonzero points is 2.18e-13.

The three finite bins cover an active Q² cut, the MEC spectrum and nonzero
shifted tensor support. JAX orders 4/8/16 are checked for values **and** all
exposed parameter Jacobians. Native centered differences at two step sizes
validate the removal-energy derivative in every bin and the active Q²-boundary
derivative. No gradient check relies solely on finite differences of the JAX
forward function. Synthetic tests also check alpha/mass derivatives against an
independent scalar expression.

| Bin | Native integral (nb) | JAX dσ/dEb_C12 (nb/GeV) |
| --- | ---: | ---: |
| Active Q² cut | 460.214018353159 | 5460.2942856 |
| MEC spectrum | 367.137248719252 | -694.6817670 |
| Shifted support edge | 3.56777648090510 | -172.3302571 |

The largest relative bin-value discrepancy is below 2.3e-14. Native removal-energy
finite differences converge toward these derivatives; the finer step agrees
within 4.4e-6 relative across these bins. The cut-bin integration endpoints
coincide with interpolation knots at the nominal shift, so higher derivative
smoothness and quadratic finite-difference convergence are not assumed.

The suite has **46 tests**, including the original QE and moving-boundary tests.
New tests verify one-channel normalization, nonzero removal-energy dependence,
unshifted physical Q² cuts, strict assets, capability failures, moved support,
convergence rejection, nonsmooth boundaries and analytic boundary terms.
The standalone MEC example succeeds. No speedup, experimental agreement,
general-target validation or full G21 fit is claimed.

For reference replay:

```bash
source /Users/pbarham/opt/genie-dev/setup_m5.sh
python3 scripts/build_reference.py
python3 scripts/build_mec_reference.py
unset GXMLPATH GENIE_REWEIGHT GENIE_PDG_TABLE
.venv/bin/python scripts/validate_mec_c12.py --output out/NEW-mec-validation
.venv/bin/python scripts/check_qe_receipt.py out/NEW-mec-validation/summary.json
# The receipt checker is shared despite its historical QE name.
```

Use `--resume` for matching saved batches. `--reuse-native-from` additionally
requires matching reference binary/config/library/asset identities and exact
per-batch input/output hashes; it cannot reuse changed quadrature samples.
Long batches log progress and retain partial files for inspection. The compact
committed audits omit large input grids and external tensor payloads. Rejected
exploratory snapshots remain under `out/`; only the linked accepted audits
support these validation claims.

Scale-aware gradient checks allow a 1e-9 absolute floor for roundoff-level
cancellation of inactive-cut derivatives after moving interval subdivisions.
Nonzero derivatives retain their relative convergence requirements; numerical
acceptance budgets are not physics uncertainties.

## Attribution and next component

MEC-specific conventions were inspected in GENIE's `SuSAv2MECPXSec.cxx`
(`XSec`, `Qvalue`, `LoadConfig`, `PairRatio`) and the active model registries.
The code credits the GENIE Collaboration and the additional EM shift to Steven
Gardiner's July 2020 change. Shared tensor/contraction references and external
code/data distribution limitations are recorded in QE_C12.md. No upstream
implementation or response-table payload is copied into this repository.

RES is the next component: EM helicity/FKR kernels, resonance line shapes and
sums, then DIS structure functions/multiplicity suppression and their shared
Wcut, followed by physical nuclear folding. Their implementation and checks
remain necessary; the current library supplies C12 QE and MEC only. The
underlying parameterized tensor calculation remains in the full project scope.
