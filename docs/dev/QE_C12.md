# First physical component: G21 C12 electron QE

Implemented and validated locally on 2026-10-29. The production calculation is
Python/JAX with explicit external tensor files. It does not import, launch or
link GENIE or ROOT. The reference adapter alone uses the existing GENIE build.
This is the carbon-12 SuSAv2 QE component, not the full G21 inclusive prediction.

Subsequent [MEC work](MEC_C12.md) extracted the shared contraction and bin engine,
added outer angular/support intersection splits, and reran the native QE
regression. The original receipts below remain historical evidence for this
first QE implementation; the MEC report links the current regression receipts.

## Run the standalone calculation

```bash
uv sync --locked --extra test
.venv/bin/python -m pytest -q
.venv/bin/python examples/components/qe_c12.py \
  --tensor-dir /Users/pbarham/opt/genie-dev/data/evgen/hadron_tensors/crpa_susav2 \
  --asset-policy g21_verified_zero_tail
```

Only these two input files are needed at runtime; they may live outside a GENIE
installation. No environment variable is consulted by the production package:

- `SuSAv2_1000060120_QE_EM_proton.dat`
- `SuSAv2_1000060120_QE_EM_neutron.dat`

The example prints separate proton/neutron point values, parameter Jacobians,
finite-bin integrals, bin means and acceptance status. Its additional Q² cut is
0.03 GeV², explicitly selected to exercise a moving boundary. The default model
parameter is the audited G21 local cut of 0.02 GeV². No student fit inputs or
priors have been assumed.

### A verified input-file defect, with explicit compatibility policy

Both local files declare 401×401 entries but contain 400×401. The native reader
keeps its last successful five values when extraction fails; those values are
zero in these exact files. Thus its missing final q0 row becomes zero.

`read_tensor` defaults to **strict** and rejects these truncated files. The named
`g21_verified_zero_tail` option reproduces that result only for the two audited
SHA256 hashes, the exact dimensions/missing-row count, and a zero final entry.
`load_c12` also checks the species hashes in order for this policy. Other damaged
files fail; corrected upstream files need a new asset review. Input files are
never modified. Metadata records 401 compatibility zero rows (q3 entries) per
asset; no tensor payload is committed here. This preserves native behavior
without declaring the file defect a general physical boundary condition.

## Physics and parameter contract

Modules:

- [tensors.py](../../src/genie_diff_scanner/assets/tensors.py): strict regular/nonuniform table
  parsing, provenance and native bilinear interpolation.
- [qe_c12.py](../../src/genie_diff_scanner/models/qe_c12.py): electron kinematics, support,
  Rosenbluth contraction, C12 species factors and parameter capabilities.
- [qe_bins.py](../../src/genie_diff_scanner/observables/qe_bins.py): rectangular Eprime/cosine
  integration, boundary motion and value/Jacobian refinement checks.

Only probe 11, target 1000060120 and pure SuSAv2 nuclear QE are supported.
Other targets/probes and optional Q-value shifters fail explicitly at the
model/parameter contract. No additional nuclear Fermi folding is applied.

| Input | Implemented meaning | Differentiation status |
| --- | --- | --- |
| `QEL-EM-XSecScale` / `scale` | Overall QE factor | Supported, native perturbation checked |
| `RFG-NucRemovalE@Pdg=1000060120` / `carbon_removal_energy` | Same target and reference-tensor removal energy | Explicit shared identity; cancels exactly for C12, native perturbation checked |
| `alpha` | EM coupling outside the fixed tensor | Explicit constant, analytic quadratic scaling checked |
| `electron_mass` | Lepton kinematics outside the fixed tensor | Explicit constant, numerical derivative checked |
| `EM-Q2-min` / `q2_min` | Analysis/model support boundary | Point derivative zero away from cut; bin derivative includes boundary contribution |
| Beam E, Eprime, cosine | Observable coordinates | JAX differentiable away from knots; native finite differences checked |
| Tensor-internal form factors, removal energy, densities, kF | Inputs embedded in supplied response calculation | Unsupported; no fabricated zero derivatives |
| Fermi-momentum target scaling | Not executed for C12/reference-C12 | Inactive in this branch; does not make tensor-internal kF tunable |
| Other G21 channels/parameters | Outside this component | Unsupported, not silently ignored by fit-parameter validation |

Use `require_parameters` with canonical names before constructing a fit. It
rejects unknown and unsupported requested dependencies. The shared removal-energy
cancellation is about GENIE's external shift prescription, not independence of
microscopic nuclear physics from binding energy.

The compatibility version retains:

- q0-major/q3-minor table order and clamped bilinear interpolation, choosing the
  lower cell at a knot as native `lower_bound` does;
- physical support checks before interpolation, rather than extrapolating a
  nonzero cross section outside the table;
- native outer support/Q² checks using incident momentum E, while tensor
  contraction uses sqrt(E²-m²). The difference is small but preserved;
- the EM transverse `Wxx/2` convention and separate C12 proton/neutron factors
  Z/2=N/2=3; summing species then gives the per-nucleus QE contribution;
- native alpha, PDG electron mass and GeV⁻²-to-nb conversion, exported and
  checked against the reference adapter.

Point output is **nb/(GeV unit cosine)**, species order proton, neutron.
Divide by 2π for nb/(GeV sr), then by 1000 for microbarn/(GeV sr).
Finite-bin output integrates dEprime dcos(theta), in nb. A bin mean per sr is
that integral divided by ΔEprime·Δcos(theta)·2π. No central-angle substitution,
acceptance weighting or detector/radiative correction is made.

## Bin integration and derivative behavior

Outer energy intervals split at every q0 interpolation knot and the support
endpoints. At each energy node the allowed cosine interval is solved directly
from the physical Q² cut, guard-q3 support and requested angular bin. Inner
intervals split at finite-mass q3 interpolation knots. Both sets of intervals
map fixed Gauss nodes into parameter-dependent endpoints. This retains the
boundary derivative instead of autodifferentiating a fixed-node mask.

Order is per cell interval, not for the whole bin. Values and all exposed
parameter Jacobians must converge separately. `checked_bin` compares two orders
and returns `NONCONVERGED` with NaN Jacobians on failure. It is an error
diagnostic, not a rigorous bound. Set absolute budgets appropriate to the
observable: the default budget is too loose for very tiny edge contributions.
The saved audit additionally passes scale-aware checks via
`scripts/check_qe_receipt.py`.

Point gradients at table knots/cuts are rejected as `NONSMOOTH`, including
16-epsilon proximity to avoid treating decimal roundoff as a defined derivative.
This only changes diagnostics, not physics values. Bin support/cut corner
collisions are conservatively marked `NONSMOOTH`. Invalid input returns NaN
values and derivatives; a valid point/bin outside support returns physical zero.
The low-level `density`/`integrate_bin` functions expose status; callers must use
it. Direct autodiff while ignoring status does not establish differentiability.

This resolves the explicit C12 support boundaries. It is not yet an implicit
root solver for the multidimensional RES/DIS nuclear fold.

## Validation results

The [saved summary](../../audit/qe-c12-2026-10-29/summary.json) and
[identity](../../audit/qe-c12-2026-10-29/identity.json) record source, adapter, config,
library and asset hashes. Production outputs were compared to direct native
`SuSAv2QELPXSec/SuSAv2`, with process checks retained, using the provisional
G21_11a_00_000 configuration. The native legacy Q² cut remains 0.02 GeV².

- **280 points**, spanning E=0.3, 0.56, 1.161, 2.222 and 3 GeV, multiple outgoing
  energies/angles, nominal and changed scale/removal energy, plus derivative
  probes. Among the 560 species values, 292 are physical zeros.
- Maximum absolute point discrepancy: **3.73e-9 nb/(GeV unit cosine)**;
  maximum relative discrepancy on nonzero entries: **7.55e-14**.
- Native centered finite differences at two step sizes agree with JAX for E,
  Eprime, cosine, normalization and shared removal energy at a smooth point.
  An initial test at a table knot was rejected; a separate nonsmoothness test
  now covers that case rather than assigning a two-sided gradient.
- **Three finite bins**, each species separately, with JAX orders 4/8/16 and
  independent NumPy-generated order-12 quadrature evaluated by native GENIE.
  No native cross-section values are used in the production calculation.

| Bin | Native proton integral (nb) | Native neutron integral (nb) | Max relative JAX/native discrepancy |
| --- | ---: | ---: | ---: |
| Active Q² cut | 833.03936492 | 74.85571770 | 2.69e-10 |
| QE peak | 873.58827892 | 191.48138242 | 8.65e-12 |
| q3 support edge | 4.19984688e-7 | 1.79717730e-7 | 4.29e-11 |

For the cut bin, dσ_bin/d(Q²_min) is **[-17142.6875069, -1554.5761403]**
nb/GeV². Order-16 native bin integrals at cut±h, for h=1e-5 and 3e-6 GeV²,
confirm this boundary derivative. These are additional observable cuts around
0.03, above the unchanged native 0.02 floor; they do not claim a new GENIE runtime
cut configuration. Peak/support bins have zero derivative with respect to the
inactive cut, as expected.

**38 repository tests pass**: existing boundary tests plus tensor format/errors,
nonuniform interpolation, independent scalar contraction, parameter derivatives,
physical zeros versus invalid input, explicit capability failures, knot/corner
status, analytic boundary-flux checks, convergence rejection and JIT/vmap.
Tests use synthetic tables; the separately recorded native audit uses the actual
external assets. The standalone example also completed with status OK.

No speedup, optimizer behavior, experimental agreement or general-target physics
accuracy is inferred from these checks. The edge bin is tiny and validates
support handling, not broad phenomenological coverage near that edge.

## Reproduce the native audit

```bash
source /Users/pbarham/opt/genie-dev/setup_m5.sh
python3 scripts/build_reference.py
python3 scripts/build_qe_reference.py
unset GXMLPATH GENIE_REWEIGHT GENIE_PDG_TABLE
.venv/bin/python scripts/validate_qe_c12.py --output out/NEW-qe-validation
.venv/bin/python scripts/check_qe_receipt.py out/NEW-qe-validation/summary.json
# Matching completed cases can be resumed:
.venv/bin/python scripts/validate_qe_c12.py --output out/NEW-qe-validation --resume
```

Each native batch has a receipt, progress logging and preserved partial output.
The final local run is `out/qe-validation-v4`; matching native cases from v2 were
reused after checking binary/config/library/asset and point-input identities.
The compact accepted audit copies JSON results/receipts, not large quadrature
input text or external grids. Receipts retain the original execution paths.
New output directories regenerate those inputs from the script. An incomplete
batch is preserved and rejected for inspection, not silently treated as complete.

## Attribution and remaining scope

This is an independent JAX expression of the inspected conventions in GENIE's
`SuSAv2QELPXSec.cxx`, `TabulatedLabFrameHadronTensor.cxx`,
`BLI2DNonUnifObjectGrid.h`, `MECUtils.cxx`, Constants/Units and PDG catalogue.
Those sources identify the GENIE Collaboration and, for tensor interpolation,
Steven Gardiner. Exact source hashes are in the audit. No upstream source or
response-grid payload is redistributed. The linked GENIE copyright site could
not be retrieved during this task and this checkout has no top-level license;
external-code/data distribution terms remain unresolved before publication.

C12 MEC has subsequently been implemented and validated; see MEC_C12.md. Extend target mapping only with its own parameter/cancellation tests.
The full parameter catalogue, microscopic tensor/PDF dependence, RES/DIS kernels
and nuclear folds, student data contract and full fit remain open.
