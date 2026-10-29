# diff-xsec

A standalone differentiable framework for inclusive lepton–nucleus cross
sections, starting with G21 electron scattering and its QE, MEC, RES and DIS
contributions. The intended numerical backend is JAX with double precision.

The architecture must expose every continuous parameter of each implemented
model. A fit chooses a subset; that subset must never define the physics API.
Discrete model choices and numerical settings are separate from physics
parameters. Dependence hidden inside external response tables is an explicit
implementation obligation, not an automatically supported gradient.

**Status, 2026-10-29:** standalone JAX/x64 C12 SuSAv2 electron QE **and MEC**
are implemented, including parameter derivatives and finite-bin integration.
Each component has 280-point/three-bin native GENIE checks; 46 tests pass.
MEC includes the external removal-energy shape derivative and moving support.
The QE assets need an explicit known-tail compatibility policy; the MEC asset
loads strictly. RES/DIS, broader target coverage, microscopic tensor-parameter
variation and fitting remain open. No GitHub remote is configured.

## Start here

- [C12 MEC implementation and validation](docs/MEC_C12.md): inclusive normalization,
  active removal-energy shift, boundary derivatives and QE regression.

- [C12 QE implementation and validation](docs/QE_C12.md): standalone example,
  parameter scope, table defect policy, units and native comparisons.

- [Runtime export and boundary results](docs/RUNTIME_AND_BOUNDARIES.md): commands,
  resolved model graph, cut-source discovery, derivative tests and remaining gates.

- [G21 dependency audit](docs/G21_DEPENDENCY_AUDIT.md): verified source findings,
  parameter families, external data, and unresolved runtime questions.
- [Implementation plan](docs/IMPLEMENTATION_PLAN.md): architecture, milestones,
  acceptance gates and the first executable task.
- [Validation contract](docs/VALIDATION.md): values, derivatives, numerical
  convergence, experimental observables and fitting tests.
- [Project context](docs/PROJECT_CONTEXT.md): agreed scope and handoff state.
- [Evidence snapshot](audit/local-g21-2026-10-29/manifest.json): source identities,
  SHA256 hashes and bounded data-asset inventory.

The first fitting benchmark uses these parameters, supplied by the user:
`DIS-EM-XSecScale`, `NRB-EM-XSecScale`, `RES-EM-XSecScale`, `RES-Mv`,
`RES-Omega`, `Wcut`, `QEL-EM-XSecScale`, `MEC-EM-XSecScale`.
The student's partial best-fit values and quoted percentages are not adopted
as reference results or priors.

## Run the physical MEC example

```bash
uv sync --locked --extra test
.venv/bin/python examples/mec_c12.py --tensor-dir /path/to/external/tensors
```

This requires only the audited inclusive `SuSAv2_1000060120_MEC_EM.dat` file.
No pn/pp contribution is added to it.

## Run the physical QE example

```bash
uv sync --locked --extra test
.venv/bin/python examples/qe_c12.py \
  --tensor-dir /path/to/external/tensors \
  --asset-policy g21_verified_zero_tail
```

The two named C12 QE tensor files are external inputs, not redistributed here.
Strict loading is the default; the explicit policy accepts only the exact audited
files. See the C12 QE report before using other assets or domains.

## Run the numerical prototype

```bash
uv sync --locked --extra test
.venv/bin/python -m pytest -q
.venv/bin/python scripts/run_boundary_prototype.py --output out/boundary-receipt.json
```

The standalone prototype does not load GENIE or ROOT. Enable JAX x64 explicitly
in applications; the example and tests do so. See the runtime report for building
and running the separate development-only GENIE adapter.

## Reproduce the static audit

Only the Python standard library is required for the static audit tool:

```bash
python3 scripts/collect_source_audit.py \
  --genie /Users/pbarham/opt/genie-dev \
  --scanner /Users/pbarham/opt/genie-xsec-scan \
  --output audit/NEW-SNAPSHOT-NAME
```

Pass paths appropriate to the local machine. Existing output directories are
refused. The collector reads the explicit [scope](config/audit-scope.json),
hashes selected files and assets, and records XML declarations and lexical C++
parameter-access candidates. It neither loads GENIE nor resolves its runtime
registries. It does not copy upstream source or response-table payloads.

The scanner remains an independent numerical reference. GENIE and ROOT are
development/reference dependencies; the eventual production library must not
load them. Existing native response/PDF tables may be model inputs with explicit
provenance, which is distinct from fitting an emulator of scanner outputs.
Distribution permissions and upstream attribution must be settled before
redistributing external code or data; no project license has been selected yet.
