# diff-xsec

A standalone differentiable framework for inclusive lepton–nucleus cross
sections, starting with G21 electron scattering and its QE, MEC, RES and DIS
contributions. The intended numerical backend is JAX with double precision.

The architecture must expose every continuous parameter of each implemented
model. A fit chooses a subset; that subset must never define the physics API.
Discrete model choices and numerical settings are separate from physics
parameters. Dependence hidden inside external response tables is an explicit
implementation obligation, not an automatically supported gradient.

**Status, 2026-10-29:** local Git repository initialized; static G21 dependency
audit and implementation/validation plans recorded. No differentiable physics
kernels or fitting engine have been implemented yet. No physics equivalence,
derivative accuracy or performance claim is made. No GitHub remote is configured.

## Start here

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

## Reproduce the static audit

Only the Python standard library is required for this repository's current tool:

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
