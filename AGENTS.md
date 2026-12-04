# Working on genie-diff-scanner

Read README.md, docs/dev/PROJECT_CONTEXT.md, docs/dev/G21_DEPENDENCY_AUDIT.md and
docs/dev/IMPLEMENTATION_PLAN.md before implementing physics. Keep those and
docs/VALIDATION.md consistent when scientific behavior or scope changes.

## Scope and ownership

- This is an independent differentiable inclusive-cross-section library.
  The programme now covers all inclusive models/tunes in a pinned GENIE
  inventory; see docs/FULL_GENIE_PORT_PLAN.md. G21 electron scattering remains
  the regression benchmark. No intermediate surrogate acceleration project.
- Expose all continuous parameters of implemented models; fitted subsets belong
  in fit specifications. Preserve explicit dependence of derived quantities,
  quadrature boundaries, nuclear measures, normalizations and tables.
- Phase one now targets XML-configurable GENIE controls. Catalogue extraction
  must work across tunes/process lists. Internal-only constants and microscopic
  tensor/PDF-production knobs are phase two; retain their low-level inputs but
  do not prioritize implementing them over remaining XML controls. Optional
  GetParamDef reads are XML-configurable even when omitted from baseline XML.
- Do not equate a registry occurrence, lexical read, or declarative graph edge
  with runtime activity. Keep consumer identities, inheritance, XML precedence,
  numerical/discrete controls, unresolved configurations and provenance explicit.
- Discrete choices, numerical controls, inactive parameters, unsupported
  dependencies and table-internal physics must be distinguished. Never turn an
  unsupported dependency into an apparently valid zero gradient.
- /Users/pbarham/opt/genie-dev is the local implementation reference;
  /Users/pbarham/opt/genie-xsec-scan is the independent scanner reference.
  Do not change either as a side effect of work here. Preserve their existing
  work, including unrelated GENIE/MAID changes.
- Local static audit evidence is not the student's resolved runtime. Record the
  tune, GENIE commit, parameter overrides and command with each comparison.
  Library and input-data hashes are for results that are published or shared.

## Delivery order and validation budget

Decision 2026-11-30, replacing the family-by-family heading closures. This
section wins where older documents disagree.

- The unit of work is a tune, end to end. A tune is done when every channel in
  its generator list evaluates with gradients for the standard probes and
  targets and passes the four checks in docs/VALIDATION.md. Track this in the
  tune-by-channel grid in docs/TUNE_STATUS.md, each cell pass, fail or
  unsupported. Do not report progress in any other unit.
- Tunes that differ only in `HadronTransp-Model` share one implementation and
  one validation. Mainstream neutrino and electron tunes come first. GVLE, GHE,
  GDM, GDNu and EX00 are deferred until those work, not dropped.
- Per channel, run four cheap checks: kernel values against native GENIE at
  random points for nominal and a few perturbed parameter vectors; integrals by
  this library's own coarse-versus-fine convergence; derivatives by autodiff
  against this library's own finite differences; totals against a GENIE spline
  or the scanner. Default tolerances are in docs/VALIDATION.md.
- A validation step that needs more than about an hour of wall-clock compute is
  the wrong step. Replace it with a cheaper one and say so; do not parallelize
  it across machines.
- Do not rebuild native integrals node by node, take native finite differences
  of integrated rates, or chase agreement tighter than GENIE's own integrator
  tolerance. Once kernels agree pointwise these add no information.
- No closure contracts, sealed receipts, independent-review signoffs or
  installed-wheel replays for routine work. A check is a test or a short script
  with a small summary file.
- A native GENIE numerical defect gets one line in the status grid. Do not
  reproduce it and do not study it.

## Scientific implementation

- Use pure parameterized numerical kernels. JAX and x64 are the planned first
  backend; verify supported versions when establishing the environment.
- Resolve moving boundaries mathematically. Do not silently smooth cuts, use
  straight-through gradients, freeze parameter-dependent caches, or detach
  normalizations to obtain easy derivatives.
- Preserve species multiplicities, boosts, binding rules, units, support and
  component bookkeeping. Native table interpolation is a model contract until
  an explicit separately validated alternative is introduced.
- Physical zeros, invalid input, missing data and failed quadrature are distinct.
  A total requires every required component to succeed.
- Use the validation contract. Value agreement at nominal parameters alone is
  not gradient validation; kernel agreement at perturbed parameters plus
  autodiff against this library's own finite differences is. Point spectra are
  not finite-bin/solid-angle averages.
- Keep physics compatibility choices and improvements explicitly versioned.
  Do not reproduce sampler defects merely to match biased event samples.

## Work discipline

- Prefer bounded source checks for documentation/audit changes; do not generate
  events or launch expensive runs for this purpose.
- Any job expected to run longer than a few minutes must print periodic
  progress and be resumable. Jobs longer than about an hour need the user's
  agreement first; see the validation budget above.
- The development machine has 48 GB of memory. Run one heavy job at a time, and
  run every JAX, pytest or quadrature job through `scripts/memguard.py`, which
  kills the job above a memory limit and reports its peak. Do not start several
  agents or processes that execute code in parallel; on 2026-11-30 eleven at
  once drove memory use to about 120 GB. Differentiating a whole tune with
  respect to many parameters in one pass is the usual way to run out; go one
  parameter and one channel at a time.
- The repository is read by outside collaborators. README.md, docs/*.md and
  examples/README.md are the user documentation: keep them current with the
  code, short and free of dated status notes. Design notes, port reports and
  dated logs go in docs/dev/. The public entry points are `genie_diff_scanner.tunes`,
  `genie_diff_scanner.observables.lepton`/`neutrino`, `genie_diff_scanner.fit` and
  `genie-diff-scan`, whose options follow genie-xsec-scan's `xsec_scan`.
- Keep validation output small: one summary file per check, committed under
  validation/. Scratch output goes in out/, which is ignored. Do not add to
  audit/: since 2026-12-03 it is a separate git repository checked out at
  audit/ and ignored here (docs/dev/AUDIT_REPOSITORY.md). Library code and the
  tune tests must not read it.
- Check attribution and external-data terms before importing or publishing
  upstream implementations or tables. Current evidence stores hashes/metadata.
- Use the relevant shared skill for any remote or inter-Mac operations. A Codex
  project attachment does not synchronize files. No remote work is needed for
  the initial local audit.

## Comparison plots

- Include a small chi-square/dof box on every data-comparison panel, showing
  chi-square and the denominator as well as their ratio.
- For a joint fit, account for parameters shared between panels. The current
  diagonal-error diagnostic allocates effective dof using the local whitened
  Jacobian projection; label `nu_eff` and state the approximation. Do not
  subtract the full parameter count independently in every panel or label
  chi-square/N as chi-square/dof.
- Report the global fit statistic too. Keep random-error, covariance, prior,
  constraint and convergence assumptions explicit. Missing diagnostics must
  not be replaced with an invented dof count.
