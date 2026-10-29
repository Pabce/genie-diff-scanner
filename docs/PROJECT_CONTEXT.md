# Project context

Established 2026-10-29, Europe/Zurich.

## User decisions

The user has a student fitting inclusive electron data using numerical
derivatives of genie-xsec-scan. An eight-parameter descent takes hours on her
machine. The requested project is a general standalone differentiable physics
framework, probably JAX, with G21 as its initial application. All continuous
physics parameters must remain in architectural scope, including parameters
outside the initial fit. Intermediate response-surface/emulator acceleration
was explicitly declined.

The repository has been added to the Codex project. The user subsequently
authorized the G21 runtime configuration/parameter dependency export and the
moving-boundary derivative prototype. No remote hosting or publication was requested.

## Current state

- Repository: /Users/pbarham/opt/diff-xsec.
- Initial branch: codex/g21-audit.
- Source audit: [local-g21-2026-10-29](../audit/local-g21-2026-10-29/manifest.json).
- Static audit remains reproducible with a standard-library Python tool.
- Live audit: [runtime-g21-2026-10-29-v3](../audit/runtime-g21-2026-10-29-v3/summary.json),
  30 nodes, 55 interactions, 311 distinct registry keys; eight override response checks pass.
- JAX/x64 single moving-boundary and normalized-bin prototype: 20 tests pass.
  [Results and reproduction](RUNTIME_AND_BOUNDARIES.md). C12 QE implementation followed; no full G21 fit yet.
- Local missing CommonPhaseSpaceCuts.xml required an explicit 0.02 GeV² service
  override, checked against the separate legacy fallback. This is an audit-profile
  choice; the student setup remains unresolved.
- Standalone C12 SuSAv2 QE now has native point/bin comparisons, explicit external
  parameter contracts and derivative checks: [report](QE_C12.md),
  [audit](../audit/qe-c12-2026-10-29/summary.json). 38 tests pass.
- The actual C12 QE tensors are truncated by one q0 row. Strict loading rejects
  them; explicit hash-restricted compatibility reproduces native zero-tail values.
- General-target, RES/DIS folding and performance benchmarks remain open.
- Existing scanner and GENIE trees were read only; their pre-existing edits
  are not part of this repository.

Local reference identities at audit:

| Reference | Commit |
| --- | --- |
| GENIE | b230cbdd6b35bedcd0725cd0962a9ff57d58d695 |
| Scanner | 9c8c71ca9e940fe2d4316f9331ebd9eefbaa7aae |

The manifest records selected-file hashes and source working-tree status.
Neither identity proves what libraries or XML the student uses.

## Inputs still needed for the student's acceptance benchmark

Exact full tune identifier and GENIE build, custom overlays and override method,
scanner invocation and settings, target/kinematic coverage, data and units,
bin/acceptance definitions, covariance, objective, priors and parameter bounds.
The screenshot supplies parameter names and nominal values only; ignore its
partial best fit. These missing inputs do not block the foundation work but do
block a claim that the student's fit has been reproduced.

## Next work

Implement C12 SuSAv2 MEC using the new tensor and bin infrastructure, auditing
its distinct normalization and shifts. Continue reviewing the wider parameter
catalogue, then implement physical RES/DIS kernels and implicit nuclear-support
boundaries. C12 QE is one validated component with fixed native tensors; it does
not close microscopic tensor dependence or the full G21/student fit contract.
