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

The first task authorized here is creating a separate local repository and
starting the G21 dependency audit and implementation plan. The user will add
the repository directory to the Codex project. No remote hosting or publication
was requested.

## Current state

- Repository: /Users/pbarham/opt/diff-xsec.
- Initial branch: codex/g21-audit.
- Source audit: [local-g21-2026-10-29](../audit/local-g21-2026-10-29/manifest.json).
- Audit is static, bounded and reproducible with a standard-library Python tool.
- Numerical implementation, runtime registry export and performance benchmarks
  have not been started.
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

Follow M1 in [the implementation plan](IMPLEMENTATION_PLAN.md): create a bounded
reference registry/interaction export in tooling owned by this repository;
resolve the proposed G21_11a_00_000 / EM profile against live GENIE; establish
explicit parameter and observable contracts. Then implement the moving-boundary
prototype before committing the RES/DIS fold to a quadrature strategy.
