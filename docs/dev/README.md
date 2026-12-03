# Development records

These are the design notes, port reports and validation logs written while the
library was built, from October to December 2026. Each describes one model or
one stage of work as it stood on its date. The current state is in the
documents one level up: [TUNE_STATUS.md](../TUNE_STATUS.md),
[VALIDATION.md](../VALIDATION.md), [SPECTRA.md](../SPECTRA.md) and
[OBSERVABLES.md](../OBSERVABLES.md).

Where to start:

- [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md): why the project exists and the
  decisions that shaped it.
- [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) and
  [FULL_GENIE_PORT_PLAN.md](FULL_GENIE_PORT_PLAN.md): architecture and scope.
- [G21_DEPENDENCY_AUDIT.md](G21_DEPENDENCY_AUDIT.md),
  [XML_PARAMETER_CATALOGUE.md](XML_PARAMETER_CATALOGUE.md): how GENIE's XML
  parameters are found and resolved.
- `*_PORT.md`: one model each, with its GENIE source, the parameters it
  exposes and its comparison with native GENIE.
- [AUDIT_REPOSITORY.md](AUDIT_REPOSITORY.md): the separate repository of
  native-comparison records that many of these documents link to (`../../audit/`).
  Those links resolve only where that repository is checked out.
