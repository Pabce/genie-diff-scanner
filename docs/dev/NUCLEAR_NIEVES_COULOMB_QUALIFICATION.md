# Nieves Coulomb fixed-state qualification

This extends the separate value-only package in
[NUCLEAR_NIEVES_COULOMB_PORT.md](NUCLEAR_NIEVES_COULOMB_PORT.md). The production
kernel and native observer are unchanged. It qualifies explicit fixed-state
fixtures, not a nuclear-state average, angular total or full tune.

The XML profile uses RPA=true, Coulomb=true, Pauli=true, the actual empty-target
LocalFGM branch and BBA07/Dipole form factors. Its 36 E=8 GeV,
cos(theta*)=.6 states cover C12, Ar40 and Pb208, all six weak flavors,
UseNuclearModel/OnShell and momentum (.13,-.08,.2) GeV. Thirty are positive;
six are open-support physical zeros. The exact-target C12 relative Qvalue
shift is .08 and the default is .03. VertexGenerator cutoff parameters are
R0=1.4 and CoulombScale=1; radius is 1.3 fm.

All 46 XML coordinates are live: the 42 FF/model controls, R0,
CoulombScale, QvalueShiftDefault and the exact-target C12 override. An
additional radius partial includes the changing initial/final/Pauli Fermi
momenta and density. Each coordinate has two independent native finite-
difference steps; every resolved registry, provider, table/model selector and
ordered Fermi momentum is asserted. The numerical profile uses a converged
projection of the native Coulomb integrand. It is distinct from the native
default vcr integration, whose numerical derivatives are not promoted.

Pure potential rules 128 and 256 refine values and all 47 partials separately.
The native potential also has independent two-rule convergence checks. The
recorded gates remain 3e-11 for value agreement, 3e-6 for scaled native finite
differences and 3e-9 for potential value/gradient refinement. Raw APIs still
return unknown errors and UNQUALIFIED gradients; these receipts certify only
the stated fixtures and do not replace a runtime convergence check.

The value-only domain extension has 27 cases and 294 states. It covers all
six flavors and three targets at the nuclear center, either side of the
potential cutoff, the exact cutoff and radius 20 fm. C12 fixtures approach
both signs of the Coulomb lepton-energy rejection at relative offsets ±1e-4.
OnShell retains Coulomb. The Nieves cutoff mode is exactly independent of R0
on its paired .7/1.4 profiles. The maximum relative native difference is
6.831e-12. Exact clamp and support-topology derivatives remain unqualified.

Evidence under `audit/full-port-execution-2026-10-31/nuclear-nieves/`:

- `coulomb-xml-v2` contains all 47 two-step coordinate checks and 128/256
  refinement. The v1 selection guard incorrectly required all 36 states to be
  positive; it failed before scientific work. Its source/log and the exact
  guard-only repair are preserved under `coulomb-zero-state-guard-v1`.
- `coulomb-domains-v1` contains the 294 additional native values and actual
  cutoff/model selections.
- `coulomb-standalone-v3` checks eager/JIT values and the saved 47-coordinate
  JVP/VJP contractions in six checkpointed isolated groups without native libraries or
  reference reads. The original 36-state whole-graph compilation reached its
  600-second cap; its failure is retained in `coulomb-standalone-v2` and
  `coulomb-standalone-grouping-v1`. The grouping changes no production code.
- `coulomb-qualification-seal-v2/seal.json` is the acceptance record only
  after all of those checks pass. It verifies the unchanged production/native
  sources, request/output receipts, loaded images, complete XML namespace,
  earlier value-only seal and independent source reviews.

Negative native responses from the broader original pilot remain signed and
UNQUALIFIED. Neither this positive/zero fixture selection nor the domain
extension accepts those rows as positive densities. No sampler law, native
Integral, momentum/radial average, general Fermi-table dispatch or ordinary
derivative at a branch collision is promoted.
