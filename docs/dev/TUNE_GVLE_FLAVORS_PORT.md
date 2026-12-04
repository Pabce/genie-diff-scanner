# Bounded GVLE free-H flavor expansion

The new `genie_diff_scanner.models.tune_gvle_flavors` recipe enumerates signed probes
±12, ±14 and ±16 for GVLE18_01a_00_000, Default, H1 ion1000010010,
at 0.005, 0.02 and 0.08 GeV. Units are GeV^-2 per H1, component-first.
Only probes +12, -12, +14 and +16 can have qualified inclusive totals.
The original accepted anti-nue implementation and evidence are preserved.

The actual driver enumerates only NuElectron for positive flavors, with mixed
current for +12 and NC for +14/+16. IBD is structurally absent there, and
only the NuElectron WeinbergAngle consumer coordinate is accepted.
For -12 the existing seven-coordinate IBD+NuElectron recipe is imported.

For -14 and -16 the native IBD interaction enumerator emits a proton IBD root,
but its selected Strumia–Vissani model rejects the process. Native Integral
returns zero on that rejection and GEVGDriver sums this with electron scattering.
This is recorded as native invalid domain, not a validated physical zero.
The new pure API preserves the required IBD row with UNSUPPORTED status and
NaN value and unsupported derivative status; no derivative is accepted. the electron row remains inspectable, but the inclusive
total is NaN. IBD controls are unsupported in these profiles and are excluded
from the accepted parameter dictionary. No derivative of rejected IBD is claimed.

The native oracle exports actual interaction roots, generator identities,
algorithm-instance edges and consumer XML. Strict initial probe failures for
-14/-16 are preserved under the campaign's `probes/` directory. Identity-locked
diagnostics separately record their native rejected-zero behavior. A=1 excludes
CEvNS structurally. No native source/configuration is changed or events generated.

The four valid profiles retain the previous value/refinement/Jacobian/finite-difference gates, including two native step sizes per active coordinate.
Every perturbation checks the graph and complete consumer registry readbacks.
SV CKM-Vud and NuElectron FermiConstant are tested as inactive inherited XML
entries through two independent native perturbations; their formulas instead
read CabibboAngle and compiled kGF respectively. Numerical/discrete controls
remain dispositions. Every accepted profile executes isolated eager/JIT/JVP/full
VJP workers with `-I`, stripped native environments and actual process/image/read
audits. The heavy lock, 25-second health updates and identity-checked native,
nominal and isolated-worker resume checkpoints apply throughout.

After sourcing `/Users/pbarham/opt/genie-dev/setup_m5.sh` and unsetting GXMLPATH,
GENIE_REWEIGHT and GENIE_PDG_TABLE:

```sh
.venv/bin/python scripts/build_tune_gvle_flavors_reference.py
.venv/bin/python -m pytest tests/test_tune_gvle_flavors.py -q
.venv/bin/python scripts/validate_tune_gvle_flavors.py --output audit/full-port-execution-2026-10-31/tune-gvle-flavors/validation-v1
```

Source review and campaign evidence are separate steps. This tranche does not
qualify other energies/targets/lists or claim complete GVLE tune closure.

The saved campaign completed successfully with 54 native vectors for the four
supported profiles, plus two identity-locked rejected-profile diagnostics.
Twenty two-step native finite-difference checks, ten inactive-control
perturbations and sixteen isolated operator executions passed. Maximum native
relative discrepancy is 3.42e-16; value refinement is 2.44e-16 and Jacobian
refinement divided by nominal output is 8.55e-16. The largest native FD derivative
difference divided by nominal output is 9.91e-9, below the unchanged 3e-6 gate.
All source/runtime/consumer-XML and final receipt identities passed checks.
The per-profile summaries retain `passed_pending_independent_review`; independent
saved-results review is required before accepting the four valid profiles.
There are exactly four supported inclusive-total profiles and two native invalid-domain profiles in this tranche; six-flavor inclusive-total closure remains open.

The [independent saved-results review](../../audit/gvle-flavors-tranche-2026-11-02/supported-results-review.json) recomputed every finite difference from saved native vectors and verified all identity, registry and standalone receipts. The [acceptance record](../../audit/gvle-flavors-tranche-2026-11-02/profile-acceptance.json) closes the four supported profiles while preserving the two invalid-domain dispositions. Seven targeted tests, including the original antineutrino recipe, pass. Historical campaign summaries retain their original pending-review label; this separate acceptance closes review.
