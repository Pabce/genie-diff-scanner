# Independent diffraction cap consumers

This follow-up checks the already implemented `shared_tmax=False` contract
of `diffractive_rein_integrals.integral`. It preserves the previously sealed
shared-cap muon and tau profiles and makes no production-kernel change.

The consumer coordinates are `DFR-Ma`, `DFR-Beta`, `phase::DFR-t-max`, and
`integrator::DFR-t-max`. Native phase-space validation and DFRXSec integration
consume separate registries, even though their nominal XML spelling matches.
The ordinary current-state support uses the smaller cap. At an independent
cap equality the separate partial derivatives need not exist; the existing
kernel marks that equality undefined. An explicitly shared coordinate has a
different mathematical contract.

The new pilot covers E=3 GeV νμ CC on stationary free H1 with cap pairs
(phase,integrator)=(0.30,0.35) and (0.35,0.30) GeV². Both have the same physical
value, 1.5148406720946335e-12 GeV^-2 at the 96×96 reduced rule. The smaller-cap
partial is 2.187638922841215e-12 GeV^-4 and the larger-cap partial is zero.
The 64→96 value refinement is 3.2734e-7 and the largest scaled gradient
refinement is 3.6167e-7. Native Gaussian projection agrees at each rule.

All four coordinates passed two fresh-native FD steps in both profiles
(16 checks; maximum scaled discrepancy 6.3564e-8, unchanged gate 2e-5).
Independent native adaptive totals at two tolerances passed status and
evaluation-cap checks; their largest difference from the fine pure rule is
9.0184e-8. An isolated two-case value/JVP/VJP execution passed with explicit portable inputs and no GENIE/ROOT runtime
environment, imports, loaded images or attempted reference-file access.
This standalone execution is separate from native derivative qualification.

Evidence is under `audit/full-port-execution-2026-10-31/diffractive/`:
`independent-caps-pilot-v1/`, `independent-caps-xml-v1/` (preserved partial
attempt), `independent-caps-xml-v2/` (same native identities, bounded batches),
`standalone-independent-caps-v1/`, and `independent-caps-seal-v1/seal.json`. The first XML worker was stopped only
while waiting without a native child; its completed vectors were reused.
No scientific arithmetic or gate changed during that scheduling adjustment.

This remains the explicit current-state, positive-pion-energy profile. It
does not qualify the default history-dependent native DFRXSec adaptive total,
arbitrary cap pairs or energy/bin derivatives, the negative-energy pion chart,
or a general independent-cap tau integral.
