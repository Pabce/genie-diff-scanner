# Ordinary dark DIS: bounded density qualification

The pure QPMDMDIS kernel matches 288 native values across C12 stationary proton
and neutron hits, both dark-probe signs, free-nucleon flags, velocity modes 0/2,
and nominal/chiral couplings. The fixed dark/mediator PDG masses are 0.1/0.3 GeV;
structure-function and PDF floors are independently set to 0.8/0.91 GeV².
The actual selected BY/BYPDF providers and optional-floor readbacks are recorded.

At eight positive-dark E=2/20 GeV chiral states, all 28 owning/SF/PDF XML
controls have two five-point native checks: 112 checks, maximum scaled error
3.204e-11 against the unchanged 3e-5 gate. Maximum nominal value error is
1.025e-14. Five focused tests and two isolated four-state all-28 JVP/VJP proofs
pass. Independent review reconstructs both full raw operator arrays.

The [seal](../../audit/full-port-execution-2026-10-31/dark-dis/density-seal-v1/seal.json)
binds 2,079 identities, 452 native vectors, 2,080 rows and 103 loaded images.
The [independent review](../../audit/full-port-execution-2026-10-31/review-dark-dis/qualified-results-v1/result.json)
reconstructs every native stencil without rerunning the calculation.
Raw values use GeV⁻² per nucleus per dx dy; species counts apply once.

Ordinary structure-function process checks reject anti-dark probes even though
the parent density accepts them. Fixed axial quark couplings give F3=0, and the
selected ordinary charm child is process-vetoed. These zeros are conditional
native behavior: they do not establish DMBY behavior or a charm subtraction for
total integrators that bypass process checks. The inactive-branch guard retains
these zeros without evaluating unused singular PDF arithmetic.

The original missing-readback pilot and incorrect copied build metadata remain
preserved. The repaired build receipt binds the actual checked binary without
recompilation. Source and scientific tolerances were unchanged by that repair.

Physical-mass and arbitrary kinematic derivatives, broad mass ratios, QPM or
DMBY alternatives, nuclear motion, finite integrals, totals and full tune closure
remain unqualified. Raw gradient status remains unqualified outside the explicit
receipt domain. External PDF assets are fixed inputs, not fitted table-production
parameters.
