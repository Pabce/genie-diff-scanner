# Direct W-outer RES integration

`observables.res_w_c12.RESWFold` is an optional direct quadrature implementation
of C12 RES. It evaluates no response interpolation and needs no physics-table
preparation. It returns the same two-component value/Jacobian convention as
`SparseFold`, with a zero DIS entry. Current-vector parameter validity, native
GENIE compatibility, nonsmooth-point checks and numerical refinement remain
caller responsibilities.

At fixed W, the angular expression has three energy powers, `1`, `1/E*` and
`1/E*²`. The nuclear integral computes their finite-electron-mass angular
moments inside each native 1 MeV momentum bin, using the exact off-shell
support interval. The live native bin probabilities multiply these moments.
The hadronic coefficients, Omega dependence, Breit-Wigner shapes and width
normalizations are then evaluated once per W node and contracted with the
three integrated moments. The native zero-momentum atom is evaluated
separately without smoothing.

W quadrature splits at resonance peaks, physical upper caps, the physical
outer support and nearby native-bin support crossings. The latter isolate a
moving cut between its nearest support features; they improve boundary
derivative accuracy without splitting every W interval at all histogram bins.
`support_stride=1` is the more expensive rule that retains every native-bin
crossing. `support_stride=0` omits those global subdivisions; its local
`boundary_neighbors=1` stencil remains active.

The live upper limit of resonance r is
`U_r=min(Wcut, M_r+Gamma_r*min(nwidth[index_r],nwidth[general]))`.
The derivative uses the Leibniz rule: AD of the volume integrand at fixed W
nodes, plus the unnormalized nuclear/hadronic density evaluated at each live
`U_r` times its full parameter derivative. Width-normalization derivatives are
chained separately. The boundary term is computed directly in the native
momentum bins. Coincident caps share that moment evaluation but retain their
individual resonance coefficients and parameter derivatives.

This explicit volume/boundary split is necessary because dropping a collapsed
sorted interval can otherwise lose its tangent when a moving cap coincides
with an artificial quadrature knot. A deliberately included N2 width=0.4 case
places one cap at the 1.52 GeV peak and exposed this failure during development.
Failed development evidence remains under the versioned output directory.

All 36 reviewed XML fit coordinates remain available. The moving RES geometry
in this scope consists of Wcut and the three width controls; R0 changes the
native probabilities. Future nuclear masses, density-shape parameters or
common constants may move additional support boundaries. The adapter rejects
such unsupported coordinates explicitly: their missing boundary terms cannot
be represented by freezing the quadrature geometry. The standalone low-level
parameter trees are unchanged.

The initial proposed inexpensive rule is
`Rules(momentum=2,w=8,phi=4,normalization=256,support_stride=0,boundary_neighbors=1)`.
It requires independent refinement and full-dataset qualification before use
as the main fit rule. Derivatives here approximate the derivative of the
physical integral. Their finite differences agree only when the numerical
value quadrature is also sufficiently resolved; an underresolved value mesh
can have a noisy derivative even when its point value looks accurate.

The checkpointed `scripts/check_res_w.py` pilot compares three dataset points
at nominal and previous Gauss-Newton endpoint parameters plus moving-cut,
radius and individual width challenges against the legacy angular direct fold
at momentum/W/azimuth orders 3/28/6. It also checks all 36 finite-difference
columns at two vectors per point. The numerical identities, progress and
partial results are retained under `out/direct-round2-res-2026-10-30`.
Timing, final qualification and any promotion decision are recorded in the
matching audit snapshot after the measurements finish.

The [completed component pilot](../../audit/direct-round2-res-2026-10-30/README.md)
passes all 18 point/vector comparisons and 216 finite-difference columns. With
the proposed inexpensive rule, the largest differences from the independent
reference are 0.000111 data sigma in value and 0.0000447 sigma in any scaled
derivative. Nine focused tests pass, including a case with coincident cap and
peak boundaries which requires the fully partitioned value rule for a stable
finite difference.

On the idle local CPU, five warm repetitions at the previous Gauss-Newton
endpoint gave 5.63, 5.79 and 7.69 ms per value-plus-36-gradient point, compared
with 13.13, 13.05 and 13.38 ms for the existing factored p-outer rule. This is a
1.74–2.33x component speedup at those three points. It excludes compilation and
does not establish a whole-fit speedup. These standalone calls construct their
current derived quantities internally; the full fit shares those quantities
across points, so its timing comparison remains necessary. The W4 rule gives only a small extra
timing gain while increasing the maximum measured value error to 0.00391 sigma;
W8 remains the proposed rule. Full-dataset qualification and fit promotion are
separate parent-run validation gates.


The [completed full-fit qualification](DIRECT_OPTIMIZER_ROUND2.md) now validates
this rule on the 250-point benchmark with all 36 controls. At the selected
endpoint and the same tighter DIS rules, fresh full-model AD falls from 5.0083 s
to 3.4794 s. The native endpoint RES difference stays below 0.00853% at the three
check points. The integration route is an explicit option; the general
unsupported-dependency guards and independent refinement requirements remain.
