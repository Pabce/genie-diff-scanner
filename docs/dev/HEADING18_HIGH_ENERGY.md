# High-energy lepton, photon and anomaly-gamma interfaces

The `heading18-v1` manifests select the complete-chart interfaces. The older
bounded manifests keep their established behavior. The new interfaces bind
explicit source-defined interactions, masses, controls and target counting.
They expose ordinary point, finite-chart and total observables in GeV⁻² and
take beam energy in GeV. Each density is per unit of the native chart axes
listed in its measure. Finite boxes integrate those axes. A flux operator
takes an already integrated child and a declared piecewise-linear flux and
target-number measure.

| Family | Manifest and observables | Owning continuous XML |
| --- | --- | --- |
| GLRES | `compiled-glres-v1.json`. `d2Sigma_dn1dn2`, `dSigma_dn1`, `n1n2_bin`, `support_split_total`, `native_count_cut_total`, `literal_native_density`, `literal_native_n2_integral`. | `Xsec-Wmin` is active for the pion proxy. Charged tags retain it as a represented inactive leaf. |
| HENuEl | `compiled-henuel-v1.json`. Same chart and projections as GLRES, with three CC and four NC generated interactions. | None. |
| PhotonRES | `compiled-photon-res-default-v1.json` and the GHE19 00a/00d and 00c variants. `d2Sigma_dn1dn2`, `n1n2_bin`, `support_split_total`, `native_count_cut_total`, `literal_native_density`. | `Xsec-Wmin` for the pion proxy, `Q2Grid-Min` for chart geometry, `XGrid-Min` for the table cutoff. |
| PhotonCOH | `compiled-photon-coh-v1.json`. `d3Sigma_dn1dn2dn3`, `n1n2n3_bin`, `support_split_total`. A separate literal manifest selects `literal_native_density`. | None. |
| H3 | `compiled-anomaly-gamma-v1.json`. `total` for one explicit hit or `species_sum_total` for the declared nuclear species inventory. | `AMNuGamma-Gw` with its signed fourth-power dependence. |

The reference identity is the pinned GENIE checkout. Four native GHE
configurations construct the HELepton family. H3 constructs in all 86
enumerated tunes. A model's complete chart interface does not establish the
closure of a full tune or qualify the components outside this heading.

## Radiative charged-current and neutral-current charts

Both GLRES and HENuEl use native Glashow scattering identity in the
interaction list. The checked direct adapters also apply the owning factory's source
predicates independently of the generated list. GLRES requires anti-nue CC
with no hit, and preserves the exact positive electron interference tag,
the signed charged tags and all three native pion tags. HENuEl rejects
anti-nue, rejects non-CC nue and rejects CC anti-numu/anti-nutau. Its other
direct probes and currents use the native CC or signed NC expression as
selected by the source. PhotonCOH and PhotonRES do not read the current in
their owning density predicates. The actual generated routes keep the
recorded CC/NC tags and probe gates.

For GLRES, HENuEl and PhotonRES, native FSPrimLepton reads the explicit
exclusive final tag. A zero, unregistered or unresolved native tag has no
defined mass lookup. The checked interfaces pin the common lepton and
pion masses, including massless neutrino tags. Another resolved PDG mass
can be supplied through the discrete `direct_outgoing_mass_GeV` selector.
That declaration does not add a fit coordinate or imply that a supplied
PDG is present in a different native runtime.

The ordinary chart uses n1 in `[-1,1]` and n2 in `[0,1]`.
The deterministic integral includes the positive radiator region, the native
outgoing-neutrino energy constraints, complex-W resolution, the CCV amplitude
roots and the pion W cut. The finite rectangle partitions the fixed n2 edges
where they meet the outgoing-energy limits. The outer q = −t and inner
radiator rules retain explicit spacelike W/Z scale partitions for high-energy
CC or NC exchange. These partitions move with their source-defined chart
and do not remove any interval.

The literal point path reproduces the source's strict comparisons on the
pinned arithmetic. An exact zero-transfer electron fibre can be proportional
to `1/n2` and diverge in the literal fixed-angle integral. The physical
angular measure excludes this isolated direction. Its regular positive-radiator
projection therefore reports zero at the excluded direction and its complete
angular integral remains finite. Empty and selected XML operators carry each
of those statuses.

For a literal bare electron, the original target multiplicity is zero
unless the explicit free-electron bit is present. The physical bare-electron
projection uses one electron. The deterministic `native_count_cut_total`
implements the fresh native count and kinematic-threshold policy, including
loss of the bit when cloning. The actual native `Integral` is a separate
stochastic or adaptive scalar operation with its own runtime evidence.

## Photon tables, poles and coherent support

PhotonRES snapshots the exact parsed bytes of all twelve declared external
structure-function files. The native default data directory is empty in the
reference checkout. The checked loader expects the local, explicitly hashed
SF directory. The files retain native signed interpolation, nonuniform
not-a-knot cubic segments and asymmetric zero-neighbor behavior. The loader
does not distribute the files. A changed SF asset requires a fresh manifest
identity and a fresh compile. The three XML physics inputs remain live and
do not change the externally produced SF data.

The complete PhotonRES integral transforms the chart to x and cancels its
logarithmic Jacobian analytically. Panels retain the table segments, outgoing
mass branch, pion and x cuts, pole and the complex-W variation. An active
one-sided nonzero residue at the nucleon denominator produces
`Status.DIVERGENT`. A removable polynomial zero is divided by the exact
pole factor. Sub-pole finite integrals keep their signed values. The physical
bare-nucleon chart is an explicit per-hit measure. The literal bare-PDG
native route has no retained hit after its interaction copy and is vetoed
before lookup. Divergent required components prevent a checked sum total.
A continuum energy guard also rejects divergence on any open interval of a
required flux child, including an interval between both sets of Gaussian nodes.

The PhotonCOH physical opening is `T + T²/(2M)`, where `T = MW + ml`.
It is distinct from the literal native KPhaseSpace gate. The physical chart
uses positive factorizations of both invariant intervals, both angular
propagator denominators and the near-zero form factor. The rule splits
around coherent screening scales without removing the high-Q² tail. Its
two-rule discrepancy is an empirical numerical refinement diagnostic.
The physical model works without a native runtime or the literal arithmetic
asset. Direct native charged-lepton probes use the source's zero outgoing
mass branch. The generated interaction list retains the neutral-lepton gate.
A native bare target has zero coherent mass and an undefined literal chart.

The literal PhotonCOH diagnostic preserves native rounding of log/exp and
cancellation-sensitive Born amplitudes. It uses an explicitly declared,
hash-verified local arithmetic-only shared object built by
`scripts/build_photon_coherent_literal.py` from the pinned scalar expression
trees. The pinned Apple-clang build links only system libraries. The path is
limited to the declared Darwin arm64 CPU libm identity and is never used by
the physical JAX model, its bins, flux or derivatives. The common literal
operator has an empty XML space. Kinematic differentiation through the
literal arithmetic is unqualified.

## H3 species and frame

H3 is total-only. Native point XSec returns a constant placeholder and
defines no finite differential bin. The checked adapter applies the native
cut at mean nucleon mass divided by two, with equality included. Nuclear
sums include each available p/n species once and apply native multiplicities.
The explicit free-nucleon selection returns one species contribution.

The generated H3 sum uses the native NC list and available p/n species.
The single-hit direct total retains the owning current-independent
formula. An explicit registered NN, NP or PP nuclear hit uses the same
native non-proton N multiplier, or the single-hit measure with the free
bit. Its hit-rest axis identifies the cluster. The native H3 list
contains no dinucleon route.

The source supports hit-rest energy directly or laboratory energy with
stationary or explicit moving hit states. In the moving case the incident
probe travels along +z and the per-hit energy is
`(E_lab E_hit − p_lab p_hit,z)/M_hit`. The source list has no probe veto.
For charged leptons the physical lab transform uses the declared PDG mass.
Both flux compilers insert every source cutoff crossing automatically.
For a massless probe and fixed state the crossing is
`E_cut M_hit/(E_hit−p_hit,z)`. For a massive probe write
`E_lab=m cosh(η)`, `p_lab=m sinh(η)`, and `η>=0`. The source rest energy
becomes `m sqrt(1+p_hit,T²/M_hit²) cosh(η−η_hit)`, where
`η_hit=asinh(p_hit,z/sqrt(M_hit²+p_hit,T²))`. This gives up to two real
crossings in the admitted energy interval. The common flux compilers
also check that a declared lab spectrum starts at or above its probe
mass. User-supplied interior breaks can add further subdivisions.

## Flux energy break contract

Supply `energy_breaks` for known nonsmooth changes within a declared
GLRES/HENuEl or photon flux range. For GLRES/HENuEl this includes a
source mass opening and, for a GLRES pion tag, the active Wmin opening.
For PhotonCOH it includes the physical opening
`T+T²/(2M)` at `T=MW+ml`. For a clipped finite chart bin include
energies where its fixed edges start or stop intersecting the inner
support. PhotonRES energy breaks include chart collapse
`E=Q2Grid-Min/(2m)` and leading changes where the finite n2 edge
`x_edge=(Q2Grid-Min/(2mE))^(1−n2_edge)` meets a fixed x floor, an SF
range/segment boundary, or the active mass/W edge. Use the current
parameter vector to locate XML-dependent breaks. Their partition only
divides an existing integration domain. Gradients retain the live child
XML and the two-rule check on the declared partition. The separate
PhotonRES continuum guard detects an open divergent energy interval
independently of supplied breaks or quadrature samples.

The fine/coarse discrepancies and native adaptive errors are convergence
diagnostics. They do not bound the continuum error. A shared pair of
rules can miss a feature when the declared partitions omit it.

## Native owning evidence and checked operators

The native observer records the actual owning scalar plus a separate,
bitwise-matched replay with ROOT status, estimated error, native reported
call budget, instrumented callbacks and signed/nonfinite samples. Its cache
experiments explicitly demonstrate the clone-bit loss, p/n or electron
multiplicity, cached lookup and changed-XML stale key. Clearing and
reconstructing the cache changes the value to the newly configured one.
The deterministic checked model has no mutable native spline state.

Every represented continuous XML leaf has a declared activity. Full, selected
and empty Jacobians, JVPs and VJPs preserve their dimensionality and value
status. At a cut or table coincidence a selected parameter can lack a
derivative even when the rate is finite. A required component's invalid
value cannot be hidden by a zero cotangent, zero target abundance or a
different selected parameter. Flux and target coordinates are experimental
inputs and do not alter the owning model's parameter registry.

The [heading evidence](../../audit/heading-closure-2-14-18-2026-11-10/heading18-he-photon-anomaly/ACCEPTANCE_MATRIX.md)
lists exact scope, native dispositions and numerical evidence.
