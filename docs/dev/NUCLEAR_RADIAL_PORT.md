# Joint LocalFGM radial measure

**2026-11-15 correction:** the historical normalized-histogram API below rejects
empty outer histograms. A native sampler witness shows LocalFGM accepts a p=0
state there; blanket generated-law invalidity was incorrect. The separate
`nuclear_measure` accepted-state profile implements that source behavior.
[Heading 5 is reopened](PORT_HEADING_STATUS.md) pending full fold/derivative
qualification. Retained nonempty-profile evidence is unchanged.

This extends the [conditional nuclear measure](GENERAL_NUCLEAR_PORT.md) with the
ordinary nuclear vertex distribution, moving histogram shells, and deterministic
momentum/removal-energy correlations. It is a state measure for use by a nuclear
fold, not a qualified nuclear cross section or a complete P12/tune implementation.
The native reference remains GENIE `b230cbdd6b35bedcd0725cd0962a9ff57d58d695`.
The [owning LocalFGM NewQELXSec fold](../../audit/heading-closure-3-4-5-2026-11-12/heading05-localfgm/REPORT.md)
uses this shell geometry with its explicit native vertex rejection envelope,
conditional MB replacement, and continuous radial-boundary operator.

## Measure and interfaces

`models.nuclear_radial` provides `radial_rule`, `conditional_rule`,
`joint_statistics`, and `checked_statistics`. The continuous inputs are
`LocalParameters(pmax, cutoff, src_fraction)` and
`RadialParameters(r0, removal)`. The removal input is the resolved offset from
the native first-isotope-by-Z map or signed Wapstra fallback.
`nuclear_general.resolve_removal_energy` retains that lookup rule. Hardcoded
nuclear density coefficients, masses and hbarc remain explicit low-level inputs
or services, without being mislabeled XML controls.

For ordinary nuclear processes, `VertexGenerator.cxx:99–222` selects one of:

- `VtxGenerationMethod=0`: normalized `r² dr` on `[0, R0 A^(1/3)]`;
- any other method: normalized `r² Density(r,A) dr` on `[0, 3 R0 A^(1/3)]`.

Both angular distributions are isotropic. Coherent and leptonic surface vertices
are a different native branch and are explicitly outside this API. Species
multiplicities belong to the consuming interaction; each conditional measure
here has unit mass.

`LocalFGM.cxx:55–166` samples a histogram at the selected radius. When
`LFG-ForcePositiveErmv` is enabled, it retries momentum at that same radius.
Consequently positive-removal acceptance is divided out separately at every
radius. It never reweights the radial distribution. The momentum-dependent
removal energy is `sqrt(m²+kF(r)²) + offset - sqrt(m²+p²)`; the constant branch
uses the resolved offset. The accepted cap and every clipped bin width remain
inside differentiation. The radial-moment interface covers constant,
signed and force-positive removal. The owning QE fold adds the native
saturated replacement conditional on momentum.

Histogram masses, uniform sampling inside their bins, and the floating-point
last-fill classification are inherited unchanged from `nuclear_general`.
Empty native histograms are invalid. `joint_statistics` reports their integrated
radial probability, returns NaN accepted values, and retains explicitly labeled
partial diagnostics. It neither renormalizes the remaining radial measure nor
introduces a zero-momentum atom. This distinction matters for tail-free profiles
whose outer density gives kF below the first nonzero native fill.

The seven reported moments are normalization, p, p², r², removal, p²·removal, and
r²·p². `conditional_rule` also exposes momentum, removal and normalized weights
for downstream integrands. Uniform-bin moments are integrated analytically;
radial integration is numerical. Raw fixed-rule error fields are NaN.
`checked_statistics` compares two different rule orders and rejects failed
refinement. Differences are numerical diagnostics, not rigorous error bounds.

## Moving boundaries and derivative domain

Every `kF(r)=native fill momentum` crossing is included in the radial partition.
The modified harmonic oscillator density can have a central depression; both
inner and outer roots are retained. Their derivatives follow the implicit root
equation. Woods–Saxon roots have a direct inverse. Positive-removal bin-clipping
crossings add further moving shells. Normalization, shell endpoints and widths
all remain live in AD.
The owning clipped density fold adds the endpoints of the radial band where
the recoil energy changes between the final-nucleon Pauli energy and the
on-shell initial-nucleon energy. The endpoints use the final species and
Pauli hbarc convention. The unnormalized native vertex weight is unchanged.

`derivative_domain` rejects unknown controls, invalid native topology, integer
histogram bin-count boundaries, cutoff/fill coincidences, active radial endpoint
coincidences, and unqualified SRC endpoints. When the final native fill can carry
mass, pmax derivatives remain unavailable because its membership can change due
to floating-point rounding inside an integer-bin-count cell. Values still
preserve that native membership. This is the existing conditional-measure
contract, not a smoothed approximation.

XML coordinates covered by the radial API are `LFG-MomentumMax`,
`LFG-MomentumCutOff`, `SRC-Fraction`, the resolved `RFG-NucRemovalE@Pdg=...`, and
`NUCL-R0`. Momentum-dependent removal, positive conditioning, and vertex method
are discrete choices. MB controls are exposed by the owning QE interface.
Controls selecting an unused removal-map entry are inactive in that target
profile; native lookup precedes construction of the continuous parameter tree.

## Independent native projection

`reference/nuclear_radial.cxx` calls the linked `LocalFGM::ProbDistro` method.
Its development-only header shim changes that declaration's access specifier
without changing the native source, class layout, virtual table, symbols or
loaded library. Prerequisite headers are included before the shim. Twelve
public `Prob` checks in every native result verify identical bin masses.

The reference obtains histogram contents from GENIE, locates shell crossings
numerically through native `LocalFermiMomentum`, and finds the positive-removal
cap by bisection of the source-matched removal expression. It uses independent
C++ Gauss quadrature inside momentum bins, rather than the JAX analytic moment
primitives. Each native process configures a fresh LocalFGM and VertexGenerator;
GXMLPATH is unset before BuildTune. XML files, source and headers, build command,
binary, PDG catalogue and observed loaded libraries are recorded and hashed.

The validator uses a shared exclusive resource lock and atomic per-process
receipts. Reuse requires matching native identities, exact inputs and output
hashes; changed JAX code is always reanalyzed. Tests include both density shapes,
all moving XML coordinates, positive conditioning, invalid outer measure,
correlations, forward/reverse AD, finite-radius dependence and refinement.

[Qualification receipts](../../audit/full-port-execution-2026-10-31/nuclear-radial/qualification-v3/summary.json)
record 66 native processes, covering both hit species in He4, C12, O16, Ar40,
Fe56 and Pb208; constant and signed removal; both volume-vertex choices;
positive-removal clipping; a finite density radius; and the core-only rounded-in
endpoint at pmax=.1005 GeV. The maximal relative moment difference is 1.59e-13.
Native 16→32 refinement differs by at most 1.82e-13 in the reported moment units;
JAX 8→16 refinement differs by at most 5.92e-11. Budgets were 2e-9 relative plus
2e-12 absolute per moment, fixed before the campaign.

Two native finite-difference steps (1e-5 and 3e-6) check all five XML coordinates
in finite-radius density and uniform-volume C12 profiles. The largest scaled
derivative difference is 1.97e-8 against a 3e-6 budget. Forward/reverse AD also
agree. The C12 SRC=0 density profile has empty-histogram outer probability
1.07e-7. This historical normalized-histogram API reports diagnostic partial
moments there. That is not proof of an invalid native generated-state law;
the accepted-sampler correction above preserves its p=0 probability.

Recorded profiles use pmax=1.0005 GeV, cutoff=.70037 GeV, SRC fraction=.2,
offset=.0317 GeV, and R0=1.4 fm unless a named branch changes that input. The
finite-radius derivative profile uses R0=.55 fm. This evidence qualifies these
sampled profiles and their checked local derivatives; arbitrary extrapolations,
new coincidences and raw-rule numerical convergence remain unqualified.

[Focused tests](../../audit/full-port-execution-2026-10-31/nuclear-radial/focused-tests-v2.log)
pass 37 checks across the conditional and radial modules. A bounded
[timing receipt](../../audit/full-port-execution-2026-10-31/nuclear-radial/timing.json)
records 93 ms warm value and 471 ms warm five-column Jacobian at radial order
16; cold compilation plus first execution takes 0.29 s and 0.71 s respectively.
These timings are for the seven joint moments, not a folded scattering kernel.

The later [positive-removal clipping bridge](../../audit/full-port-execution-2026-10-31/nuclear-positive-clip/qualification-v1/seal.json)
adds operation-order barriers in the shared conditional helper to preserve
exactly empty clipped bins under compiled AD. The radial source and its
moving-shell formulas are unchanged; current focused tests include this
dependency update. The timings above remain historical, with their original
source hashes, and are not new performance measurements.

[EffectiveSF's histogram and channel-dependent binding](EFFECTIVE_SF_PORT.md)
now have a separate native-qualified slice. Portable spectral-function assets,
interpolation, NuclearModelMap routing and cross-section-fold consumers remain
separate acceptance work.
