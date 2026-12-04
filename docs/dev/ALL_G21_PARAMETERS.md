# From the first fit to full G21 parameter coverage

Priority agreed 2026-10-30: extend the differentiable framework beyond the eight
controls. Reproducing the student's optimum is not an acceptance requirement.
The four spectra remain a regression/optimization benchmark.

## Scope and current coverage

Phase one targets a reviewed catalogue of XML-configurable controls, with a
tune-independent extractor. Internal-only constants and microscopic tensor/PDF
production inputs are explicitly phase two. Track activity by process,
target and branch. Weak-only couplings and final-state transport settings cannot
be constrained by an inclusive electron spectrum; discrete selectors require
explicit alternatives, not formal zero gradients. Electron-active parameters
are the next implementation priority. Weak-channel implementation is separate
from merely listing its parameters.

A fresh enumeration of `c12.Parameters` gives these **100 scalar inputs**, which
include model coefficients and constants, not 100 independent tune knobs:

| Current family | Scalar inputs | Current route |
| --- | ---: | --- |
| RES scale, Mv, Omega, masses, widths, width caps | 42 | General differentiable kernel/fold |
| DIS scales, BY, multiplicity and related settings | 26 | General differentiable kernel/fold |
| Nuclear DIS correction coefficients | 14 | General differentiable kernel/fold |
| Common masses, coupling and cut | 8 | Shared general inputs |
| LocalFGM density, target/remnant masses, measure | 7 | General moving-boundary fold |
| QE scale, MEC scale, carbon removal energy | 3 | External tensor operations |

The eight-control prepared specialization is only one execution strategy.
The general interface already exposes the other inputs, but they do not inherit
its timing. Derivatives are local: the nominal PDF floor is nonsmooth, for
example, so exposing its name does not make its derivative well-defined there.

The existing runtime registry has 311 distinct keys across the exported graph,
including duplicate consumers, selectors and inactive entries. Completion means
reviewing the relevant XML dependency closure;
matching the number 100 or 311 is not a completion criterion.

## Implementation milestone and next work

Steps 1 and 2 below now have an executable implementation:
[XML catalogue and generic fit preparation](XML_PARAMETER_CATALOGUE.md).
The first reviewed fit ledger contains 36 G21 EM C12 XML controls, not every
discovered XML candidate. Preparation selects an exact strategy or the general
fold conservatively; further subkernel caching remains performance work.

1. **Canonical parameter catalogue and generic fit specification.** Build on
   `nuclear_parameters` and `c12.get/replace`; canonicalize aliases before checking
   duplicate degrees of freedom. Record units/domains, shared identity, origin,
   affected kernels/assets, branch activity, smoothness and validation receipts.
   A fit chooses free coordinates, bounds and optional justified priors without
   changing the physics interface. Classify unsupported inputs before JIT.
2. **Preparation driven by parameter dependencies.** Separate kinematics,
   nuclear measure, BW normalization, RES amplitudes, PDF coordinates/structure
   functions, multiplicity spline and tensor interpolation/contraction. Cache
   only subgraphs with no free-parameter ancestors. Keep every dependent quantity
   inside the differentiated call; computing an updated value in Python outside
   AD is insufficient. Cache keys include fixed inputs, assets and numerical
   settings. Keep the current exact eight-control factorization as one strategy.
3. **A mixed-parameter validation fit.** First demonstrate the original eight
   controls plus `MaxNWidthForN0Res`, `BY-A`, `NUCL-R0` and
   `RFG-NucRemovalE@Pdg=1000060120`. These exercise BW normalization, PDF lookup
   coordinates, the nuclear measure/support and tensor coordinates. Verify the
   generic strategy against the existing eight-control result, finite differences
   and component scanner comparisons, then run a bounded synthetic-data trial.
   Assess recovery only in identifiable combinations.
4. **Accelerate crossing domains.** The general fold already resolves moving
   W/Wo boundaries. Extend efficient batching/integration to allow Wcut inside
   support; do not reuse the prepared-domain proof after its assumptions fail.
   Benchmark each family and shared-parameter combination separately, including
   memory and preparation cost. The present millisecond timing is not a promise
   for fits that move the entire nuclear quadrature.

Exit gate: free-parameter selections determine preparation and AD dependencies;
the mixed fit changes all intended quantities, including normalization and
boundaries; failures remain explicit; results carry component, value/gradient,
rank and timing diagnostics. No separate bespoke fitting implementation per
new parameter subset.

## Subsequent phase-one coverage

- Extend efficient, validated operation across all XML-configurable RES, DIS,
  nuclear and tensor-external inputs. Review optional Q-value/MEC-scaling providers and
  correlated nuclear/binding branches against their actual runtime selection.
- Add the free-nucleon QE branch and other nuclear targets with explicit target
  data and scaling/binding contracts. Complete energy/angle-bin observables as
  the datasets require them.
- Expand electron kinematics, especially support above and across the RES/DIS
  join. Below the join the DIS/NRB scales enter as a product; an above-join DIS
  contribution depends on DIS scale alone and can break that degeneracy. Use
  sensitivity/rank studies to select additional data, rather than assuming the
  four current spectra determine every exposed parameter.

Phase two will address the parameterized QE/MEC response calculations underlying
SuSAv2 tables and underlying PDF-fit parameters. These inputs cannot be recovered
by differentiating fixed-grid interpolation. This explicitly supersedes the
earlier suggestion to start microscopic tensor implementation immediately.

“All parameters can be varied” and “all parameters can be measured in one fit”
are different deliverables. Preserve both the full physics interface and honest
identifiability diagnostics. Physical priors/covariances require explicit input;
the student's screenshot percentages remain coordinate scales only.

## Source of truth

Current kernels and aliases: `src/genie_diff_scanner/observables/c12.py`,
`src/genie_diff_scanner/models/nuclear_parameters.py`, `inelastic_parameters.py`.
Runtime and capability evidence: [runtime export](RUNTIME_AND_BOUNDARIES.md),
[capability snapshot](../../audit/nuclear-c12-2026-10-29/parameter-capabilities.json),
[dependency audit](G21_DEPENDENCY_AUDIT.md),
[first fit](../../audit/fit-c12-2026-10-30/README.md).
