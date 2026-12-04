# Explicit flux and target mixtures

`genie_diff_scanner.observables.flux_mixture.compile_flux_mixture` supplies a bounded, native-free
JAX x64 experimental observable layer over existing `CompiledModel` totals and
finite-bin integrals. It does not infer channel completeness or qualify a tune.

Supply a named child for every `required_targets` entry, increasing incident
energy `flux_knots`, optional fixed `energy_breaks`, and one parameter dictionary.
The default physics identities are `('physics', target_label, XML_key)`;
`parameter_bindings` explicitly shares or renames consumer coordinates.
Flux heights use `('flux', knot_index)` and target abundances use
`('target', target_label)`. These experimental coordinates are separate from XML
physics. Every parameter remains live under differentiation, including both
normalizing denominators. Heights and abundances must be nonnegative, finite,
and have positive total measure.

The observable is

    sum_t w_t / sum(w) * integral flux(E) sigma_t(E, bin) dE / integral flux(E) dE.

`normalize_flux=False` and `normalize_targets=False` independently omit their
corresponding denominator. The flux denominator is the exact trapezoidal
integral of the declared linear interpolant. Unnormalized flux requires explicit
`flux_units` for differential flux per GeV. `measure` returns local
`ObservableMeasure` metadata: normalized flux retains child cross-section units;
unnormalized flux adds the declared differential-flux unit and a GeV integration
factor. These factors remain explicit rather than applying a unit simplifier.
Unnormalized target sums report `per_declared_ensemble`; normalized target
averages retain the common child target unit. Metadata also retains the original
child units/normalization and both normalization flags. Target
weights count units of the child's target normalization: per-nucleus children
use numbers of nuclei, per-electron children numbers of electrons. No implicit
mass-fraction, nucleon-to-nucleus or electron conversion occurs. All children
must agree on units, normalization, observable, coordinate names and probe.

`evaluate(parameters, bins)` returns component-first `Prediction` arrays.
Totals take `bins=[[]]`. A recoil rectangle uses rows
`[recoil_lower_GeV, recoil_upper_GeV, cosine_lower, cosine_upper]`;
SV Q2 and lepton-energy bins retain their compiled edge coordinates. This
layer integrates incident energy only: child providers own the bin measure,
support, Jacobian and species multiplicity. It never averages a density sample
and relabels it a finite-bin integral. H3's first coordinate explicitly means
struck-nucleon-rest energy and requires stationary-target interpretation.

Energy integration splits at all flux knots and declared fixed support breaks.
No threshold inference or smoothing occurs. The caller must split every known
interior support change and qualify convergence for the selected domain.
Parameter-dependent energy thresholds are outside this first interface's split
contract; do not freeze their position into an experimental break while varying
that threshold. Existing supported children retain live parameter dependence
inside their own bin integration.

Every required child is validated at both outer quadrature rules before any
weight is applied, including zero-weight targets and zero-flux panels. Child
failure raises explicitly; outer nonconvergence marks the result NONCONVERGED
and makes `Prediction.total` NaN. Before any abundance weighting, every target's
flux integral is independently compared at order N and 2N; failure raises
explicitly, including when its abundance is zero or that abundance is excluded
from derivative selection. Requested physics and flux-coordinate derivatives of
these unweighted integrals must likewise converge. The weighted outer rule also
compares order N and 2N for each component before summation. Derivative calls check child derivatives and
every selected outer derivative independently before contraction or component
summation. `jvp` and `vjp` use raw JAX directional/pullback operations without
materializing an outer dense Jacobian; exhaustive coordinate refinement costs
one JVP per selected coordinate. These are convergence diagnostics, not error
bounds. End-to-end JIT through host structural/status validation is not claimed.

Tests use exact polynomial moments, normalized-measure scale invariance,
two-step finite differences for every physics/flux/abundance coordinate,
operator duality, failed-child and failed-refinement cases, and compiled
NuElectron total/finite-recoil-bin equivalence for H/C number mixtures.
Existing family-native receipts establish the child formulas separately;
these tests do not constitute an independent integrated native flux receipt.

The [independent acceptance](../../audit/continuous-campaign-2026-11-02/flux-review/acceptance.json) verifies 480 saved native rows and six-coordinate operators. A separate closed-form energy-moment calculation checks both recoil bins and their complex-step derivatives. All four guarded processes and the 21 targeted tests pass. Original native-v1 summaries and limited isolation evidence are preserved; the guarded standalone-v2 bridge and independent reviews supply acceptance.
