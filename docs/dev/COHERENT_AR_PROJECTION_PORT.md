# Bounded Alvarez–Ruso outgoing projection

`coherent_ar_projection.outgoing_density` integrates pion angles at fixed
incident energy, outgoing-lepton energy and cosine. It returns GeV^-3 per
nucleus, including the lepton-azimuth factor 2π. It builds the optical waves
inside the pure differentiated graph and needs no GENIE/ROOT runtime. The
[wrapper/current inputs](COHERENT_AR_WRAPPER_PORT.md) remain explicit.

The accepted profile is C12, positive muon-neutrino CC and NC, E=1 GeV,
El=0.65 GeV and cos(theta_l)=cos(0.12). Native values come from fresh wrapper
states and direct `XSec(kPSElOlOpifE)` quadrature. This is an explicit
ordinary-chart angular integral, separate from native `COHXSecAR::Integral`.

The ordinary current is affine in the distorted pion vector. Around q this
makes its rate a Fourier polynomial of degree at most two, so three azimuth
nodes suffice. Their phase π/6 avoids the isolated native backward-beam
special branch. The polar integration retains the live momentum-transfer
support and both direct/crossed Delta branch cuts. Native comparisons use the
same ordinary chart and independent GSL Gauss rules. The separate
[source proof](../../audit/full-port-execution-2026-10-31/review-coherent-ar-azimuth/result.json)
and [projection review](../../audit/full-port-execution-2026-10-31/review-coherent-ar-projection)
record this convention.

The [seal](../../audit/full-port-execution-2026-10-31/coherent-ar/projection-seal-v1/seal.json)
checks ten immutable native vectors and 28 rows: four CC/NC×16/32 polar-rule
values, followed by six four-row derivative vectors. Maximum native relative
value error is 2.83e-13; 16→32 value refinement is below 4.74e-11. All three
coordinate partials pass native central differences at relative steps 2e-5 and
1e-5, with maximum value-scaled error 6.20e-6 against a 3e-5 gate. Their polar
refinement is at most 1.39e-7 against a 3e-6 gate. Four focused tests and two
isolated value/JVP/VJP executions accompany these saved results.

Raw results retain derivative status `UNQUALIFIED` and unknown numerical error
(NaN). The receipt qualifies only those recorded points and coordinates; it
does not certify arbitrary energy, geometry, target, finite bins, full totals,
internal constants or a tune. AR has no active continuous physics XML controls
in this pinned direct configuration; numeric rules and `UseLookupTable` retain
the dispositions recorded in the owning wrapper report.

An eager Python-scalar status defect was found by the focused constant-rate
measure test. Converting the three coordinates to JAX arrays repaired boolean
status composition; the exact source reversal and all four unchanged numerical
records are in the
[status bridge](../../audit/full-port-execution-2026-10-31/coherent-ar/projection-scalar-status-repair-v1/result.json).
The first isolated driver also confused native probe PDG with its sign; its
failure is preserved and v2 changes only that fixture-to-API conversion.
Neither repair changes native physics or repeats successful native vectors.
