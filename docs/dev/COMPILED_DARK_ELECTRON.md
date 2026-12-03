# Checked dark-electron interface

`compile_model` binds `genie::DMElectronPXSec` with explicit `Velocity0` or
`Velocity2` configuration. The manifests in `config/dark-electron-velocity0.json`
and `config/dark-electron-velocity2.json` give the six continuous XML controls,
fixed dark/mediator/electron masses, native epsilon and fresh-total provider.
Use `Interaction(2000010000, Current.EXOTIC, Target(1000060120,12,6), 'DMElectron')`
for the particle on C12; the antiparticle has the negative probe code.
There is no hit-nucleon or outgoing-channel selector.

| Observable | Input row | Measure and normalization |
| --- | --- | --- |
| `dSigma_dy` | `[energy_GeV, y]` | GeV⁻² per electron or nucleus |
| `y_bin` | `[energy_GeV, y_lower, y_upper]` | GeV⁻², retaining the incoming free-electron bit |
| `native_ylim_integral` | `[energy_GeV]` | Native massive-probe YLim projection, retaining that bit |
| `fresh_total` | `[energy_GeV]` | GeV⁻² per nucleus, always retaining target Z |

The native y is outgoing dark-particle energy divided by incoming energy.
The raw density has no implicit kinematic veto. Its signed negative values
remain inspectable and unqualified. A fresh native total copies its interaction
and loses the incoming free-electron bit; the compiled total reproduces this
behavior. Thus free-bit densities and projections differ by Z while the two
fresh totals agree. Density profiles cover positive H1-ion, C12 and Ar40;
the integrated profiles are restricted to C12.

All six XML values remain represented. `DarkScalarCharge` is structurally
inactive for Velocity0; `DarkLeftCharge` and `DarkRightCharge` are inactive for
Velocity2. Selection rejects those coordinates, duplicates and unknown names,
including reconstructed model instances. Full, selected and empty Jacobian,
JVP and VJP operators use the requested order. VJP contracts a forward Jacobian.
Masses, energy, bin edges and epsilon are separate coordinates, not XML choices.

`raw_prediction` preserves the underlying status and NaN error convention.
The checked layer adds 16/32 fixed-rule refinement for projections, with value
gate `2e-7` and parameter/value-scaled derivative gate `2e-6`. These diagnostics
are not rigorous integration-error bounds. Positive density values permit
ordinary XML derivatives of the smooth charge polynomial. A mediator pole,
including a roundoff-near point pole, blocks checked values and derivatives.
For a nonempty interval, the numerator is quadratic (linear for Velocity2):
the checked layer examines both endpoints and its possible interior minimum
after clearing the squared denominator. This catches negative portions missed
by quadrature nodes. Nonfinite reconstruction arithmetic fails closed. Empty
and invalid bins retain distinct statuses. The raw scientific kernels are
unchanged, and no normalization or support cut is fitted.

Qualification used 768 signed native density rows, including 324 negative
diagnostics, 48 positive C12 derivative points, 32 finite/native-YLim projections
and 32 fresh totals. The projected nominal values use the accepted saved pure
contraction; the point and fresh-total nominal values have native references.
All 1,344 XML derivative comparisons reconstruct the saved native stencils,
including structurally zero columns. Native geometry-coordinate evidence stays
separate from this XML API. Numeric availability outside these retained profiles
does not extend their native qualification. Other dark families, broader masses
and targets, nuclear folding and full tune closure remain open.

[Qualification report](../../audit/continuous-campaign-2026-11-09/resonance-photon-dark-tranche/dark-electron/REPORT.md)
