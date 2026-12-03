# Checked finite-mass Berger–Sehgal coherent pion

`compile_model` accepts `genie::BergerSehgalFMCOHPiPXSec2015/Default` on a
stationary nuclear ion with A>1. Provide a signed neutrino CC or NC `COH`
interaction without a struck nucleon. The manifest declares the native
Berger pion response, carbon table and sealed target masses explicitly.
[Carbon response](../../config/coherent-bs-fm-heading14-carbon.json) ·
[RS-style response](../../config/coherent-bs-fm-heading14-rs.json)

| Observable | Inputs after incident energy | Measure |
| --- | --- | --- |
| `d3Sigma_dQ2dydt` | Q², y, absolute t | GeV⁻⁶ per nucleus, physical positive-energy pion |
| `native_d3Sigma_dQ2dydt` | Q², y, absolute t | GeV⁻⁶ per nucleus, literal native algebra |
| `q2yt_bin` | lower/upper pairs for Q², y and absolute t | GeV⁻² per nucleus |
| `full_support_total` | none | GeV⁻² per nucleus, physical pion support |
| `support_split_total` | none | GeV⁻² per nucleus, literal density integrated inside owner caps |

The physical integral retains exact COM, pion-angle and charged-current
PCAC support. It clips the outgoing on-shell pion at `Eπ >= mπ` before
building its deterministic rule. The literal point and owner-cap observables
retain the native algebraic continuation below that boundary. Native
infinity at a nonzero numerator and zero angular denominator is rejected by
the original comparison. Exact 0/0 bypasses that comparison, as in GENIE.

`COH-Ma`, `COH-Ro` and `CabibboAngle` own the density. Cabibbo is an inactive
read in NC. The literal owner-cap projection adds live
`integrator::COH-Q2-max` and `integrator::COH-t-max` coordinates, with the
configured Q²-min read inactive. The physical total and bin have no owner
rectangle. Operators check validity, preserve selected-coordinate order and
compare quadrature refinement for the requested result. The VJP contracts
forward Jacobian columns to avoid storing the full reverse integration graph.

The separately recorded owning `COHXSec::Integral` uses the native ROOT
numerical policy. The configured maximum evaluation count is not passed to
ROOT by this branch. A finite owning result can accompany non-success. It is
kept as a literal native observation and not substituted for the checked
physical integral.

[Source and native domains](../../audit/heading-closure-2-14-18-2026-11-10/heading14-coherent-diffractive/SOURCE_DOMAIN.md) ·
[Earlier bounded native evidence](COHERENT_BS_FM_INTEGRALS.md)

The owner cap Jacobian uses the two independent upper-face integrals.
At fixed Q² cap it integrates y and t, and at fixed t cap it integrates
Q² and y. Both faces retain the other cap and literal native support.
The coarse and fine operators independently check both faces.

Heading-14 manifests accept the literal native WeakMix branch with
`Current.MIXED` and `native_channel="Weak[CC+NC+interference]"`.
It uses the NC amplitude, neutral pion and native neutral final-lepton
branch. Other mixed-current markers are outside this direct interface.
