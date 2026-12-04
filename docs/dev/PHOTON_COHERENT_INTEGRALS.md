# Photon coherent full-chart total

The ordinary `PhotonCOHPXSec/Default` full-support total now has a bounded
standalone value and log-energy derivative certificate for **C12, probe +14,
E=10⁵ GeV**. Independent native-geometry and fresh isolated-runtime review passed; see the [root acceptance](../../audit/continuous-campaign-2026-11-02/photon-review/acceptance.json). This does not qualify
a full tune or other energies, targets, flavors, constants, or finite-bin
endpoint derivatives. The production API retains unqualified gradient status.

The observable integrates the actual factory density over
`[-1,1] × [0,1] × [0,1]` against `dn1 dn2 dn3`, in **GeV⁻² per nucleus**.
The density already owns the logarithmic kinematic maps, phase-space factor,
Woods–Saxon form factor and Z² response; there is no additional Jacobian,
species multiplicity, A factor or nuclear-motion fold. The native comparison
independently projects the checked factory density over this entire chart.
The owning stochastic native `Integral` is not invoked.

There are no owning continuous XML controls. The sole differentiated coordinate
in this total profile is log energy; physical chart endpoints stay fixed.
Explicit low-level masses, widths and constants remain phase two.

## Numerical rules and support

The accepted [`photon_coherent`](../../src/genie_diff_scanner/models/photon_coherent.py)
density remains unchanged. The separate
[`photon_coherent_stable`](../../src/genie_diff_scanner/models/photon_coherent_stable.py)
provider has an identical prediction body and replaces only positive-x
hyperbolic evaluation with exact identities:
`csch(x)=2*exp(-x)/[-expm1(-2*x)]` and
`coth(x)=(1+exp(-2*x))/[-expm1(-2*x)]`, where `x=pi*a*q`.
There is no smoothing, cutoff, small-q extension or fitted normalization;
q=0 remains undefined. This avoids NaN derivatives at native representable
high-Q² zeros without altering the physical support.

The [`photon_coherent_integrals`](../../src/genie_diff_scanner/models/photon_coherent_integrals.py)
rule `log-propagator`, version `positive-invariant-v1`, resolves the n1
propagator endpoint analytically. At fixed n2/n3, write `s13=A-B*n1`,
`C=ml²-mW²+A`, and `D=ml²-mW²+s13`. With `a=mW²`, `b=ml²`, `S=s`, `Q=q²`,

```
C²-B² = b*S + Q/S*((a+b)*(S-a-b) + 4*a*b + a*Q)
Dphysical = (C²-B²)/(C+B)
Dlo = Dphysical + B*(1-n1_upper)
Dhi = Dphysical + B*(1-n1_lower)
L = log(Dhi/Dlo)
D = Dlo*exp(u*L)
n1 = n1_upper - Dlo*expm1(u*L)/B
dn1 = D*L/B du
```

The invariant numerator is nonnegative on massive physical support and avoids
C−B cancellation. Both limits, nodes and weights remain live in energy.
Nonpositive Dlo, degenerate B or undefined geometry is explicitly unqualified.
Negative-discriminant zeros and invalid-input distinctions are preserved.

Every n2 panel `[0,.01,.03,.07,.15,.3,.5,1]` and n3 panel
`[0,.1,.25,.5,1]` is retained. Only the first n2 panel uses the exact map
`n2=lo+width*u²`, with measure `2*width*u du`, resolving the massive-threshold
square root. All later panels remain Gaussian. No tail is removed.

## Candidate evidence

The production rule uses n1 order 32 and per-panel n2/n3 orders 8/8
(57,344 nodes). Independent axis refinement and the combined 40/12/12 rule
(161,280 nodes) pass the unchanged gates:

| Check | Recorded result | Gate |
| --- | ---: | ---: |
| Full-support value | 4.448323563280985e-8 GeV⁻²/nucleus | — |
| d(total)/d(log E) | 7.501634060143247e-8 GeV⁻²/nucleus | — |
| Combined value refinement | 1.985e-8 relative | 2e-7 |
| Combined full-Jacobian refinement | 1.747e-7 / total | 3e-6 |
| Native total projection | 2.804e-12 relative | 2e-7 |
| Native two-step energy FD | max 2.391e-9 / total | 3e-5 |

The native checks contain nine vectors and 516,096 density rows, including
both five-point steps .001 and .00025 in log energy. The nominal vector has
no negative or undefined nodes and retains 5,504 native representable zeros.
Thirteen focused tests cover measure moments, every panel, input/support
statuses, exact invariant algebra with rational arithmetic, independent
60-digit Decimal checks, stable hyperbolic limits and source-body identity.
A clean `python -I` worker passes eager/JIT/JVP/full-VJP checks, with actual
loaded-image inventory and guards excluding GENIE/ROOT imports, processes,
images and reference/audit reads except its one explicit fixture.

The initial ordinary full-chart derivative failure and all unsuccessful direct,
log-mapped and panel refinement pilots remain under
[`photon-coherent-integrals`](../../audit/full-port-execution-2026-10-31/photon-coherent-integrals).
A provisional point-grid debug threshold was too strict near ill-conditioned
Lambda states. A small 60-digit sample and an analytic mean-value envelope
bound the independent NumPy/JAX node differences; constant/linear/quadratic
moments agree within 1.3e-14 and total absolute weight difference is 8.03e-16.
Only the validator comparison changed through an explicit source/receipt
bridge; the cached native nominal was reused and physics source stayed frozen.
Every FD readback regenerates nodes/weights and verifies request/output caches.

The [pure refinement candidate](../../audit/full-port-execution-2026-10-31/photon-coherent-integrals/positive-invariant-pure-v2/candidate.json),
[native checks](../../audit/full-port-execution-2026-10-31/photon-coherent-integrals/native-qualification-v3/summary.json)
and [isolated operators](../../audit/full-port-execution-2026-10-31/photon-coherent-integrals/isolated-v1/result.json)
retain raw values and gradients. Source, active XML namespace, libraries,
PDG data, checked observer and loaded images are identity-checked. The
[author's saved-result readback](../../audit/full-port-execution-2026-10-31/photon-coherent-integrals/acceptance-candidate-v1/candidate.json)
is the acceptance candidate for separate review.
