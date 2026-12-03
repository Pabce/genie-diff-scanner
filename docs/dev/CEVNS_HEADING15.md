# Full Patton CEvNS qualification

The common compiler supports the single native Patton configuration,
`genie::PattonCEvNSPXSec/Default`, with its owning
`genie::CEvNSXSec/Default` integration dependency. The native catalogue
contains 3,351 standard nuclei with positive mass, A from 2 to 295 and Z from
1 to A. The runtime checked every catalogue row through the pinned native
target and direct-model code. All six signed neutrino flavors have the same
coherent-elastic NC kernel. There is no CEvNS route on an electron, a bare
nucleon or an A=1 ion. A catalogued nucleus with no neutrons has a structural
zero because the model sets the proton form factor to zero.

The catalogue asset records the mass field from the actual local native
runtime, matched to the GENIE PDG extension at commit
`b230cbdd6b35bedcd0725cd0962a9ff57d58d695`. It contains the standard-ion
PDG and mass pairs only. It is attributed to the GENIE Collaboration and is
used under the existing local academic reference scope described in the
[general nuclear report](GENERAL_NUCLEAR_PORT.md). Pass an explicit copy of
the hash-checked asset when running outside the checkout. No GENIE or ROOT
installation is required at prediction time.

## Numerical profiles

The `converged` profile uses the entire moving density interval, with the
exact substitution $r=st/(1-t)$ and its Jacobian. The positive endpoint
is $t_{\max}=R/(R+s)$, where $R$ is the configured native density cutoff.
The change of variables keeps the long density tail resolved without clipping
it, including at cutoff multiplier 100. The four moment values, transfer
quadrature and optional energy integration are refined independently.

For positive converged moments,
$m_4^2\leq m_2m_6$. For the cubic form factor $1-aq+bq^2-cq^3$,
this gives $b^2/(3ac)\leq0.7$. The polynomial is strictly decreasing on
positive $q=Q^2$ and has one positive root. The transfer integral retains
the live smaller endpoint of this root and $4E^2$. The squared simple root
makes the integral and its first XML derivative continuous as the root
crosses a fixed bin edge. A cell closing at that root contributes
$O(\mathrm{width}^3)$. The cutoff derivative of a resolved radial moment
follows the moving endpoint $2\pi\rho(R)R^k\,dR/du$; the standalone
operator also differentiates the compact change of variables and moment
ratios. No density, endpoint or normalization is detached.

The `native_default` profile instead follows the observed ROOT/GSL
Gauss–Kronrod 31-point adaptive policy. Four independent moments use the
native absolute tolerance of 1 before the common $2\pi$ factor and relative
tolerance $10^{-3}$. An initially saturated embedded error forces the same
first subdivision as the native algorithm. The owning total integrates the
unsplit native Q² interval with relative tolerance $10^{-2}$ and absolute
tolerance 1 in units of $10^{-38}\,\mathrm{cm}^2$, about
$2.5682\times10^{-11}\,\mathrm{GeV}^{-2}$. The standalone implementation
retains these discrete panel decisions and differentiates the live chosen
panels. A decision tie rejects ordinary XML derivatives. The runtime admits
finite positive cutoffs and ordered physical intervals, including inputs
outside the sampled matrix. Its numerical compatibility applies when the
adaptive path stops successfully. Initial roundoff, accumulated error
stagnation or growth, machine-size panels and workspace exhaustion fail
closed as nonconverged. The caller can decrease the workspace or increase it
up to the owning native ceilings. The embedded error rescale is continuous
at saturation. Initial saturation and ties in panel ranking, the stop test
or roundoff-counter predicates have separate derivative guards. The
default-policy output is approximate. The support-split profile separately
checks convergence to the physical projection.
[ROOT adaptive dispatch](https://github.com/root-project/root/blob/v6-40-00/math/mathmore/src/GSLIntegrator.cxx) ·
[GSL QAG numerical contract](https://www.gnu.org/software/gsl/doc/html/integration.html)

The broad matrix separates three effects by retaining native moments, the
owning integral and a separately tightened integral of native XSec. At
native cutoff multiplier 10 the largest sampled loose moment discrepancy is
12.58%. At the diagnostic multiplier 100 it reaches 97.31%. Loose moment
errors can break the converged moment inequality, so the native owning
quadrature never assumes a single root or splits its input interval. Some
owning integrals sample no part of a narrow positive interval and return
exactly zero. There are 61 such cases in the retained matrix. The standalone
owning profile preserves the raw value and reports `NONCONVERGED` on that
case. A true zero, such as a neutronless nucleus, remains `PHYSICAL_ZERO`.
The native stopping tolerance is an error estimate and does not bound a
missed interval.

## Support, derivatives and dispatch

Point kernels require positive energy. Q²=0 is the native checked-kinematics
zero and retains its point-derivative marker. Negative Q² is malformed.
The point chart retains native values above $4E^2$ while the integral domain
intersects $[10^{-12},4E^2]$. The native total asserts on a positive energy
at or below $5\times10^{-7}$ GeV because that interval is empty. Both
standalone total profiles report invalid there. Flux averaging gives zero
contribution to that empty transfer interval and keeps the full declared
flux measure in its normalization. Recoil $T_A$ maps bijectively to finite
Q² on $0\leq T_A<E$, with the native recoil Jacobian. Finite recoil bins
retain exact support, including above the physical recoil endpoint.

Near the kinematic clamp and at tiny positive integral widths, a relative
comparison is ill-conditioned. The extended comparison keeps the existing
$2\times10^{-8}$ relative gate and its floor and adds an explicit
$96\epsilon$ allowance on the unclamped dimensional envelope. The floor
assertion, open zeros, native numerical zeros and positive near-threshold
values have separate checks. Existing named CEvNS evidence and tests keep
their original gates.

The one active owning XML coordinate is
`nuclear-density-moment-gsl-upper-limit`. WeinbergAngle is represented
inactive because $F_p=0$. The inherited FermiConstant and
FineStructureConstant entries are registry metadata. The native calculation
uses compiled kGF and never reads those inherited values as model controls.
Numerical tolerances, integration method and budgets have explicit numerical
or discrete dispositions. The ordinary Jacobian, JVP and VJP accept the
single active column, a selected subset, or an empty selection after status
validation. PDG masses and kinematic coordinates are explicit inputs, with
separate phase-two derivative semantics.

Actual native dispatch is verified on `GVLE18_01a_00_000` under the
`CEvNS` and `Default` generator lists. For both lists the coherent channel
resolves to EventGenerator/CEvNS, Patton/Default and CEvNSXSec/Default. The
pure `compile_cevns_dispatch` resolves that component without a native
dependency. It does not stand in for the other Default channels. The legacy
generic G18 dispatch failure remains a separate invalid configuration
diagnostic. [Common interface guide](COMPILED_CEVNS.md)

The full matrix passes all 18 representative targets, 9,180 native point
rows, 2,144 branch finite-difference comparisons, 540 boundary records and
12 flux profiles. The final 29 focused tests include the legacy contracts.
[Accepted matrix and timing](../../audit/heading-closure-2026-11-10/heading15-cevns/REPORT.md) ·
[Independent saved readback](../../audit/heading-closure-2026-11-10/heading15-cevns/acceptance-v2.json)
