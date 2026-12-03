# Finite-target-mass Berger–Sehgal coherent pion work

The new `coherent_bs_fm.density` implements the distinct native
`genie::BergerSehgalFMCOHPiPXSec2015` point algorithm. Its output is
 d³σ/dQ²dy dt in GeV^-6 per nucleus at stationary lab energy. The momentum
transfer t is an explicit nonnegative coordinate. This is not the non-FM
algorithm's 100-cell t integral.

The three continuous XML controls are `COH-Ma`, `COH-Ro` and `CabibboAngle`.
The boolean `COH-UseRSPionXSec` selects nuclear scaling of the Berger
pion–nucleon fit, or the carbon interpolation at Tpi<=1 GeV. Both choices
use the Berger fit. Shared fit coefficients and 13-row carbon arrays remain
explicit low-level inputs, with no GENIE/ROOT read or callback in production.
Their internal-parameter derivative domains are not promoted by XML tests.

Finite target recoil gives Epi=Ey−t/(2 Mtarget), and the native carbon kinetic
energy is Epi−mpi. The pion COM momentum and exact front factor retain their
Q²,y dependence. The literal native angular test uses
(t−Q²−mpi²) / [2((Ey−Epi)Epi−pπ sqrt((Ey−Epi)²+t))]. A zero denominator is
explicitly unqualified: native infinity can reject a nonzero numerator, while
0/0 can pass its comparisons, so this exclusion is not endpoint value parity. The model uses the nuclear mass to reconstruct x,
charged-pion rectangular y limits for both currents, and the owning current's
pion mass in the response. CC requires the strict PCAC Q² inequality.

Raw values distinguish malformed input, missing assets, physical zeros and
unqualified nonfinite/negative results. Raw numerical error and general
geometry derivative qualification are unknown. The native method ignores
its kinematic-phase-space enum; the direct observer passes the same
`kPSQ2yfE` enum as the native three-coordinate integration wrapper while
reporting the actual three-coordinate measure explicitly.

The bounded point slice is sealed at `coherent-bs-fm/points-seal-v1/seal.json`.
It covers 768 explicit states on C12/Ar40, CC/NC and all six signed flavors,
with four (E,Q²,y) states, four t coordinates and both pion-response settings.
There are 536 positive values, including positive CC tau signs; maximum native
relative discrepancy is 1.463e-14. All three XML controls pass two fresh-native
FD steps for each response choice, with maximum scaled error 1.533e-06 under the
unchanged 3e-6 gate. A failed coarse radius stencil is retained; two factor-four
step reductions show approximately sixteenfold error reduction each.

Three focused tests and twelve isolated value/JVP/VJP cases pass. The original
boundary test incorrectly demanded zero at the declared degenerate angular
denominator; its failure and corrected explicit-unqualified assertion are
preserved without a production change. The pilot summary's copied `Non-FM`
display label is corrected by a separately hash-anchored scope erratum; all
native registry/binary/source identities have always selected the FM algorithm.

No total is qualified yet. The separate `COHXSec` FM total consumes both `COH-Q2-max`
and `COH-t-max`; its lower Q² and t limits are epsilon, while the read
`COH-Q2-min` is inactive. Default adaptive numerical returns alone do not
establish convergence. Full-support/finite-bin integrals, broader input and
derivative domains, Alvarez–Ruso and complete tune composition remain open.
