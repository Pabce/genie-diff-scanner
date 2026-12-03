# Finite-mass Berger–Sehgal bounded totals

The finite-target-mass total has a qualified bounded fixture profile: E=3 GeV
muon neutrinos on C12, CC and NC, with each of the two pion-response selectors.
The result is an integral in dQ² dy dt, in GeV^-2 per nucleus. These four
fixtures do not qualify arbitrary energies, flavors, targets, finite bins,
geometry derivatives, or the literal default COHXSec adaptive return.

`models/coherent_bs_fm_integrals.py` keeps all five continuous consumer
controls live: `COH-Ma`, `COH-Ro`, `CabibboAngle`,
`integrator::COH-Q2-max`, and `integrator::COH-t-max`. The discrete
`COH-UseRSPionXSec` choice is tested both ways. The configured Q²-min is
inactive in this native path, which uses the native epsilon lower bound;
fresh overrides verify this separately. The pion-fit coefficients and
nucleus-table data remain explicit low-level inputs. Their construction
and parameter derivatives are outside this XML qualification.

The declared chart requires Mtarget>mpi/2 and tmax<2*Mtarget². It retains
the native angular band, COM support, CC PCAC cut, pion-response changes,
and both live caps. Squared equations supply numerical panel candidates;
the original support conditions still determine the integrand. This bound
excludes the native very-large-t negative-pion-energy continuation. The
ordinary p=0 region below Epi=mpi remains represented. Signed native
compatibility is explicit, with no negative-value clamp. No negative native
sample occurred in the accepted nominal or perturbed fixtures.

The final fixed Gaussian rule uses order16 in all three coordinates.
Order12→16 changes the values by at most 5.65e-7 and scaled XML gradients
by 7.11e-6. Its native-density projection agrees within 4.53e-16. All five
controls pass two fresh-native central finite-difference steps, giving
20 vector checks / 40 scalar checks and maximum scaled error 1.04e-7.
The step fractions are 2e-4 and 5e-5; gradient errors are scaled by
max(abs(parameter),0.1)/abs(nominal total).

A separate ROOT adaptive observer integrates the same native density with
live support and response panels. All four final cases have status zero
and remain below their evaluation caps. The fine relative tolerance is
2e-6, with a requested cap of 6.4 million. The accepted coarse tolerance
is 5e-6 for NC/RS response and 1e-5 for the other three cases. The largest
coarse/fine native change is 3.70e-7, and the largest fine-native/pure
relative difference is 5.04e-7. These are numerical refinement diagnostics,
not rigorous error bounds or model uncertainties.

Four focused analytic tests and four isolated native-free total/JVP/VJP
executions pass. The latter reject native imports, reference-file access
and callbacks, and inspect loaded libraries. The raw API still reports
unknown numerical error and unqualified gradients: it does not perform a
runtime refinement check or automatically extend the fixture certificate.

The integrity seal is
`audit/full-port-execution-2026-10-31/coherent-bs-fm/integrals-seal-v1/seal.json`.
It checks 55 native vectors / 97 output rows, including the preserved coarse
comparison failure, and 377 runtime/configuration files. The finite-difference
campaign, Gaussian projection, adaptive rules and standalone proof are in
`integrals-xml-v1`, `gauss-projection-v1`, `adaptive-full-panels-*`, and
`standalone-integrals-v1`. Independent source review is in
`review-coherent-bs-fm-integrals/new-observers-source-result.json`.

The earlier order6→8 gradient-refinement failure, adaptive-cap failures,
and first coarse NC comparison failure are retained. Completed pure rules
were reused after source/input checks. A separate comparison-metadata
repair recomputes reused rules against the current native result without
rewriting their historical per-rule metrics. The sealed FM points and
non-FM totals remain separate evidence packages.
