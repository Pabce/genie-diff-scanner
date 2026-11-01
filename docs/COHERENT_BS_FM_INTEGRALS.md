# Finite-mass Berger–Sehgal total prototype

`models/coherent_bs_fm_integrals.py` is an **unqualified** deterministic
integration prototype for the sealed finite-target-mass point density.
No native total, XML finite-difference, quadrature-refinement or isolated
execution campaign has been completed for this module.

It integrates dQ² dy dt with t and Q² logarithmic rules and nu=E*y panels.
The five continuous consumer controls are the three point-model controls
and the independent COHXSec Q²-max and t-max. It retains the native angular
band, pion-response changes, CC PCAC lower bound and live caps. Physical
support curves and angular crossings supply panel candidates; squaring an
equation only supplies a cut and never substitutes for the original support.

The declared nuclear profile requires Mtarget>mpi/2 and tmax<2*Mtarget².
This avoids claiming closure of the native large-t negative-pion-energy
extrapolation. The ordinary p=0 region immediately below Epi=mpi remains
represented. A signed native-response compatibility selector is explicit;
the default marks sampled negative response as unqualified and never clamps
it. Values carry unknown numerical error and all raw gradient statuses are
unqualified.

Four focused analytic tests pass in
`audit/full-port-execution-2026-10-31/coherent-bs-fm/integrals-tests-v1/`.
They check the Q² angular band, constant measures, live cap derivatives at
an exact redundant endpoint, and nu-measure cancellation with moving panel
roots. These establish neither the native integral nor its convergence.

Next work is a fresh native projection and independent adaptive comparison,
then rule refinement and all five controls at two finite-difference steps.
The sealed FM points and non-FM totals remain distinct completed slices.
