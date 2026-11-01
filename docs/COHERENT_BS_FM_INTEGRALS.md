# Finite-mass Berger–Sehgal total prototype

`models/coherent_bs_fm_integrals.py` is an **unqualified** deterministic
integration prototype for the sealed finite-target-mass point density.
A bounded NC/RS-response native-integral and rule-refinement pilot has
completed. XML finite differences and isolated total execution remain open;
the module is not qualified as a completed total profile.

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

The E=3 GeV C12 nu_mu NC/RS-response pilot reaches native adaptive value
5.659639946389354e-12 GeV^-2 per nucleus, status zero, with the recorded
2e-6 tolerance and 3.2-million requested evaluation cap. Pure order16 agrees
to 5.03e-7; order12→16 value and scaled-gradient refinements are 5.65e-7
and 2.39e-6. These are bounded pilot results, not error certificates.
The independent adapter uses native point evaluations, exact conditional
Q² support and an adaptive dt dy dQ² rule; it records signed samples,
per-panel errors, status, evaluation count and cap. It does not reproduce
the default COHXSec adaptive numerical settings.

Evidence is in `coherent-bs-fm/integrals-pilot-rs-nc-v4` below the execution
audit. The order6→8 gradient-refinement failure and subsequent native
adaptive cap exhaustion are preserved in v2/v3. Completed pure rules were
reused after source/input checks. The comparison-metadata repair artifact
recomputes reused rules' comparisons against the current native result;
their original per-rule metrics remain historical and unchanged.

Next work covers CC and the carbon pion response, followed by all five
controls at two native finite-difference steps and isolated execution.
The sealed FM points and non-FM totals remain distinct completed slices.
