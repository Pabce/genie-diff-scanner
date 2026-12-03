# Native cross-section composition

The standalone `native_dispatch` module implements the exact native NormXSec,
XSecLinearCombinations and HybridXSecAlgorithm wrapper semantics. The bounded
[seal](../../audit/full-port-execution-2026-10-31/native-dispatch/seal-v1/seal.json)
covers 68 states and 408 outputs using actual native wrappers with explicitly
instrumented child algorithms. Physical child composition and complete tune
closure remain separate requirements.

NormXSec returns `A * NormScale * 1e-11` for both its native XSec and Integral
entry points. This is a normalization provider. A bare native nucleon Target
has A=0; the hydrogen ion code has A=1. The standalone provider preserves that
distinction rather than inventing a differential measure.

Linear combinations preserve ordered optional coefficient normalization and
signed coefficients. A zero normalization sum is invalid. The differential
entry point checks each child's ValidKinematics; Integral calls every child.
ValidProcess requires all children, including zero-coefficient children. Failed
required children cannot be hidden by zero coefficients. Empty child lists have
the native zero sum and vacuously true process condition.

Hybrid routing uses the exact native interaction string and child instance
identity. Non-default child pointers receive Q² measure, including an explicit
route to a distinct owned instance with otherwise identical algorithm/config
names. The actual default pointer receives the requested measure. A missing
route is explicit; native skip-process behavior is preserved.

Native values agree within 2.37e-16 across the recorded nominal and perturbed
cases. All four amplitude/coefficient coordinates pass two finite-difference
steps, with maximum scaled error 6.50e-9. Seven focused tests and an isolated
408-output JVP/VJP execution pass without GENIE, ROOT, reference reads or
subprocess access. Native registries, libraries, requests and outputs are hashed.

The first derivative comparison used the nominal total as its error scale. At
a zero coefficient the total vanishes while its derivative remains finite;
the recorded example is `2.1*c/(1+c)`, whose central difference has an exact
order-h² truncation term. The completed comparison uses independent child
amplitudes for that derivative scale. The original failed metric, exact algebra,
unchanged value gate and independent review remain in the evidence. No claim
is made for arbitrarily small coefficient normalization sums.

The checked native observer also rejects nonfinite normalization outputs. Its
initial build receipt named the old binary despite compiling the checked one;
the corrected receipt derives the actual output from the saved compiler command
and preserves the original receipt. No numerical rerun was needed for that
bookkeeping repair.
