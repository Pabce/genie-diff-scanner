# Optional MECScaleVsW finite integrals

`models/mec_map_integrals.py` adds live optional-map finite integrals to the
Nieves tensor profiles described in [NIEVES_MEC_PORT.md](NIEVES_MEC_PORT.md).
This is a direct configured dependency slice, not a resolved tune prediction or
a qualification of arbitrary maps/native totals. The incoming neutrino is
massless. The existing C12 modules and controls are unchanged.

The measure is the integral of native `d²σ/(dTl dcosθ)` using
`dTl dcosθ = q3/(E kf) dq0 dq3`; its integrated units are GeV⁻². The tensor
lookup, actual-target charge-exchange shift, pair factors, and optional signed
response disposition remain those of the Nieves profile. A negative signed
compatibility integral is not a probability rate.

Every present continuous control remains live: selected current scale,
Q-value shift, lower spline abscissae and ordinates, configured W keys/weights,
default weight, and optional misspelled native endpoint keys
`MECScleVsW-LowerLimit-Weight`/`MECScleVsW-UpperLimit-Weight`. Missing endpoint
weights inherit the live default. Vector lengths and rule/root capacities are
discrete construction or numerical controls. No fitted normalization is used.

The integration splits inner q0 panels at shifted tensor rows, event-W/map
keys, moving lower endpoint, map-order changes, and physical angular bounds.
Outer q3 panels include tensor/spline knots and live roots of lower-map order
changes and crossings with constant inner cuts. The degree-six boundary
solver isolates roots through derivative roots and bisection. Its custom JVP
uses the implicit equation `dr = -dP(r)/P′(r)`; roots and spline construction
are not detached from the parameters. ROOT's not-a-knot/end extrapolation and
native two-/three-knot special cases remain active.

Remaining continuous outer kinks require numerical refinement; this is not a
proof that every possible map topology has been fully partitioned. Raw errors
are NaN because one fixed rule supplies no error estimate. `Status.OK` reports
an admissible value/domain, not convergence. Multiple/near-multiple roots,
roots at a panel endpoint, and duplicate configured W keys reject the full
XML derivative claim. Capacity overflow returns NaN/UNQUALIFIED. Malformed
configuration remains INVALID_INPUT even outside the physical support.

The fresh-native validator independently builds host quadrature using SciPy
splines and NumPy polynomial roots, then evaluates every node in a fresh GENIE
configuration. Each override is read back. Its current reference fixtures are
interior physical rectangles, not the full native total domain. Accepted
finite differences must retain the ordered boundary topology (including
fixed tensor/spline rows, with roundoff-equivalent roots grouped) and pass two
step sizes. The value tolerance is 2e-9 relative, derivative refinement is
1e-7 times nominal, and native FD discrepancy is 3e-5 times nominal after
scaling each coordinate by max(abs(value), 0.001).

The four-knot cubic profile exercises a moving lower endpoint crossing a
configured W key and an upper endpoint crossing another W key. Its 19 live
coordinates pass: orders 6/8 differ in scaled gradient by 1.06e-13; native
orders 8/10 agree; maximum accepted FD discrepancy is 1.19e-5 times nominal.
The first W-key FD discrepancy falls from 2.305e-3 at relative step 2e-4 to
1.443e-4 at 5e-5, 5.772e-6 at 1e-5, and 1.443e-6 at 5e-6. These demonstrate
quadratic convergence without changing the acceptance tolerance. The two
coarser checks are diagnostics, not accepted derivatives.

Evidence is under `audit/full-port-execution-2026-10-31/mec-general/`:

- `map-integrals-native-v1`: initial two-knot, no configured-W-key, nine-control
  finite-bin proof; `map-integrals-native-v2` is its final-source replay
  (45 fresh vectors, one exact cached reuse, 26.4 s).
- `map-integrals-cubic-v1` through `v5`: preserved failures from missing outer
  cuts, inadequate rule orders, and finite-difference step size. They are not
  accepted profiles.
- `map-integrals-cubic-v6/qualification.json`: successful four-knot/19-control
  receipt; all prior native caches retained and identity-checked.
- `map-integrals-full-v1/qualification.json`: native 16-knot lower-spline profile
  plus three configured W keys, endpoint weights and Q-value shift. All 43 live
  coordinates pass, using 250 fresh native vectors in 524.8 s. The worst accepted
  scaled FD discrepancy is 2.47e-6; orders 6/8 differ in scaled gradient by
  7.37e-15; independent native orders 8/10 agree to displayed precision.
- `map-integrals-standalone`: isolated native-free value/JVP/VJP check against
  the cubic receipt; explicit hashed tensor files are its only native assets.
- `map-integrals-final`: focused tests and final evidence seal.

Successful raw attempt files are losslessly gzip-compressed by
`scripts/archive_mec_native.py`. Each `raw-archive.json` records original and
archive SHA256/size and successful decompression verification before removing
the redundant raw copy. Canonical native caches and request receipts remain
unchanged and resumable; no scientific output is discarded.

Reproduction, from the repository root:

```bash
source /Users/pbarham/opt/genie-dev/setup_m5.sh
unset GXMLPATH
.venv/bin/python scripts/validate_mec_map_integrals.py --profile cubic --out NEW_OUTPUT
```

The runner acquires `out/full-port-heavy.lock`, prints per-coordinate progress,
and atomically checkpoints each successful column. Native request caches are
reused only under matching source/configuration/runtime identities. Native
libraries/configs/assets are read-only; production integration uses JAX arrays
and the caller's explicitly loaded tensor assets.

The subsequent nuclear clipping fix changes only
`nuclear_general.positive_removal_histogram`, which this MEC path does not call.
The imported `Target` definition and every other definition are AST-identical.
`map-integrals-standalone-nuclear-d7990d55/source-bridge.json` records that bridge;
its fresh isolated value/JVP/VJP run is exactly equal to the prior result and
records the current shared-module hash. No native campaign was repeated.
