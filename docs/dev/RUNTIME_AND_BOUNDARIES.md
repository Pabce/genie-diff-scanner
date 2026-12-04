# G21 runtime export and moving-boundary prototype

Completed 2026-10-29 on the local Mac. This is a bounded configuration and
sensitivity audit plus an independent mathematical derivative prototype.
No differentiable G21 component, scanner-fold comparison or fit is claimed.

## Reproduce

The numerical prototype requires no GENIE, ROOT, external table or callback:

```bash
cd /Users/pbarham/opt/diff-xsec
uv sync --locked --extra test
.venv/bin/python -m pytest -q
.venv/bin/python scripts/run_boundary_prototype.py --output out/NEW-boundary-receipt.json
```

The tested environment is Python 3.12.11, JAX/jaxlib 0.12.0.1, NumPy 2.5.4,
CPU, x64 enabled. `uv.lock` pins the dependency resolution; a backend upgrade
requires rerunning the numerical checks. The package does not silently change
JAX global precision; applications enable x64 before constructing quadrature.

The development-only C++ adapter needs the existing local GENIE/ROOT build:

```bash
cd /Users/pbarham/opt/diff-xsec
source /Users/pbarham/opt/genie-dev/setup_m5.sh
python3 scripts/build_reference.py
unset GXMLPATH GENIE_REWEIGHT GENIE_PDG_TABLE
python3 scripts/export_runtime_audit.py --output audit/NEW-runtime-snapshot
# Reuse only matching, hash-verified case receipts:
python3 scripts/export_runtime_audit.py --output audit/NEW-runtime-snapshot --resume
```

The local setup script sets `GXMLPATH` to base config. Unsetting it allows the
named tune's normal XML search precedence. The runner refuses ambient XML,
reweight and particle-table overrides for this controlled profile. A student's
overlay needs its own explicit profile and evidence; do not quietly discard it.
The build tool writes the exact compiler command under `out/reference/`.

## Resolved profile and scope

The [runtime summary](../../audit/runtime-g21-2026-10-29-v3/summary.json) records:

- Tune `G21_11a_00_000`, explicit `EM`, electron PDG 11, carbon-12 PDG
  1000060120, beam energy 2.222 GeV. This remains a provisional local profile.
- 55 generated interaction entries: 2 QE (p/n), 1 MEC, 36 RES, 16 DIS.
  Entries are channel enumeration, not event fractions or multiplicity weights.
- 30 algorithm/configuration nodes and 311 distinct resolved registry keys.
  The latter include switches, selectors, numerical settings and inherited
  inactive declarations; they are not 311 independent continuous parameters.
- QE `HybridXSecAlgorithm/SuSAv2-QEL` -> `SuSAv2QELPXSec/SuSAv2`;
  MEC `SuSAv2MECPXSec/Default`; RES
  `BergerSehgalRESPXSec2014/EM-NoPauliBlock`; DIS
  `KNOTunedQPMDISPXSec/Default` -> `QPMDISPXSec/Default`.
- Log-observed reads of the C12 QE proton, QE neutron and inclusive MEC tensors,
  each hashed in the summary. The pair-ratio tensors are not observed inputs
  of these inclusive probes.

The graph contains the resolved cross-section and interaction-list algorithms,
recursive registry subalgorithms, plus explicit FermiMover, LocalFGM and EM
helicity-model probes. Direct factory dependencies need explicit treatment;
this is not a generic C++ execution tracer. Final-state event modules and
alternative Hybrid branches remain declarations. Configured charm, integrator
and nuclear-model branches are not automatically active in a given EM call.

`baseline.json` and eight perturbed snapshots export registry types/values,
edges, interactions, search order and direct evaluations.
[parameter-dependencies.json](../../audit/runtime-g21-2026-10-29-v3/parameter-dependencies.json)
indexes **all 311 keys**, retaining typed occurrences and lexical source-read
candidates from the static audit. Eight benchmark dependencies have reference
response verification; all others remain unreviewed. No key is marked as an
implemented differentiable G21 parameter. The static read-site list is dated
and lexical, not a fresh active read trace. This preserves the wider parameter
scope without pretending that registry membership proves sensitivity.

`identity.json` locks the adapter binary/source, runner, build command, benchmark,
selected sources/assets, config XML and GENIE dylibs. The summary hashes loaded
macOS images and resolved XML candidates. XML resolver results are not a file-open
trace: missing files are retained with `exists: false`. GRV input location is
fixed by the inspected GRV98LO source; particle-catalogue candidates are hashed,
but actual PDG file-open tracing remains open. Git HEADs identify base revisions;
content hashes identify the local source/binary state used for this export.
No upstream source or tensor payload has been copied into this repository.

### The EM cut needs an explicit local profile choice

This checkout has no `CommonPhaseSpaceCuts.xml`. The new cut service cannot
supply an EM cut unaided. Separately, legacy `KPhaseSpace::GetQ2MinEM` cannot
find a G21 Kinematics common list and falls back to **0.02 GeV²**.

The adapter therefore sets the service override to **0.02 GeV²**, records its
source, and checks equality with the legacy getter for every interaction and
parameter case. This is a declared audit choice, not a claim that G21 XML
provided both values. The missing-file warning remains in the logs. No GENIE
config file was created or modified. A differing legacy/service cut fails the
runner; another cut requires resolving both paths before acceptance.

### Override propagation and measured effects

Each parameter is raised by 1% from the user-supplied nominal, in a fresh process,
with the Tunable registry overridden before constructing physics algorithms.
The table reports changed **diagnostic evaluations**, not derivatives of a
folded observable. Native precomputation is disabled.

| Parameter | Changed evaluations | Components |
| --- | ---: | --- |
| DIS-EM-XSecScale | 80 | DIS |
| NRB-EM-XSecScale | 48 | DIS, only the sampled low-W points |
| RES-EM-XSecScale | 96 | RES |
| RES-Mv | 96 | RES |
| RES-Omega | 90 | RES |
| Wcut | 48 | 32 RES, 16 DIS |
| QEL-EM-XSecScale | 4 | QE |
| MEC-EM-XSecScale | 2 | MEC |

All eight reach the expected consumer registries. Changed scale evaluations
follow the 1.01 factor within 1e-11 relative tolerance; no unexpected component
changes are accepted. `Wcut` is checked at RES, KNO and AGKY consumers; changing
1.7 to 1.717 GeV crosses the 1.705 GeV probe in both RES and DIS.

The 266 probes per vector call `XSec`, not `Integral`, and retain native nuclear
multiplicity/scales. QE/MEC sample Eprime = E-0.12 and E-0.35 GeV at cos(theta)=0.96,
in Tl/cos(theta) density; RES/DIS sample W = 1.232, 1.5, 1.69, 1.705 and 1.9 GeV
at Q²=0.3 GeV², in W/Q² density. Values are divided by GENIE's nb unit, giving
nb/GeV and nb/GeV³ respectively. They are not interchangeable with scanner
Eprime/cos(theta) output. Generic kinematics checks are skipped, while process
checks and internal model cuts remain. Thus these establish parameter response,
not phase-space validation or a prediction suitable for experiment.

Two adapter lessons are preserved explicitly:

1. Driver interaction-list entries need their beam four-vector populated at
   evaluation time. DIS also needs x/y consistent with W/Q² and the hit mass.
2. In `QPMDISPXSec.cxx`, the `kIAssumeFreeNucleon` early return precedes the DIS
   scale (lines 164–176 in this source snapshot). RES applies its scale before
   that shortcut. A free-nucleon-flag probe therefore cannot test DIS scale
   propagation even when the resolved registry is correct. The accepted probes
   leave that flag unset and retain process checking, including charm rejection.

Rejected exploratory exports are preserved locally under `out/rejected-runtime/`
with their logs. They are not accepted reference evidence. The `v3` snapshot is
the accepted export. A matching resume reused all nine receipted cases; changing
beam energy on resume was rejected before running a case.

## Moving-boundary prototype

The independently runnable implementation is
[numerics/moving_boundary.py](../../src/genie_diff_scanner/numerics/moving_boundary.py), with
an explicitly analytic test model in
[join_prototype.py](../../src/genie_diff_scanner/numerics/join_prototype.py).
It is a Lorentzian plus suppressed exponential below a moving join and a full
exponential above it. Its nine continuous inputs include three scales, mass,
width, slope, boundary, suppression and total rate. These are test-model
parameters, not a port of the G21 resonance or DIS formulas.

For an interior boundary c, the integral is

```text
I(theta) = integral[a,c(theta)] f_low(w,theta) dw
         + integral[c(theta),b] f_high(w,theta) dw

dI/dtheta = integral[a,c] partial_theta f_low dw
           + integral[c,b] partial_theta f_high dw
           + [f_low(c,theta) - f_high(c,theta)] dc/dtheta
```

Each smooth interval maps Gauss–Legendre nodes from [0,1] into the current
physical interval. Autodiff retains node motion and the interval Jacobian;
there is no smoothing or straight-through derivative. The normalized bin is
`total_rate * numerator(theta) / denominator(theta)` with both integrals inside
the differentiation graph. Quadrature rules are static numerical controls,
constructed outside JIT; model parameters remain dynamic array leaves.

Status codes distinguish `OK`, `TOPOLOGY_BOUNDARY` (cut exactly on a bin/domain
endpoint), and `INVALID_DOMAIN`. The value/gradient wrapper returns NaN gradients
for the latter two; invalid values are NaN too. A cut strictly outside the domain
has a legitimate zero boundary derivative. Low-level integrals expose status:
callers must not discard it and accept an endpoint gradient chosen by `clip`.

The [experiment receipt](../../audit/moving-boundary-2026-10-29.json) reports:

| Quantity | Result in arbitrary test units |
| --- | ---: |
| Normalized bin value | 0.6395150010123698 |
| Correct normalized boundary derivative | -0.1887624060536196 |
| Incorrect result with frozen denominator | -0.2226668854525784 |
| Correct unnormalized boundary derivative | -0.1445746888043200 |
| Autodiff of a naive fixed-node hard mask | 0 |

At order 96, absolute errors against independent closed-form integrals are
4.44e-16 for the normalized value and 2.25e-15 for its boundary derivative.
These are results for this smooth analytic case, not accuracy promises for G21.

**20 tests pass**, covering values, the Leibniz endpoint term, all nine parameter
derivatives against independent closed-form finite differences at several step
sizes, quotient normalization, order refinement, JIT/vmap, full-domain rate
cancellation, exterior boundaries, endpoint status and invalid domains. Finite
differences are validation only; production prototype derivatives use autodiff.

## Next implementation gate

M1 runtime export and eight-parameter response verification are done for this
profile. The full reviewed parameter catalogue, actual PDG file-open tracing,
student fit contract and folded reference matrix are still open. M2 has a tested
single explicit boundary prototype, not completed physical kinematics or tensors.

Next, apply these contracts to native tensor interpolation/support and a
physical RES/DIS fold slice: isolate roots of the allowed nuclear-state domain,
keep normalization in the graph, and test implicit boundary motion and topology
changes. Establish component values and derivatives against the scanner before
connecting a fitter. Tensor-internal and PDF-production parameters remain an
explicit implementation obligation; 311 exported keys do not close that scope.
