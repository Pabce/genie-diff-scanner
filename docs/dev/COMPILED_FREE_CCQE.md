# Compiled free CCQE COM profile

The common `compile_model` API wraps the validated stationary free-nucleon COM
kernels. The [manifest](../../config/free-ccqe-com.json) selects
`genie::LwlynSmithQELCCPXSec/Dipole`, BBA07 elastic and Dipole axial providers,
with transverse enhancement disabled. All 42 active XML leaves are exposed;
`free_parameters` selects any unique subset, including an empty subset.
GF, masses and the positive Q² floor remain explicit constants.

| Observable | Input columns | Output measure |
| --- | --- | --- |
| `d2Sigma_dcostheta_star_dphi_star` | energy_GeV, costheta_star | GeV⁻² per nucleon per cosine per radian |
| `dSigma_dQ2` | energy_GeV, Q2_GeV2 | GeV⁻⁴ per nucleon |
| `support_split_total` | energy_GeV | GeV⁻² per nucleon |
| `dSigma_dEprime` | energy_GeV, Eprime_GeV | GeV⁻³ per nucleon |
| `lepton_energy_bin` | energy_GeV, Eprime_lower_GeV, Eprime_upper_GeV | GeV⁻² per nucleon, integral |
| `lepton_energy_angle_bin` | previous three, costheta_lower, costheta_upper | GeV⁻² per nucleon, integral |

The azimuth-independent COM density includes its per-unit-phi normalization.
The Q² density is the transformed **full COM contraction**, distinct from the
older native `XSec(kPSQ2fE)` contraction. The total splits its exact support
before integration. It does not reproduce the missed-forward-cut behavior of
the unsplit native `NewQELXSec::Integral`; see [the comparison](FREE_WEAK_COM_PORT.md).
An actual free neutron is required for neutrinos, a free proton for antineutrinos.
Nuclear targets and unsupported selectors fail explicitly.

```sh
.venv/bin/python examples/components/free_ccqe.py
.venv/bin/python -m pytest -q tests/test_compiled_free_ccqe.py
```

The [example](../../examples/components/free_ccqe.py) evaluates totals and a selected Jacobian.
Models also provide `jvp` and `vjp`, ordered by `free_parameters`. Energy and
other point coordinates are inputs, not additional XML derivative coordinates.

`evaluate` returns value/gradient statuses and refinement diagnostics. The
total's default compares 64 with 128 log-Q² nodes, with relative tolerance
2e-5 and absolute tolerance 1e-28 in natural units. Explicit `Numerics` overrides
these. Each derivative operator checks both orders separately; cancellation can
cause a derivative check to fail even when values pass. These diagnostics are
not rigorous error bounds or physical uncertainties. Failed totals carry
`NONCONVERGED`; `Prediction.total` becomes NaN and derivative requests reject.
`raw_prediction` retains the total's unqualified gradient status. Open forbidden
domains retain physical zeros, invalid inputs retain invalid status, and exact
threshold/support ties and zero normalization scale conservatively reject derivatives. Numeric availability
does not confer native qualification.

The [adapter evidence](../../audit/full-port-execution-2026-11-09/free-ccqe-adapter-v1)
checks all 1,328 saved native COM points and 40 support-split totals across six
flavors/signs, plus the Q² measure transformation. Ten focused tests and 14
generic-adapter regressions pass. Fresh compiled full 42-column Jacobians at
four muon-neutrino COM points and three total energies pass both saved native
FD steps for every coordinate; full JVP/VJP duality passes. Three guarded
standalone profiles exercise all four operator modes with native runtime/assets
and child processes forbidden. There are zero new native calls for this adapter.

The cached evidence is linked by request/output hashes. The old form-factor
source differs only in an algebraically equivalent `_dipole` expression,
verified by an AST bridge and fresh compiled derivative comparisons. The
bridge transfers the positive-mass sampled domain, not the later zero-mass
extension. Broader energies, providers, nuclear folds, broader outgoing-bin qualification, complete tunes and production performance remain separate work.

Marked free-CCQE components automatically use the existing checked composition
path when passed to `compile_sum`, preserving child boundary statuses before
any sum or derivative. All 49 final integration tests pass, including 25
previous composition tests. This routing retains unmarked legacy behavior.

The [outgoing extension](FREE_CCQE_OUTGOING.md) adds exact two-body energy spectra and energy/angle integrals, retaining both massive-tau angular branches. Its new native finite-bin evidence and limitations are recorded separately from the original adapter receipt.
