# Checked Bardin radiative inverse muon decay

The common compiler exposes `genie::BardinIMDRadCorPXSec/Default` for physical
muon-neutrino CC `IMD`. The observable `dSigma_dy` takes rows
`[energy_GeV, native_y]`, where `native_y = 1 - E_mu / E`. The output is
GeV⁻² per nucleus, using target Z, or per electron with the explicit retained
C12 free-electron override. No angular density is inferred.

```python
import jax
from diff_xsec.core import Current, Interaction, Target, compile_model, load_model_manifest

jax.config.update("jax_enable_x64", True)
spec = load_model_manifest("config/compiled-bardin-native_qk31.json")
interaction = Interaction(14, Current.CC, Target(1000010010, 1, 1), "IMD")
model = compile_model(spec, interaction=interaction, observable="y_bin")
prediction = model.evaluate({}, [[20., .05, .2]])
assert model.jacobian({}, [[20., .05, .2]]).shape == (1, 0)
```

`y_bin` accepts `[energy_GeV, lower_y, upper_y]` and
`full_support_integral` accepts `[energy_GeV]`. Both integrate the ordinary
density, intersecting user limits with live physical support. Their retained
H1 profiles comprise complete support at 11, 20, 100 and 10,000 GeV, plus bins
at 20 GeV over [0.05, 0.2] and 100 GeV over [0.1, 0.7]. The output remains
GeV⁻² per nucleus. H1 has one electron.

The `native_qk31` numerical profile matches the installed native truncated-Li2
procedure and qualifies the 1,296 retained density rows across H1, C12, Fe56
and the C12 free-electron override. The `converged` profile computes the
Gaussian truncated-integral target. Its broad point comparison missed the
native tolerance, so positive point values remain `UNQUALIFIED`. Both profiles
pass the six ordinary-integral comparisons using 64/128 integration orders and
a 2e-8 relative refinement gate. The converged Li2 rule uses order 128. The
native helper keeps its live panel-transition split in ordinary integrals.
Refinement differences are diagnostics, not rigorous error bounds. Point
errors are unavailable (`NaN`).

Bardin owns **zero continuous physics XML coordinates**. Pass `{}` and an
empty selection. Masses, Fermi and electromagnetic constants, final PDG mass
and phase-space epsilon are explicit pinned inputs, never invented XML knobs.
The Jacobian has shape `(N, 0)`, the JVP has zero tangent, and the VJP has an
empty pullback. These operators still reject invalid, unqualified or
nonconverged predictions and malformed seeds. They establish no energy,
boundary, mass or native-helper branch derivative qualification.

`raw_prediction` preserves signed values and unqualified derivative status.
The checked interface distinguishes physical zeros, malformed input, finite
input with nonfinite arithmetic, failed integral refinement, and positive
values outside retained certificates. Empty ordered bins are physical zeros;
reversed or nonfinite limits are invalid. Immutable manifests and caller
mutation cannot shift the compiled certificate.

The literal native `IMDXSec` total is separate: its copied interaction changes
free-electron-bit semantics and its saved adaptive scalar lacks an observable
convergence receipt. Broader kinematics, energy-space projections, other
constants and complete tune closure remain open.

[Low-level source and prior evidence](BARDIN_IMD_PORT.md) ·
[This interface's qualification](../audit/continuous-campaign-2026-11-09/elastic-strange-bardin-tranche/bardin/REPORT.md)
