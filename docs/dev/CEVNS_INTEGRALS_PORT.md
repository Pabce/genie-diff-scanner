# Checked Patton CEvNS numerical integration

The original bounded evidence below is retained. The [full heading 15 interface
and qualification](CEVNS_HEADING15.md) extends target, numerical and dispatch
coverage while preserving these reference results.

`models/cevns_integrals.py` adds numerical acceptance to the unchanged
[direct Patton kernel](CEVNS_PORT.md). Its checks compare fixed quadrature rules;
the differences are error estimates, not rigorous bounds or model uncertainty.
This slice does not promote native `CEvNSXSec::Integral`, tune dispatch, or other
coherent models.

`checked_differential`, `checked_integral` and `checked_recoil_bin` return the
shared single-component `Prediction`. The corresponding `assess_*` calls also
return individual moment changes and the density/transfer error estimates.
All APIs preserve the leading component axis `(1, ...points)`; `.total` retains
the point axes and rejects nonconverged results.

The default moment comparison uses 512 and 1024 Gauss nodes and requires all
four positive moments to agree within relative `moment_rtol=1e-8`. That check
is independent of the observable. A form-factor clamp or zero-width bin cannot
hide a badly resolved density integral. A differential prediction compares the
two moment rules at the same coordinate.

An integrated prediction evaluates three rules: `(512,64)`, `(1024,64)` and
`(1024,128)`, where the pair counts moment and Q² nodes. The density error is
the first difference; the transfer error is the second. Their absolute sum
must satisfy `atol + rtol*abs(fine_value)`, with defaults zero and `1e-7`.
Finite Q² and recoil bins retain the raw kernel's exact moving support and
recoil transformation. Values that fail refinement remain available for
diagnosis in `.values`, but have `NONCONVERGED` status and no accepted total.
Malformed numerical tolerances have `INVALID_INPUT` status.

Successful value checks return generic `gradient_status=UNQUALIFIED`; an
underlying undefined derivative remains `UNDEFINED_DERIVATIVE`. Separate
`checked_upper_derivative` applies JVPs to the same three live rules for the
active `nuclear-density-moment-gsl-upper-limit` coordinate. Its independent
`.status` covers only that coordinate. Its error is the sum of the density
and transfer derivative differences, compared with
`gradient_atol + gradient_rtol*max(abs(derivative),abs(value)/scale)`, where
`scale=max(1,abs(upper_multiplier))`; default `gradient_rtol` is `1e-6`.
The value's generic gradient status is unchanged. Second derivatives, phase-two
constants and other coordinate derivatives receive no acceptance claim.

The wrapper executes standalone with JAX/x64. Native GENIE is used only by the
development reference evidence. An
[isolated executable check](../../audit/full-port-execution-2026-10-31/cevns-checked/standalone-v1/receipt.json)
runs compiled values and the checked upper-limit derivative from a temporary
directory with unusable GENIE/XML/PDG paths and empty dynamic-library search
paths; its loaded-image receipt contains no GENIE or ROOT image.
The replay verifies the existing native source,
configuration, binary, loaded-library, input and output hashes before reuse.
The raw CEvNS source remains byte-identical to qualification v5. An AST bridge
verifies that its only general-nuclear dependencies (`Target`,
`density_parameters`, `density`) are unchanged despite subsequent unrelated
histogram improvements.

The [checked replay](../../audit/full-port-execution-2026-10-31/cevns-checked/qualified-v1/summary.json)
uses eight target/upper-limit profiles: He4, C12, Ar40 and Pb208, each at
upper multiplier .2 and 10. It retains 192 native point records in both native
differential measures and 24 independent converged native Q² projections at
E=.01, .03 and .2 GeV. Active upper-limit integral derivatives for C12, Ar40
and Pb208 at .2 use two independent native finite-difference steps, `1e-4` and
`3e-5`, at all three energies. The raw campaign already records all six
supported flavors, native WeinbergAngle inactivity, clamps and support checks.
No native process is rerun for this wrapper.

All replay gates pass. The maximum relative discrepancies are `2.31e-9` for
differential values and `2.55e-11` for native Q² projections. The largest scaled
upper-limit native finite-difference discrepancy is `1.81e-6`, within the
unchanged `2e-6` comparison gate. All 26 original native configuration receipts
are verified. The combined raw/wrapper suite passes 16 tests in5.23s.

The negative control uses a 16-node Pb208 density rule. Both its integrated
value and a clamped-zero differential value must return `NONCONVERGED`.
Focused tests also cover invalid tolerances, leading axes, recoil-bin validity,
separate derivative acceptance and integer-valued continuous upper inputs.
These checks do not prove convergence for arbitrary targets, energies or XML
values; callers must inspect the returned statuses over their requested domain.

Reproduction:

```sh
.venv/bin/python scripts/validate_cevns_integrals.py \
  --output out/cevns-checked-new
.venv/bin/python scripts/validate_cevns_integrals.py \
  --output out/cevns-checked-new --resume
.venv/bin/python -m pytest -q tests/test_cevns_integrals.py tests/test_cevns.py
```

The replay checkpoints each target/profile and gradient target atomically and
releases the shared heavy-compute lock between them. Resume requires identical
processing source, native identity and numerical gates. The archived native
default-moment and native-total discrepancies in the original report remain
unpromoted; this wrapper does not reinterpret those loose numerical profiles.
