# Compiled baseline SuSAv2 MEC

`genie_diff_scanner.core.mec.compile_susav2_mec` provides the common numerical interface
for the existing general-target `mec_general` point density and finite
**guard** `(q0,q3)` rectangle. This is an explicit configured family profile,
not a tune resolver, native `MECXSec::Integral`, or full inclusive total.
The original science and source conventions are described in
[GENERAL_MEC_PORT.md](GENERAL_MEC_PORT.md).

The adapter accepts `genie::SuSAv2MECPXSec/Default`, the explicit SuSA proton
Fermi-table records, C12 or Ar40, electrons or signed CC neutrinos, and a typed
inclusive `Interaction` with `process='MEC'`, no hit nucleon and no native
channel selector. Ar40 selects the native Ca40 proton kF record while its
removal energy selects Ar40. The C12 tensor is inclusive; there is no additional
species multiplicity or solid-angle factor. All active removal, scale, kF,
EM cut or CKM coordinates remain in the live parameter mapping. A selected AD
subset does not change that model closure.

The exact manifest fields are `schema_version`, `algorithm`, `configuration`,
`reference_profile`, `parameters`, `selectors`, `assets`, `constants`, and
`profile`. Extra or missing fields are rejected. `selectors` contains exactly
`FermiMomentumTable='SuSA'`, `MECScaleAlg=None`, `QvalueShifterAlg=None` or
`'genie::QvalueShifter/Default'`, and `weak_asset_profile`. A selected shifter
requires an explicit reference PDG charge-exchange Q value and the active
exact-target or default shift coordinate. `profile` records target/probe PDGs,
selected target/reference kF PDGs and `reference_q_value` (`None` if inactive).
`constants` explicitly contains incoming/final masses, alpha and Fermi's
constant. Complete concrete baseline examples are the replay
[fixtures](../../audit/full-port-execution-2026-10-31/compiled-mec/replay-v3).

Only one strict, hashed external tensor is read at construction. No payload is
imported into the repository. EM uses the original `MEC_EM` asset with SHA-256
`3da5eb0dfb8a5965c8b01b8ab64818af39e0ded3bcdd694b4d38f298c4f48cd2`
and `weak_asset_profile='not_applicable'`. The original weak `MEC_FullAll`
asset (`c3532aa17…`) is rejected because its native C++ reader fails on a
subnormal token. It must never yield an apparently valid zero.

Weak construction requires
`weak_asset_profile='explicit_one_subnormal_zeroed_diagnostic_not_nominal_G21'`
and diagnostic tensor hash
`89710cba9d0974c7bd931480a10b73f3bc4711107569dc45aefcf652273fea6f`.
The existing [diagnostic receipt](../../audit/full-port-execution-2026-10-31/mec-general/susa-v1/diagnostic-asset.json)
identifies the one-token edit and proves its interpolation support lies below
the fixed weak Q2 cut. This supports the bounded diagnostic comparison and does
not qualify the original asset, nominal weak prediction or tune.

`MECScaleAlg` is rejected whenever selected, including for points. The optional
W spline/map profiles have distinct topology and derivative contracts; their
existing low-level point or separate integral support is not silently folded
into this baseline adapter. Other MEC families remain separate.

Use the mandatory exact model measure: `mec_general.MEASURE` for
`observable='d2Sigma_dTl_dcostheta'` (GeV^-3 per nucleus per dTl dcos(theta)),
or `mec_general.PROJECTION_MEASURE` for `observable='guard_q0_q3_bin'`
(GeV^-2 per nucleus). Point rows are `(energy,Tl,costheta)`; bin rows are
`(energy,q0_lower,q0_upper,q3_lower,q3_upper)`. The child retains the native
`q3/(E*p_final)` Jacobian, live tensor knots, boundaries and cuts. Conversion
to per-sr units is a separate operation.

`evaluate`, `jacobian`, matrix-free `jvp`, and `vjp` use the ordinary
`CompiledModel` gates. Bins compare rules of order `n` and `2n` for both values
and derivatives. Fixed-rule refinement is a diagnostic rather than a rigorous
error bound. An inactive-cut derivative may be roundoff-sized; callers must
choose a meaningful explicit absolute numerical tolerance. The saved replay
uses `Numerics(order=4, relative_tolerance=3e-6,
absolute_tolerance=1e-12*abs(saved_bin_value))` and retains the original
failure under an overly tight `1e-30` floor. Separate scaled Jacobian/native-FD
checks remain required. Point numerical errors are unassessed (`NaN`).

`raw_prediction` returns the exact refined child's statuses and unassessed
errors. The accepted MEC child currently reports numerical gradient statuses
OK/PHYSICAL_ZERO, whereas the QE child reports UNQUALIFIED; neither is a native
qualification certificate. The wrapper also preserves any UNQUALIFIED raw
status if supplied by a child and separates it from numerical availability.
Missing assets, invalid values, failed refinement and undefined derivatives
are not promoted into usable operator results.

The bounded replay reuses the original sealed science, checking its source,
XML, external assets, executable, loaded images and compressed native outputs.
A narrow source bridge records that `nuclear_general.py` has since acquired
unrelated histogram fixes: its `Target`, `load_fermi_table` and
`table_fermi_momentum` ASTs are identical to the exact original hashed blob.
No original source hash is silently replaced. Production never reads these
audit records or native runtime files; the declared tensor is its only external
science input.

Run the focused tests and replay separately from other heavy work; the replay
holds `out/full-port-heavy.lock` per unit, reports progress every 20 seconds,
atomically checkpoints each result and releases the lock for two seconds
between units. Resume only matching source, fixture and saved evidence hashes.

```bash
.venv/bin/python -m pytest -q tests/test_compiled_mec.py
.venv/bin/python scripts/validate_compiled_mec.py \
  --out audit/full-port-execution-2026-10-31/compiled-mec/replay-v3 \
  --resume-from audit/full-port-execution-2026-10-31/compiled-mec/replay-v2
.venv/bin/python scripts/review_compiled_mec.py \
  --campaign audit/full-port-execution-2026-10-31/compiled-mec/replay-v3 \
  --output audit/full-port-execution-2026-10-31/compiled-mec/review-v1.json
```

Workers start with `python -I`, minimal environment and resolved temporary
HOME/cwd. They audit imports, reads, subprocess attempts and actual loaded
native images. Only the declared hashed tensor is allowed under the native
asset tree. Direct unwrapped batch **values** and compiled interface
value/full-Jacobian/JVP/full-basis-VJP checks are labeled separately; the product
checks explicitly prohibit dense Jacobian construction. The arithmetic review
rebuilds native weighted integrals and both FD steps from the original
compressed output, without importing JAX or launching native science.

The completed candidate passes 20 focused tests and five isolated saved profiles:
C12 EM, Ar40 EM and Ar40 muon diagnostic points, plus Ar40 EM and muon
diagnostic bins. There are 15 point and 12 bin active-coordinate entries across
profiles (eight unique XML coordinates). Maximum scaled differences are
`1.62e-15` for compiled values, `2.19e-14` for saved full Jacobians and
`2.30e-14` for products. The
[arithmetic review](../../audit/full-port-execution-2026-10-31/compiled-mec/review-v1.json)
rebuilds 54 two-step native comparisons, with maximum scaled FD discrepancy
`1.61e-7`. It also reconstructs both native weighted-bin values and their
refinement. There were no new native calculations. The optional shifter is
covered by adapter contract tests; its native science qualification remains the
existing low-level receipt, rather than an additional compiled replay here.
