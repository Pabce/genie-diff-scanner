# Massless NLO component-operator dependency

`models/apfel_zm_operators.py` assembles APFEL 3.1.1's four individual
massless NLO components from explicit coefficient inputs. The interface is

```python
assemble(nlo_coefficients, alpha_s, q2, parameters,
         nf=..., current="CC" or "NC", target="proton" or "neutron",
         probe_sign=1 or -1, operator_storage="continuous" or "float32")
```

The five columns are the order-one C2-quark, C2-gluon, CL-quark, CL-gluon,
and C3-quark coefficients. Their input shape is `[N,5]`, with N=intervals+1
including the explicit terminal slot. The caller owns coefficient
construction and SC storage; this module does not round or cache that input.
The LO delta is added only at displacement zero. The result shape is
`[N,4,14,3]`: displacement, h=3..6 (light/charm/bottom/top), evolution PDF
basis 0..13, and F2/FL/xF3. The public structure functions do not use the
separately rounded summed h7 operator, so it is not returned here.

All thirteen EW consumer inputs are explicit: nine CKM amplitudes `Mud`
through `Mtb`, `Sin2ThW`, `MassW`, `MassZ`, and `Rho`. The effective angle
uses the native Rho branch. NC output retains the APFEL propagator charge
normalization; the later GENIE normalization belongs after the component
accessors. The source formulas preserve the nf-dimensional NC projection,
six-flavor CC pair grouping, target V3/T3 sign, and neutrino sign. `nf` is
an explicit discrete selector; threshold routing belongs to the caller.

The `float32` policy narrows each native grouped operator entry and widens
it for double downstream arithmetic. It does not round CKM-pair terms
before their group sum. Its custom tangent is NaN: ordinary narrowing AD
must not silently act as a straight-through derivative. The continuous
policy keeps the same expressions without operator narrowing. Both return
raw unqualified gradient status; no whole-grid, construction, or observable
derivative is certified by this layer.

The native observer in `reference/apfel_zm_operators.f` initializes a fresh
small APFEL ZM-VFNS configuration, injects five coefficient columns into
native float32 SC arrays, calls the unchanged `ComputeDISOperators`, and
exports individual components plus SC readbacks. This is an explicitly
identified dependency test, not a HEDIS tune or generated coefficient table.
Static linkage avoids the Darwin COMMON-storage mismatch found in earlier
grid observer work. Actual loaded library identities are recorded.

The 45-configuration campaign matches 68,040 widened float32 entries
exactly as numerical values. Nonzero entries are bit-identical; signed
zeros can differ. The original receipt field `literal_bitexact` used
`numpy.array_equal`, so the preserved zero-sign erratum and independent
seal distinguish numerical equality from bitwise equality. The continuous
expressions differ from the rounded values by
at most 5.86e-8 relative to each entry (with the recorded 1e-14 floor),
consistent with the separate rounding policy. Four analytic tests pass,
covering physical CC pair identities, NC inactive-singlet projection,
explicit quantized-AD rejection, and invalid-input precedence. Four isolated
native-free executions also preserve the native values and pass continuous
JVP/VJP duality checks; those are AD self-consistency checks. P10's separate
source review found no algebra or indexing defect. The value campaign
covers nf=3..6, both currents, both targets and both signs, plus a separate
variation of each of the thirteen EW controls. Four initial pilot receipts
were reused after exact source/runtime/configuration checks. No native derivative, PDF/SF
convolution, or NLO observable promotion is made here.

Source derivation:
`audit/full-port-execution-2026-10-31/review-hedis-nlo-contraction/CONTRACTION.md`.
Verified receipts: `audit/full-port-execution-2026-10-31/hedis-operators/seal.json`;
the campaign, standalone proof and zero-sign erratum are in that directory.
The APFEL source, version and GPLv3 attribution are recorded in
`docs/dev/HEDIS_NLO_PRIMITIVES.md` and the linked source derivation.
