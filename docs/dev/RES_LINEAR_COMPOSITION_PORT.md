# Physical RES linear composition

The `res_linear` module composes the actual named native
`XSecLinearCombinations/RESXSec` children, in order:
`ReinSehgalRESPXSec/NoPauliBlock` and
`BergerSehgalRESPXSec2014/NoPauliBlock`. Its point measure is
`d²σ/(dW dQ²)` in GeV⁻⁵ per free stationary hit. The result carries a leading
component axis, so `.total` preserves the point axes.

The parent coefficients are live, and `Normalise` is a discrete option. Each
required child executes at zero coefficient; the native differential support
mask and ordered coefficient sum are retained. Malformed inputs, unsupported
numerical cells and physical zeros remain distinct. Raw numerical errors are
unknown (`NaN`) and raw gradients remain unqualified; bounded validation
receipts describe the tested parameter domain.

Two bindings are explicit. The three normalization-width coordinates are
shared because native `BWNorm` caches by resonance alone, regardless of those
width arguments. The reference runs in a fresh process and primes that cache
with the identical child widths. Pure normalization nodes and values remain
live; fixed Simpson counts and unchanged pion-interface cells are checked at
every finite-difference point. The NC proton/neutron helicity algorithms use
their pinned Default factory objects, with one shared angle. RS's optional
helicity selectors are fixed by the recorded configuration namespace; this
profile does not interpret arbitrary selector replacements. Other child
controls occupy independent RS and BRS namespaces even when defaults coincide.

The [independent source review](../../audit/full-port-execution-2026-10-31/review-res-linear/source.json)
found no issue within these restrictions. The
[native point pilot](../../audit/full-port-execution-2026-10-31/composition-res-linear/pilot-v1/summary.json)
checks 248 rows across nominal, normalized, independently changed child-control
and zero-weight profiles. Nominal rows cover all 18 resonances with selected
signed-muon CC/NC channels at 5 GeV, plus explicit outside-support zeros.
The maximum relative discrepancy is 2.85×10⁻¹⁴.

The [all-XML campaign](../../audit/full-port-execution-2026-10-31/composition-res-linear/XML-v1/summary.json)
passed 94 two-step finite-difference checks for the two recorded normalized
CC/NC profiles with coefficients `[0.7,1.3]`: 24 and 23 represented scalar
occurrences respectively, evaluated at 16 points per current. Maximum scaled
native derivative discrepancy is 2.64×10⁻⁸ against the unchanged 3×10⁻⁵ gate.
Widths and the shared NC angle count once per profile; each child rate and
form-factor control remains separate. Locally zero W-cut partials do not make
Wcut globally inactive.

Both [isolated executions](../../audit/full-port-execution-2026-10-31/composition-res-linear/standalone-v1/summary.json)
checked values, JVPs and every component of the 24/23-coordinate VJP arrays,
with native-library imports, reference reads and callbacks prohibited. The
[bounded seal](../../audit/full-port-execution-2026-10-31/composition-res-linear/seal-v1/seal.json)
verifies 194 native vectors containing 3,288 rows, the resolved XML namespace,
loaded libraries, saved operator arrays and three focused tests. Completed raw
attempts are retained as lossless gzip with round-trip hashes; canonical native
caches and request identities are unchanged.

This package does not qualify the parent's native `Integral`, unequal child
normalization widths, arbitrary first-use cache histories, moving Simpson
topology, exact massive angular endpoints, alternative helicity providers,
tau-table composition, nuclear convolution, outgoing-lepton projection or a
complete tune. Native `Integral` calls all child totals unconditionally and
needs its own physical and numerical closure.
