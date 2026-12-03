# ReinSehgalSPPPXSec native disposition

Reviewed 2026-11-02 against GENIE `b230cbdd6b35bedcd0725cd0962a9ff57d58d695`.
The native advertised profile remains **unresolved**, and its no-skip physical
cross section is **not qualified**. This is an explicit native-route disposition,
not a newly completed physical-model port.

The [saved-evidence review](../../audit/full-port-execution-2026-10-31/res-spp-disposition/source-review-v1/review.json)
rechecked all 102 identity file hashes without mismatch, then read back the
existing 504 predicate rows and 378 diagnostic composition comparisons. No new
science was run. There are 126 no-skip rows and 126 skip-both diagnostic rows;
the remaining rows enable only one check bypass. The native parent accepts the
exclusive SPP process, but its generic kinematic check rejects the supplied SPP
states. Its actual RS child rejects the unchanged `kScSinglePion` process;
`ReinSehgalRESPXSec::ValidProcess` requires `IsResonant()` and a known resonance.
Only bypassing both checks produces the positive diagnostic results.

The advertised Default additionally fails native construction because the
selected RS/Default configuration does not resolve required
`UsePauliBlockingForRES`; the saved diagnosis also records its missing child
integrator. The explicit real RS/NoPauli child selector repairs construction,
but leaves the SPP/RES process mismatch intact.

The existing pure `res_spp.compose` helper preserves ordered resonance lists
(including duplicates), native PDG Nπ branching fractions supplied explicitly,
and channel isospin weights. A selected listed resonance bypasses branching
and isospin multiplication; an unlisted selected resonance returns zero.
An unselected request sums weighted children. The 378 saved comparisons check
that arithmetic with real native child values only under the diagnostic check
bypasses. They do not establish physical SPP routing, full XML-coordinate
closure, finite integrals or owning total semantics.

A provider that explicitly constructs valid RES child states and composes their
physical densities could be developed under a separately named compatibility
profile. It would change the routing contract and could not certify the
unaltered native parent. No such provider or native source repair is included
in this review. GENIE, the scanner, existing seals and C12 remain untouched.
