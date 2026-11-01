# MAID RSOriginal Breit–Wigner profiles

The pure `models/maid_rsbw.py` layer implements the named native MAID density
with the separate RSOriginal line shape. Its bounded evidence covers the
`DirectAS-RSOriginalBW`, `DirectAS-RSOriginal-RSOriginalBW` and
`DirectAS-RSOriginalP33-RSOriginalBW` configurations resolved under
`G21_11m_00_000`. It does not qualify the full MAID family.

The owning sources are pinned GENIE `b230cbdd6b35bedcd0725cd0962a9ff57d58d695`'s
`MAIDRESPXSec::BreitWignerRSOriginal`, `PassRSNativeWCut`,
`BaryonResUtils::BWNorm` and `BWFunc` (GENIE Collaboration). The exact pinned
commit is recorded in each runtime identity; the implementation preserves
ordinary BWL normalization for Delta and non-Delta, while Delta's differential
line uses the native radiative width. BaryonResUtils pole masses/widths remain
separate literal inputs from the XML MAID resonance masses used by the
convention correction. MAID's mutually exclusive resonance-index caps remain
separate from the ordinary RS cross-section cap logic.

The result is `d²σ/dW dQ²` in GeV^-5 per hit nucleon. Production is pure JAX/x64
and takes explicit resolved controls, provider inputs, constants and the
nominal native Simpson count. Normalization nodes and upper limits remain live
under AD. A count mismatch is unqualified; exact count/cap ties carry an
undefined-derivative disposition. The native observer starts a new process per
immutable vector, so this is a fresh-configuration normalization profile. It
makes no claim about changing width controls after native cache initialization.

The [bounded seal](../audit/full-port-execution-2026-10-31/maid/rsbw-seal-v1/seal.json)
checks 312 native density points and their uncapped line shapes: free proton
and neutron, electron beam at 4 GeV, 13 resolved resonances and four W/Q² points
per target. Maximum scaled value discrepancy is 9.04e-15. All three width
controls pass two native finite-difference steps for all three configurations,
18 comparisons with maximum scaled discrepancy 1.73e-8. Three focused tests and
six isolated native-free value/JIT/JVP/VJP processes pass. The
[independent source review](../audit/full-port-execution-2026-10-31/review-maid-rsbw/source.json)
checks the normalization, correction and composition contracts.

An earlier coarse width stencil crossed a pion interface at a Simpson node,
even though the Simpson count stayed fixed. Its failed output is retained in
[the mesh-stencil record](../audit/full-port-execution-2026-10-31/maid/rsbw-width-mesh-stencil-v1/source-bridge.json).
The accepted stencil keeps both pion-interface cells and the native count
unchanged, with the original acceptance gate. No derivative qualification
extends across those numerical interfaces.

All remaining continuous consumer controls are represented by the development
mapping: 431 for the ordinary-helicity profile (383 regular candidates and 48
provider-availability boundary exclusions), and 95 for each RS-provider
profile. The bounded seal above qualifies only the three width controls.
Separate full-coordinate native campaigns remain in progress. Outgoing
projections, finite bins, totals, nuclear folding, additional convention
selectors and arbitrary boundary derivatives remain open. General raw
gradient status stays unqualified.
