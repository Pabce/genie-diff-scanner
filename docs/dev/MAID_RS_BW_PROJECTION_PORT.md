# Developing RSOriginal-width outgoing projection

`models/maid_rsbw_projection.py` composes the explicit stationary physical
map with the unchanged named MAID RSOriginal-width density. Its measure is
d²σ/dEprime dcosθ in GeV⁻³ per free hit nucleon; divide by 2π for per sr.
The physical incident, final and hit masses remain distinct from XML MAID
resonance masses, provider masses and literal BaryonResUtils pole masses.

The absolute Jacobian is `2 M p_in p_out/W`. The complete child density,
including its live RS normalization and native cap, is multiplied once.
Invalid input and unsuccessful child statuses remain failures; the child's
undefined cap/count derivative status is retained. A finite point outside
physical support remains a physical zero. Nonfinite derived invariants from
finite input overflow are unqualified, with the original masking failure and
[guard bridge](../../audit/full-port-execution-2026-10-31/maid/rsbw-projection-overflow-repair-v1/result.json)
preserved. This repair changes only the new wrapper. The older frozen
`maid_projection.outgoing_density` has the same extreme-input limitation
outside its bounded existing receipts and needs a separate coordinated repair.

Source attribution is the GENIE Collaboration, pinned commit
`b230cbdd6b35bedcd0725cd0962a9ff57d58d695`, `MAIDRESPXSec::XSec` and
`KineUtils::Jacobian` for WQ² to Tl/cosθ. The separate native observer calls
both owning measures and exports the actual massive map, cap/support flags
and selected provider identities. Its source is an exact recorded extension
of the accepted width-density observer. No installed GENIE source is edited.

Four independent measure/status tests pass. The source and numerical campaign
are still developing: fresh native outgoing values, all95 XML transport and
four isolated complete operators must finish before this projection is
qualified. The two selected configurations are
`DirectAS-RSOriginal-RSOriginalBW` and
`DirectAS-RSOriginalP33-RSOriginalBW`. Their prior density qualification is
[separate](MAID_RS_BW_PORT.md); it does not itself qualify the new projection.

XML transport is restricted to exact matched E=4 GeV electron p/n states:
the physical map and Jacobian contain none of the 95 represented controls.
Every inherited native stencil must remain bound to the immutable density
seal, actual outgoing payload and directly evaluated outgoing Jacobian.
No physical-mass or arbitrary coordinate derivatives, numerical-interface
crossings, finite bins, nuclear folds or cached-total equivalence are claimed.
