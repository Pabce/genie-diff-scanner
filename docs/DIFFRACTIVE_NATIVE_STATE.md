# Rein diffraction: native state-history blocker

The pinned `ReinDFRPXSec`/`DFRXSec` path cannot yet be treated as a stateless
native integral oracle. A bounded fresh-process diagnostic demonstrates that
its density can depend on the previously sampled point. No GENIE/scanner file
was modified, and this work does not supply or promote a replacement total.

For a valid free-proton ion target `1000010010`, hit proton `2212`, probe `14`,
E=3 GeV, x=0.2, y=0.3, |t|=0.2 GeV², the native d³σ/dxdy d|t| is
`9.851164446166254e-12` GeV⁻⁴ in a fresh interaction. After evaluating the
forbidden point x=0.01, y=0.95, |t|=0.2 on the reused interaction, the same
requested point returns exactly zero. Repeating that requested point immediately
returns the original positive number exactly. All four tested cases show this
pattern. The adapter exports A=Z=1 and `ValidProcess=true`; no skip bits are set.

The source explains the result:

- `KPhaseSpace.cxx:424` obtains `Q2Lim_W()` before updating stored W and Q² from
  the current x/y. Its W lookup preferentially uses any already stored W.
- `KineUtils.cxx:1115` implements that stored-W preference.
- `GSLXSecFunc.cxx:375` implements the reused DFR integrand: it changes x/y/t,
  calls the model, and does not clear the previous W.
- `Kinematics::Setx/Sety` update their own entries without invalidating W.

Thus the total integrator's rectangular sampling can encounter an ordinary
forbidden sample and carry its W into the next point's Q² limits. The diagnostic
establishes this local state defect; it does not quantify an event-sample bias
or the integrated error for a particular native quadrature sequence.

Evidence is in `audit/full-port-execution-2026-10-31/diffractive/history-v2/`.
The preserved first attempt in `history-v1` supplied target PDG2212, which this
native Target constructor rejected to A=Z=0. Those initial zeros establish no
physics or history conclusion; its explicit invalid-target diagnosis is retained.
The corrected run uses the native free-proton ion identity.

A separately labelled fresh-state direct-density profile is still possible.
A complete native-total claim requires resolving the native state contract;
a pure implementation must not silently reproduce query-history artifacts as
physics. The default DFRXSec total remains explicitly unqualified. Work continues on
a separately identified fresh-state or caller-preupdated W/Q² profile; that
profile can represent the intended current x/y/t support without importing
the history artifact. The full P16 scope remains active. Other coherent
algorithms are unaffected by this particular DFR wrapper path.

Two separate XML consumers also matter for any later DFR closure:
`KPhaseSpace::GetTMaxDFR` reads and process-caches CommonParam[Diffractive]'s
`DFR-t-max`; `DFRXSec` independently reads its own resolved `DFR-t-max` for the
integration rectangle. `DFR-Ma` and `DFR-Beta` are the differential model's
continuous controls. These consumers cannot be silently tied by a generic
parameter alias. Native defaults currently coincide but scoped overrides need
separate readback and fresh processes.
