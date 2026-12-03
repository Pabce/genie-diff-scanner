# EffectiveSF initial-state measure

`models.nuclear_effective` implements the native finite momentum histogram,
resolved binding offset and 1p1h/2p2h channel probabilities. The native source is
GENIE `b230cbdd6b35bedcd0725cd0962a9ff57d58d695`, chiefly `EffectiveSF.cxx`,
`FermiMover.cxx` and `ConfigIsotopeMapUtils.cxx`, credited to the GENIE
Collaboration and Brian Coopersmith. The [existing attribution and local-use
scope](GENERAL_NUCLEAR_PORT.md) applies. No external spectral-function table is
bundled by this slice.

This is a nuclear state measure and channel-dependent binding service. It does
not claim an inclusive EffectiveSF QE cross section, threshold-conditioned
normalization, recoil emission, or tune closure.

## Parameters and native maps

The seven live shape coordinates are bs, bp, alpha, beta, c1, c2 and c3. The
other live inputs are MomentumMax, MomentumCutOff, BindingEnergy, f1p1h and,
when transverse enhancement is enabled, TransEnhf1p1hMod. The eject-second-
nucleon choice and transverse-enhancement switch are discrete. The effective
histogram does not use the FermiMomentumTable inherited by NuclearModelI;
consuming Pauli or scattering algorithms can still depend on that service.

`resolve` preserves the exact native map semantics. All seven shape coordinates
must coexist for an exact isotope or a common inclusive mass-number range.
Incomplete exact-isotope groups fall back to ranges. Exact isotope groups take
precedence, and sorted `(LowA, HighA)` order resolves overlapping ranges. Binding,
fraction and transverse-modifier maps resolve separately. Missing shape data
raise an explicit unsupported error; they do not produce a zero distribution.
The resolver returns each selected key alongside the continuous parameter tree.

The histogram uses the same native fill abscissae and uniform bin measure as the
[general nuclear implementation](GENERAL_NUCLEAR_PORT.md). The .197 momentum
conversion and rounded numerical constants in EffectiveSF are preserved. Every
shape coefficient, normalization and moving bin edge remains inside AD.
The cutoff sets a fill to zero only when its momentum is strictly larger than
the cutoff. The normalized histogram is not the continuous analytic shape.
Negative or nonfinite raw bins, an empty normalization, invalid topology or
invalid numerical inputs produce an invalid histogram with NaN probabilities.

Native binding is the positive selected value, or zero. Native f1p1h defaults to
one if the selected value lies outside [0,1]. A nonpositive transverse modifier
falls back to one; it is ignored when enhancement is disabled. With enhancement
enabled, the 1p1h probability is `min(f1p1h/modifier,1)`, and 2p2h carries its
complement. This probability follows the native channel selector, including its
saturation, and remains independent of momentum. Nonfinite inputs are malformed,
not a valid fallback profile.

`initial_energies` preserves FermiMover's separate channel prescriptions:
`mN - binding - p²/(2*(MA-mN))` for 1p1h, and
`Mdeuteron - 2*binding - sqrt(p²+mOther²)` for 2p2h. When the independent
FermiMover `MomentumDependentErmv` switch (whose native fallback is
`LFG-MomentumDependentErmv`) is selected, its first formula
supersedes both channel formulas. Nuclear, struck/other-nucleon and deuteron
masses are explicit inputs; consumers must use their resolved PDG asset.

## Derivative and qualification scope

Derivatives are rejected at native integer bin-count boundaries, cutoff/fill
crossings, a mass-carrying rounded endpoint, and scalar fallback/saturation
boundaries. Between fill crossings the cutoff derivative is exactly zero;
this is a property of the native finite histogram. A common multiplicative
change in all three c coefficients also cancels from the normalized measure.
These are proven inactive directions, not omitted controls.

The bounded native campaign is recorded under
[nuclear-effective](../../audit/full-port-execution-2026-10-31/nuclear-effective).
It uses public cached `Prob` calls for bin masses. A development-only header
access shim exposes existing scalar getters for binding, f1p1h and transverse
modifier without changing native source, class layout, symbols or libraries.
Fresh processes isolate each registry vector. Exact XML, PDG, source/header,
binary, build-command and actually loaded-image hashes gate cache reuse.

A separate binding reference invokes linked `FermiMover::KickHitNucleon` on a
small explicit C12 event record with the already configured EffectiveSF model.
The fixture bypasses remnant emission and checks the resulting nucleon energy;
it is not an event-production campaign. Both nucleon species, both channels,
and the overriding momentum-dependent switch are covered. Paired binding-only
perturbations retain the same generated momentum and test the −1/−2 energy
slopes independently.

[The final histogram/channel qualification](../../audit/full-port-execution-2026-10-31/nuclear-effective/qualification-v3/summary.json)
contains 75 native configurations. Both nucleon species cover A=2,3,4,12,20,28,
40,56,208, spanning all nine configured mass ranges. Additional cases cover TE
on/off, eject/no-eject labels, an exact isotope, an incomplete isotope group,
overlapping ranges, scalar fallback/saturation, and the rounded-in endpoint.
The maximum absolute bin-mass error is 1.39e-17 (budget 2e-13). All native
histograms independently sum to one within 1e-12.

All 12 resolved C12 coordinates are checked at two native finite-difference
steps, including full bin vectors, p² moment, binding and channel weights.
The maximum scaled derivative error is 2.18e-9 (budget 3e-6). Values for other
mass ranges are checked; their independent derivative promotion beyond the
shared source formula remains separate from these C12 derivative fixtures.
The C12 configuration uses pmax=1.0005 GeV and cutoff=.65037 GeV to stay inside
an integer topology cell and away from cutoff/fill crossings.

[Direct binding evidence](../../audit/full-port-execution-2026-10-31/nuclear-effective/binding-v3/summary.json)
contains 24 native configurations and 288 generated momentum/energy pairs.
The maximum energy discrepancy is 1.12e-16 GeV. Binding-only paired native
finite differences give −1 or −2 as required by the selected source branch.
No cross-section kernel, rejection efficiency or final-state event fraction is
inferred from these initial-state checks. Final source identities were replayed
from verified native artifacts without new native processes.

Unsupported downstream folds and full tune composition remain separate tasks.
The [2D spectral-function assets and joint measure](SPECTRAL_FUNCTION_PORT.md)
now have a separate qualification. SF1d and NuclearModelMap routing remain next.

[Focused tests](../../audit/full-port-execution-2026-10-31/nuclear-effective/focused-tests-v2.log)
cover 32 conditional/effective cases, including compiled rounded-endpoint values,
malformed inputs, map precedence, normalization null directions and native
binding samples. The [bounded timing receipt](../../audit/full-port-execution-2026-10-31/nuclear-effective/timing.json)
records about 38 microseconds warm value and 134 microseconds warm full
12-coordinate Jacobian for the bin vector, binding and channel weights.
Compilation plus first call takes about .048/.070 seconds respectively.
