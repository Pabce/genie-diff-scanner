# Literal P33 Paschos–Lalakulich diagnostic profile

`models/res_p33.py` transcribes the pinned GENIE
`P33PaschosLalakulichPXSec.cxx` equations into pure JAX. It returns the
stationary W/Q² density in GeV^-5 per selected scattering center, with an
explicit integer species factor for a nuclear target. This does not include
a nuclear-state distribution, binding or momentum convolution.

The explicit diagnostic profile now has scoped native point, XML, outgoing
projection and supported-box evidence below. General raw gradient status
remains UNQUALIFIED. No stochastic native total, arbitrary bin or named-tune
closure is promoted by its presence.

The unmodified advertised `Default` fails factory construction because its
XML references `genie::BaryonResDataPDG/Default`, which cannot instantiate in
the pinned runtime. The owning P33 formula never reads that child, but the
algorithm factory still instantiates it. Supplying only the additional
FermiConstant and XSec-Integrator dependencies also fails on that child.
Both failed processes are retained in `weak-res/p33-construction-v1`, along
with the original observer and compressed binary.

The separate observer profile `ExplicitNoLegacyChild` removes that unresolved
unused child and explicitly supplies FermiConstant from `CommonParam/WeakInt`
and `genie::RESXSec/Default`. Its resolved registry, XML precedence and loaded
runtime are recorded. That diagnostic completion is not the advertised
configuration and does not establish tune routing.

All four continuous model reads are explicit parameters: `FermiConstant`,
`RES-Ma`, `RES-Mv` and `CabibboAngle`. Optional `TurnOnPauliSuppr` and
`running-gamma` are static selectors. The width selector preserves native
substring precedence: Hagiwara wins over Galster; an absent or unrecognized
string uses Paschos. Resonance mass/width, charged pion and muon masses,
phase-space constants and the fixed optional Pauli Fermi momentum are
separate numerical inputs. The first declared domain requires positive Ma,
Mv and constants; low-level parameter extensions need separate evidence.

Several unusual native choices are intentionally visible:

- The vector dipole denominator uses RES-Ma, while its additional pole uses
  RES-Mv. No source typo correction is applied.
- Every current, flavor and neutrino sign uses the constant muon mass in the
  response contraction, with the same W3 sign. Ordinary phase-space support
  still uses the interaction's actual final-lepton mass. The native
  ValidProcess predicate returns true unconditionally; this port explicitly
  restricts its interface to the six weak probes and p/n targets.
- The response always uses P33(1232) and the literal structure-function factor
  three. No additional isospin or antineutrino correction is inferred.
- A free PDG target has native Z=N=0. Unlike most elementary models, this
  implementation returns a per-hit value only when kIAssumeFreeNucleon is set;
  otherwise its final species multiplication makes finite free responses zero.
  The observer exports actual counts and the flag. The pure count is explicit,
  including zero, and undefined native NaN times zero remains NaN.
- Optional Pauli suppression uses qF=0.160 GeV, regardless of target. Its
  strict branch comparisons leave certain exact joins at zero. Those native
  jumps are preserved and are outside ordinary derivative qualification.
- The charged-pion PPiStar square root can be undefined in part of the generic
  RES phase space. A native undefined density remains NaN/UNQUALIFIED, rather
  than being converted into physical zero.

The five W1–W5 polynomial assignments are retained term-for-term in native
order. The source-transcription record under `weak-res/p33-source-plan-v1`
identifies the owning source and exact extracted arithmetic block. Authorship
remains with the GENIE Collaboration, Costas Andreopoulos and the model code
by Olga Lalakulich. GENIE and scanner sources are unchanged.


## Bounded native qualification

The [P33 seal](../../audit/full-port-execution-2026-10-31/weak-res/p33-seal-v1/seal.json)
qualifies six explicit selector profiles: Paschos, Hagiwara and Galster
running widths, each with Pauli suppression off/on. The 768-row point matrix
covers all six signed neutrino flavors, both hit species and currents,
interior/below-threshold states, actual nuclear counts and the unflagged free
zero-count behavior. Native undefined rows are retained as dispositions, not
accepted finite predictions. Maximum finite-row relative error is 8.08e-16.

All four model XML coordinates pass two native central-difference steps on
408 positive interior rows across those profiles. The maximum scaled error
is 1.11e-7 against the fixed 2e-5 gate. These are local parameter derivatives;
internal masses, widths, qF, arbitrary geometry and exact physical joins are
not promoted. Point counts and the explicit assume-free flag are exported
and asserted against actual native target metadata.

`models/res_p33_observables.py` provides the stationary outgoing map with
`|∂(W,Q²)/∂(Eprime,cos)| = 2 M E pprime/W`, using the physical hit mass and
actual final-lepton mass. Its density is GeV^-3 per unit cosine; divide by
2π for per steradian. The 144 native projected points cover all six probes,
both currents and nucleons across all six selectors, at E = 2 GeV or 8 GeV
for tau. Maximum relative discrepancy is 2.92e-14.

The separately named `supported_box` integrates an explicit user rectangle
W ∈ [1.1,1.6] GeV and Q² ∈ [0.01,1.2] GeV², intersected with native support.
Its declared W lower bound must be at or above the charged-pion threshold.
The 24 accepted boxes comprise four states for each selector: E = 2 GeV
muon neutrino/proton CC and antineutrino/neutron NC, and E = 5 GeV tau
neutrino/neutron CC and antineutrino/proton CC. The counted neutron NC and
proton antitau cases use C12 multiplicity six. Results are GeV^-2 with the
explicit scattering-center normalization.

Independent native deterministic box quadrature agrees within 9.61e-15.
The pure 24/32 → 40/48 rules change values by at most 7.07e-10 and scaled
XML gradients by 1.56e-9. All four XML coordinates at two native steps pass
for every selector, with maximum scaled error 1.03e-7. The initial tau-box
refinement failure is preserved; live W partitions at fixed-Q² lepton-support
crossings resolve it. Independent constant-density/CM geometry tests and
[the source review](../../audit/full-port-execution-2026-10-31/review-res-p33-observables/w-panels-followup.json)
verify the added partition geometry without changing density or support.
Twelve focused tests and eight isolated native-free value/JIT/JVP/VJP cases
pass across the point and observable modules.

## Full total remains unsupported

The [native disposition](../../audit/full-port-execution-2026-10-31/weak-res/p33-total-disposition-v1/result.json)
records E = 2 GeV, W = 1 GeV, Q² = 0.2 GeV² states accepted by both native
predicates but returning NaN, including zero-count NaN. The charged-pion
square root is negative on an open part of that generic RES domain.
The actual numerical `RESXSec/Default Integral` was not run: no numeric
value, convergence, failure, error or status is inferred for it. The
supported user boxes neither repair that full domain nor substitute for a
full native total. Arbitrary boxes, Pauli discontinuity ties, nuclear-state
convolutions and advertised/tune routing remain outside this seal.
