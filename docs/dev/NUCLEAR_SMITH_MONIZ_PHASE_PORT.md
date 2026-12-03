# Smith–Moniz fixed-Q² transfer interval

`models/nuclear_smith_moniz_phase.py` implements the four surfaces and native
max/min intersection in pinned `SmithMonizUtils::vQES_SM_lim`. It preserves
midpoint collapse of reversed intervals. Residual-nucleus mass is explicit,
separate from target, initial/final nucleon and charged-lepton masses. The
regular domain requires kF>0, Q²>0, positive effective nucleon energy and
b=(sqrt(mi²+kF²)−Er)²−kF²>0. This interval does not establish global phase
support or the reaction threshold. The kF=Er=0 branch remains separate.

The linked observer calls the public native utility after ordinary algorithm
resolution. It exports its actual cached masses and nuclear inputs. Narrow
member access supports explicit diagnostic scalar perturbations, with squared
mass caches updated consistently; these are low-level derivative fixtures,
not invented XML parameters. Actual XML/table overrides are tested separately.
GENIE source, ABI, libraries and process-wide PDG data are unchanged.

The accepted [pilot](../../audit/full-port-execution-2026-10-31/nuclear-smith-moniz-phase/pilot-v3/summary.json)
contains 216 native interval comparisons over He4, C12 and Pb208, six
neutrino/antineutrino flavors, three energy/Q² points and four Default/SuSA
and parametrization profiles. Maximum scaled value difference is 8.043e-15;
48 empty intervals retain the native midpoint. These include below-threshold
arithmetic fixtures and do not declare those points physically allowed.

For 18 C12 fixtures, all nine numeric inputs—five masses, kF, removal energy,
beam energy and Q²—and the selected proton/neutron C12 table cells and per-Z
removal XML entry pass two independent native finite-difference steps. The
24 checks have maximum scaled difference 6.435e-8 against a 3e-7 gate.
The controls are tested at the actual exported baseline removal .02 GeV.
This is neither all-target table-gradient acceptance nor full phase-space
qualification. Exact competing-surface and interval ties remain flagged;
ordinary derivatives at those ties are not promoted.

Three independent geometry/domain tests and an isolated 18-point,
nine-input eager/JIT/JVP/VJP check pass. The latter takes .61 seconds and
loads no GENIE or ROOT runtime. The
[independent source review](../../audit/full-port-execution-2026-10-31/review-nuclear-smith-moniz-phase/result.json)
found no algebra or measure issue within this regular branch.

Two validation failures are preserved. The first used a global energy step
that was too large for the E=.2 GeV tau fixture; the native 1/E midpoint
term predicts its truncation error within 7.2e-13 absolute. Only the energy
stencil was refined, keeping model and gate unchanged. The next exposed an
incorrect XML finite-difference center copied from an earlier .025 GeV
density fixture. The observer baseline is .02 GeV; the validator now reads
and asserts that center. Fresh processing evidence reuses immutable native
vectors only after request, settings, executable, output, runtime and XML
identity checks. Pure results were recomputed. Failed checks are not accepted.

The [seal](../../audit/full-port-execution-2026-10-31/nuclear-smith-moniz-phase/seal.json)
locks this scope and its original failures. The new Q² overlap candidate,
threshold minimization, native numerical fallbacks, full totals and complete
tune dispatch remain separate work.
