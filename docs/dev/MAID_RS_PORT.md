# MAID RS helicity dependency

The pure `maid_rs_helicity` module reproduces pinned GENIE
`b230cbdd6b35bedcd0725cd0962a9ff57d58d695`
`MAIDHelicityAmplModelEMp/n` RSOriginal and RSOriginalP33 constructions.
GENIE Collaboration source pointers are retained in the module and observer.
The existing longitudinal convention is unchanged.

The sealed evidence is
`audit/full-port-execution-2026-10-31/maid/rs-helicity-seal-v1/seal.json`.
It covers proton/neutron RSOriginal, P33 RSLab and P33 QStar profiles:

- 1,296 native points: 18 resonance labels, W=1.1/1.5/2.1 GeV and
  Q²=0/.1/1/3 GeV². Maximum scaled amplitude difference is 5.59e-16.
- Five represented scalar controls in each profile, two native centered
  derivative steps per control. All 60 comparisons pass the fixed 2e-6 gate;
  maximum scaled difference is 1.82e-7.
- Four focused tests and six isolated value/JIT/JVP/VJP proofs, including exact
  native availability-flag checks. The proofs have no native runtime, source
  reads, subprocesses or loaded native images.
- 126 immutable native configurations / 27,216 native rows, active XML
  namespace, resolved nested providers, runtime-image hashes and verified
  archive members are retained. Independent source review is `0a07e193`.

The represented controls are `DeltaMass`, `RSVectorMass`, `RES-Omega`,
`RES-Zeta` and `RSOriginalPhase`. Full RS uses vector mass and Omega; its
DeltaMass, Zeta and phase columns are natively inactive. P33 uses DeltaMass,
vector mass and phase, with inactive Omega/Zeta columns checked separately.
These are local XML partials at the saved positive-parameter profiles.

Full RS has its own vector-factor exponent and uses a separate native
BaryonResUtils pole mass in its AS normalization. The P33 provider uses its
own configurable DeltaMass, which must remain distinct from the density
model's resonance mass. P33-only providers preserve unavailable-zero states
for other resonances. Their RSF components can remain available when the AS
real-photon normalization vanishes, matching native behavior.

The module imports only the shared `Amplitudes` result and `kcm` primitive
from the ordinary MAID provider module. Inclusion of that source dependency
does not qualify its still-running ordinary-provider XML campaign.

Raw derivative statuses remain UNQUALIFIED. This evidence does not certify
Q²/energy/mass derivatives, real-photon boundary derivatives, singular parameter
domains, other MAID fit namespaces/aliases, a cross section, nuclear fold,
cached/fresh total or tune composition. The separate RS density implementation
has a bounded value pilot; its XML campaign is still in progress.
