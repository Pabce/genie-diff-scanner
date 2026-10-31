# Inclusive port execution, 2026-10-31

Implementation is active on `codex/g21-audit`; the [full plan](FULL_GENIE_PORT_PLAN.md)
remains the scope contract. Infrastructure, implementation, native values, gradients
and tune closure have separate states. Existing C12 physics and its 36-control
fit API are unchanged.

The [initial identity](../audit/full-port-execution-2026-10-31/initial-identity.json)
verifies GENIE `b230cbdd6b35bedcd0725cd0962a9ff57d58d695`, preserves its unrelated
working files and hashes local libraries/build inputs. GENIE and genie-xsec-scan
are read-only. The [task queue](../audit/full-port-execution-2026-10-31/task-queue.json)
and [resume note](../audit/full-port-execution-2026-10-31/RESUME.md) identify owners,
partial states and next actions. Family evidence adds narrower identities and
explicit source/asset dependencies; the initial identity is not qualification.

## Integrated slices

- [Inventory](FULL_PORT_INVENTORY.md): 55 class dispositions, optional reads and
  86 native registry exports under verified tune/CMC/base precedence. The first
  base-first GXMLPATH pass is preserved as an unpromoted diagnostic. The corrected
  pass checks 21,416 XML selections; 69 default graphs retain unresolved references.
- [Elastic form factors and free EM](ELASTIC_PORT.md): six elastic and three axial
  providers at recorded native points, 133 consumer/key derivative coordinates;
  direct Rosenbluth/BBA07 has 39 active XML columns, native support checks and
  independent Q²-bin integrals. This is not all P10/P11 or full G21 tune closure.
- [Conditional nuclear measures](GENERAL_NUCLEAR_PORT.md): LocalFGM/SRC and BR
  histograms, binding/density services and selected joint removal branches; 61
  native cases. General radial folds and the MB replacement remain unqualified.
- [Patton CEvNS](CEVNS_PORT.md): direct-model neutron-density moments, recoil/Q²
  measures and integrals under a tightened native numerical profile. Native
  default moment/total settings are explicitly unpromoted.
- [Leptonic channels](LEPTONIC_PORT.md): all six NuElectron flavors and IMD
  annihilation, including native-y and recoil-bin measures, XML derivatives and
  the distinction between full raw support and native total-provider bounds.

The [build inventory](../audit/full-port-execution-2026-10-31/build-availability/summary.json)
checks the same ROOT dictionary lookup used by AlgFactory: 79/90 inventoried
cross-section/dependency classes have dictionaries. The other 11 are exact
reference-profile blockers, including the optional dark-scattering families,
event-library provider and several placeholders. Dictionary presence alone is
not concrete LoadConfig or runtime qualification. Generic driver pilots also
retain the G18 CEvNS configuration failure separately from direct Patton evidence.

The original [253-test C12 regression](../audit/full-port-execution-2026-10-31/c12-regression-v1/summary.json)
passes in 261.87 seconds with unchanged original source/test identities. Its
runner owns the single heavy-compute lock and atomically checkpoints test items.
Family tests and native fixtures are additional, not replacements for these gates.

`core.elastic.compile_free_elastic` consumes the standalone
[BBA07 manifest](../config/free-elastic-bba07.json) and provides values, a selected
Jacobian and matrix-free JVP/VJP. Unknown controls, selectors, probes and targets
fail explicitly. The direct e± free-target profile is separate from native G21
hybrid dispatch: the current G21 positron/free branch resolves to SuSAv2 and
fails its process predicate. The integrated e− proton values agree with the
independent generic driver/hybrid oracle at three points.

```sh
.venv/bin/python examples/free_elastic.py
.venv/bin/python examples/free_elastic.py --neutron --positron
```

These examples use only JAX and the manifest. Their qualification remains the
recorded points/configurations, and the new wrapper has no production-throughput
claim. Existing C12 adapters and all 36 fit controls remain unchanged.

## Shared contracts (P01)

`diff_xsec.core` provides immutable interaction, target, current, parameter, asset,
measure and capability metadata plus JAX-compatible numeric results. Parameter
identity includes consumer, resolved source layer, key and vector element.
Unsupported/unresolved/discrete derivative coordinates fail before AD. Varying an
asset-construction dependency requires a live builder. Qualification declarations
require a domain and receipts independently for values, gradients, projection and
performance.

`complete_total` accepts only finite valid values for every requested component.
Physical zero cannot conceal missing/unsupported physics. The C12 result adapter
preserves valid nonsmooth values while marking their derivatives undefined; the
existing implementation is unchanged. Free elastic support is an analytic delta
measure; total-only providers have no fabricated differential coordinates.

## Generic development oracle (P02 initial slice)

`reference/inclusive_oracle.cxx` constructs native drivers for explicit tune,
generator-list, probe, target and energy requests. It exports interaction strings,
root and selected hybrid registries, XML search paths, resolved XML and loaded
images. Scoped, typed overrides must exist and are applied before construction.
Each vector uses a fresh process. No skip-kinematics/free-nucleon bits are set.

Review caught that the service-level EM cut override does not update the pinned
legacy reader used by Rosenbluth and SuSAv2. The oracle now rejects any requested
cut that disagrees with that reader and records the requested/applied values.
Custom legacy cuts require an explicit compatible common-registry/overlay
profile; an unapplied override is never accepted as a physics change.

Coordinates currently supported are `Q2`, `y`, `WQ2`, `xy`, `Tlctl` and native
`total`, with explicit WQ2/xy transformations. Others fail. The pinned hybrid
forces `kPSQ2fE` on mapped free branches: conflicting requests are rejected,
not relabeled. Native zeros remain unclassified until family support checks.
Placeholders, total-only providers and dummy classes retain explicit dispositions.

The Python runner hashes request/source/library/config/asset inputs, reports
periodic progress, preserves failed attempts, atomically checkpoints completed
cases and verifies receipt/output hashes on resume. Declared dependencies are
not automatic transitive closure. Baseline runs reject ambient GXMLPATH/reweight/
particle-table overrides. Optional keys absent from registries need direct-model
fixtures or a future reviewed insertion API. The adapter does not certify dynamic
read activity or replace family-specific adapters.

The initial generic runner omitted the actual PDG catalogue directory from its
identity. [Post-review evidence](../audit/full-port-execution-2026-10-31/oracle/post-review/checks.json)
fixes this with the native catalogues, configured candidate and ROOT fallback,
and verifies both the nominal case and rejection of an unapplied 0.2-GeV² cut.
Earlier generic receipts remain diagnostic evidence with that identity gap.

```sh
python3 scripts/build_inclusive_oracle.py
source /Users/pbarham/opt/genie-dev/setup_m5.sh
unset GXMLPATH GENIE_REWEIGHT GENIE_PDG_TABLE
.venv/bin/python scripts/run_inclusive_oracle.py REQUEST.json --output NEW_CASE_DIR
# Identical, hash-verified completed case:
.venv/bin/python scripts/run_inclusive_oracle.py REQUEST.json --output NEW_CASE_DIR --resume
```

The [pilot checks](../audit/full-port-execution-2026-10-31/oracle/pilot-checks.json)
cover free-proton EM and muon-neutrino electron values, the hybrid measure guard,
four fresh scale-override processes at two FD steps (maximum relative error
5.21e-14), and verified resume. These are infrastructure tests, not full physics
qualification. The first enumeration predates final branch metadata and remains
historical pilot evidence; current cases carry their own identities.

Remaining P02 work: other coordinate contracts, dynamic helper/read closure,
optional-key fixtures, generic projection/refinement and remaining build profiles.
Native total integrators are exposed without asserting equivalence to all
standalone inclusive projections.
