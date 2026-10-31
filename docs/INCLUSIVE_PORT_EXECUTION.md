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
