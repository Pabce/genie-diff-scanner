# Initial full-port inventory execution

The [P00 evidence](../audit/full-port-execution-2026-10-31/inventory/summary.json)
contains a machine-readable class capability ledger, parameter inventories and
tune registry manifests. This is **configuration discovery**, not new physics
qualification or complete P00 closure. The existing 36-control C12 evidence and
restrictions are unchanged.

The live GENIE commit is `b230cbdd6b35bedcd0725cd0962a9ff57d58d695`.
All 1,149 files hashed by the planning inventory matched before execution. The
new [reference receipt](../audit/full-port-execution-2026-10-31/inventory/reference.json)
also hashes every inspected XML and source file containing lexical parameter
reads. GENIE and the scanner were read-only.

## Delivered ledgers

- [capabilities.json](../audit/full-port-execution-2026-10-31/inventory/capabilities.json):
  all 55 class candidates, family assignments, source identities, independent
  qualification axes, and explicit unresolved concrete domains. The Martini
  class is a source-verified native zero placeholder; EvtLib is total-only and
  remains unimplemented; HNL/nucleon-decay/NNbar dummy classes are excluded from
  inclusive scattering with source anchors. None is counted as a qualified
  physics implementation.
- [tunes.json](../audit/full-port-execution-2026-10-31/inventory/tunes.json):
  43 baseline CMC IDs and 43 unique nested tune IDs, all successfully resolved
  by native GENIE's registry resolver in separate processes. Three duplicated
  `G24_20i_06_22c` directories sit under mismatched parent CMCs; they remain
  directory occurrences, not three invented tune IDs. This follows
  `TuneId::CMC`, `TuneDirectory`, and `CheckDirectory`.
- [source-reads.json.gz](../audit/full-port-execution-2026-10-31/inventory/source-reads.json.gz):
  1,661 lexical read candidates, including 464 optional `GetParamDef` sites and
  183 computed/nonliteral keys. Default expressions are preserved without
  evaluating C++ or claiming runtime activity. Vector/matrix and global/service
  reads are retained; equal names are never automatically shared.
- [xml-declarations.json.gz](../audit/full-port-execution-2026-10-31/inventory/xml-declarations.json.gz):
  18,950 XML leaves with source/line/set identities, including non-registry data.
  The known flux-fragment parse failure remains explicit.

Each `native/<tune>/` directory stores compressed native output, resolved
consumer-specific parameters with winning/shadowed layers, configured list
graphs, exact resolution failures, XML and loaded-image hashes, and an atomic
native receipt. There are 1,515,695 parameter occurrences across the 86 profiles
and 6,536 declarative list graphs; these are deliberately **not** counts of
independent controls or supported interactions.

## Native result and remaining closure

The 86 isolated native exports took 27.54 seconds in aggregate (0.29–0.36 seconds
per export). This measures configuration export only, not prediction throughput
or the later Python provenance processing. A three-profile bounded pilot
preceded the full pass, and its verified checkpoints were reused.

74 default declarative graphs contain unresolved references. In G18/G21 the
missing node includes `genie::AGCharmPythia6Hadro2023/Default`. Unused high-energy
and event-library alternatives retain missing `CommonParamList/HEDIS-SF`,
`HEDIS-PYTHIA` and `EventLib` failures where applicable. See each profile's
`summary.json`; an overall successful registry export does not override these
failures. No nominal or XML-variation tune is marked qualified.

Next P00 work is concrete factory/`LoadConfig` and probe/target interaction
enumeration using the generic oracle, followed by per-family review of optional
defaults, globals, computed keys, asset loading/table-generation dependencies,
build availability, continuous/numerical/discrete roles, units, domains and
sharing. Internal-only microscopic controls stay phase two. Configuration-only
export cannot resolve those questions. The source-reader inventory includes
event/transport code until a dependency review establishes its disposition.

## Reproduction and integrity

```sh
source /Users/pbarham/opt/genie-dev/setup_m5.sh >/dev/null
.venv/bin/python scripts/collect_full_port_inventory.py \
  --output audit/NEW-INVENTORY --all-native-tunes
```

Use `--resume` with the same output to reuse identity-verified native checkpoints.
`--native-tune NAME` selects a bounded pilot; omitting native options performs
static discovery and imports any existing native receipts. Source/XML drift,
binary/runtime identity drift, changed recorded loaded images, corrupted
outputs, or unreceipted partial native artifacts fail explicitly. Each native
process reports progress while active and has a bounded timeout. Processing
outputs are atomic and can be regenerated from the native checkpoint.

Loader-reported images are hashed during post-export processing. macOS dyld
cache paths absent from the filesystem retain null hashes, not fabricated file
identities. The inventory does not claim a reproducible standalone native build
or loaded-asset closure from this metadata alone.

Six focused tests cover missing/misparented tune directories, optional/computed
reads, reference drift, checkpoint corruption and complete class accounting:

```sh
.venv/bin/python -m pytest -q tests/test_full_port_inventory.py
```
