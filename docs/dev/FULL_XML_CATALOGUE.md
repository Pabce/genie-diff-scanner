# Full source-backed XML catalogue

The heading-2 deliverable catalogues the pinned inclusive configuration surface
at GENIE `b230cbdd6b35bedcd0725cd0962a9ff57d58d695`. It separates source reads,
stored registry entries, XML declarations, resolved suppliers and consumer fit
identities. Catalogue acceptance does not qualify a cross section, gradient,
target range or full tune.

The current [reconciliation](../../audit/heading-closure-2-14-18-2026-11-10/heading02-xml-catalogue/reconciled-v3/summary.json)
accounts for all 86 pinned configurations and all 12,019 factory/helper
configurations from the accepted runtime inventory. There are no unresolved
provenance records or missing factory configurations. The full heading is independently accepted in the
[heading-2 acceptance record](../../audit/heading-closure-2-14-18-2026-11-10/heading02-xml-catalogue/acceptance.json).

| Count | Meaning |
| --- | --- |
| 18,950 | Original XML leaf declarations, including registry and non-registry data |
| 1,953 | Source call candidates, each with a pinned disposition; these include framework and excluded event-only calls |
| 37,200 | Tune/consumer occurrences, including helpers and configuration failure records |
| 1,471,360 | Expanded source-read/binding occurrences, including repeated tune/consumer reads and optional defaults; **not distinct fit parameters** |
| 913,681 | Stored registry occurrences classified separately from direct reads |
| 4,472 | Fermi-momentum table leaf occurrences: 52 source leaves across 86 tunes |
| 733 | Original typed native getter comparisons across 16 concrete consumers |

The source classifications comprise 625 continuous-physics reads, 342 discrete
selectors, 92 numerical settings, 16 inactive controls, 10 external-asset reads,
37 configuration-structure reads, 163 framework mechanisms, 666 calls outside
inclusive scope, and two non-registry object lookups. These are read counts,
not independently tunable coordinates.

## Inspecting an exact consumer

The metadata reader requires no GENIE, ROOT or JAX runtime. It verifies the
index, selected tune payload and receipt, and source-review snapshot before
returning records. From the repository root:

```bash
.venv/bin/python -m genie_diff_scanner.parameters.catalogue_query \
  --root /Users/pbarham/opt/diff-xsec \
  --index /Users/pbarham/opt/diff-xsec/audit/heading-closure-2-14-18-2026-11-10/heading02-xml-catalogue/reconciled-v3/catalogue-index.json \
  --tune G21_11a_00_000 \
  --consumer genie::BergerSehgalFMCOHPiPXSec2015/Default \
  --key CabibboAngle
```

Omit `--tune` to inspect the catalogue summary and tune names. Python callers
can use `SourceCatalogue.parameters(tune, consumer=..., key=..., category=...)`.
Exact matching preserves multiple reads and same-spelling parent/child keys.
`parameters` contains registry/service reads; `registry_occurrences` records
stored-but-unread entries; `nonregistry_xml_parameters` contains Fermi leaves.

Each concrete read carries its source contract: units, registry type, native
load predicates, observable activity, cache dependencies, default expression,
source/use-site anchors and derivative disposition. A vector/matrix element
has a scalar `native_type`; its dimension is an integer dependency. Generated
key names from `GetParamVectKeys` are structural records, not value reads.

`consumer_fit_identity` identifies the independent owning consumer coordinate;
integrators reading a supplied model retain that caller identity.
`xml_supplier_identities` identifies the original XML leaf and expanded key.
Equal suppliers can explain configuration sharing without automatically tying
fit parameters. Equal key spellings alone establish no alias.

## Resolution and absence

Resolution mirrors `Algorithm::GetParam`: search local entries in native
layer order, then the source-ordered child registries, including shadowed
algorithm entries. Nonlocal `Registry::Get*Def` insertions do not override
local lower layers or child dimensions. Missing or cyclic required children
remain explicit failures; they do not activate an optional default.

The records retain source-defined global aliases, owning-model inputs read by
integrators, isotope/A-range maps, MAID source-prefixed fallback chains,
vector/matrix dimensions and elements, and the actual `LoadConfig` registry
changes observed by the runtime inventory. An absent named configuration can
retain native `Default` layers; the GPRD MEC helper cases have independent
successful factory evidence for that behavior. Duplicate XML parameter sets
use first map insertion; repeated keys inside that winning set use the last
assignment. Shadowed declarations remain visible.

The [dependency dispositions](../../audit/heading-closure-2-14-18-2026-11-10/heading02-xml-catalogue/reconciled-v3/dependency-dispositions.json.gz)
retain 15,967 diagnostic occurrences. These include native-unavailable or
invalid configurations, unselected helper caller contracts, missing required
owner inputs and tune-specific service absence. Their presence does not
authorize a substitute configuration or a zero prediction. The catalogue
checks that no successful native factory contradicts its parameter resolution.

Of the original declarations, 13,636 bind to reviewed reads/non-registry
services, 661 occur only as stored entries, 1,359 match a reviewed key grammar
without a concrete supplier in the pinned graph, and 3,294 are outside or
unused by that graph. A grammar match alone confers no activity, alias, or
numerical implementation. All declarations remain in the exported inventory.

## Construction and derivative boundaries

The [external construction contracts](../../audit/heading-closure-2-14-18-2026-11-10/heading02-xml-catalogue/external-construction-contracts.json)
distinguish PhotonRES's twelve externally built splines from HEDIS's 23
XML-controlled `SF_info` fields. HEDIS XML table construction remains phase-one
scope. Fixed tables cannot stand in for its active XML derivatives. PhotonRES
W/Q²/x cuts act after external table construction. Event-library ROOT paths,
tensor files, PDG data, Fermi XML and their load/cache lifetimes remain explicit
assets. Catalogue inspection does not execute path expansion strings.

Continuous means a source-exposed numeric input, not an assertion of a smooth
global domain. Moving cuts, source ties, singular formulas, discrete choices,
inactive coordinates and numerical integration settings retain separate
derivative meanings. No statistical fit bounds are invented from loader types
or from the finite native comparison matrix.

## Evidence and reproducibility

The [native bridge check](../../audit/heading-closure-2-14-18-2026-11-10/heading02-xml-catalogue/native-bridge-verification-v3.json)
compares the final catalogue with 733 retained original getter results and 86
fresh service readbacks. The native fixture checks layer precedence, nonlocal
defaults, optional absence, vectors and nonsymmetric XML entries in the native
symmetric-matrix container. One original KNO process completed and sealed its
JSON before a singleton teardown fault; its completed readout was recovered,
and the original failure remains retained.

The [runtime bridge](../../audit/heading-closure-2-14-18-2026-11-10/heading02-xml-catalogue/runtime-bridge.json)
is explicitly retrospective: 102 file-backed images match the accepted
same-day inventory. The original service/getter receipts did not capture
per-child loaded-image lists. Their library evidence must not be described as
contemporaneous. The corrected prospective driver pins those runtime files,
forwards the numerical lock into every native child, and enforces the native
read-only sandbox; its new fixture agrees exactly with the original.

All 1,149 original source/configuration hashes were checked against the pinned
inventory. Per-tune metadata receipts support exact-identity resume. The final
binding directory includes its source-review and builder snapshots; earlier
pilots and failed bookkeeping output are retained separately. Rebuilding the
catalogue does not rerun expensive cross-section calculations or generate events.

## Saved deliverable

The accepted `all-tune-bindings-v6` catalogue, `reconciled-v3` index, source
snapshots, native observations and all native failure receipts are included in
the selected deliverable. Superseded, regenerated binding payloads from earlier
metadata trials remain local; their identities and receipts are retained. The
[packaging index](../../audit/heading-closure-2-14-18-2026-11-10/heading02-xml-catalogue/packaging.json)
identifies those local-only trials. They are not used by the accepted catalogue
or its standalone query interface.
