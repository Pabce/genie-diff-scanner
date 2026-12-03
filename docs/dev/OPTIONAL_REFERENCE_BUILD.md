# Isolated optional native reference libraries

The optional BoostedDarkMatter, DarkNeutrino and event-library cross-section
reference libraries now build from the pinned GENIE source without changing its
checkout, installation, XML or ordinary library inventory. Their availability is
separate from any model's physics qualification.

The [build receipt](../../audit/full-port-execution-2026-10-31/optional-reference/build-v2/result.json)
records three derived libraries under `out/reference/optional-v1/`, incremental
object receipts and exact source/header identities. The BDM dictionary deliberately
adds the source classes `QPMDMDISStrucFuncBase` and `DMBYStrucFunc`, which are absent
from its original LinkDef. This extension is explicit reference infrastructure.

The [registration proof](../../audit/full-port-execution-2026-10-31/optional-reference/dictionaries-v2/result.json)
checks twelve classes absent before explicit library loading and registered and
materialized afterward. It invokes each registered dictionary function directly,
without relying on ROOT fallback autoloading. The original failed probe used
`TClass::GetClass(load=false)`, which tests an already materialized class; its
source, binary and result are preserved.

The [independent review](../../audit/full-port-execution-2026-10-31/review-optional-reference/result.json)
verifies 38 source/header files against the pinned Git objects, 23 build stages,
twelve dictionary results and 105 loaded-image hashes. The first build's receipt
name collision is preserved; its intact objects were verified and reused.

Concrete factory construction, resolved configuration, required assets, numerical
values, derivatives, inclusive integrals and tune composition remain separate
obligations. In particular, event-library availability supplies no missing table,
and a newly available dark-sector dictionary is not a qualified tune.
