# XML parameter catalogue and generic fit preparation

User scope, 2026-10-30: **phase one is XML-configurable GENIE controls**. Internal
constants and microscopic tensor/PDF-production parameters are phase two. The
existing 100-input model remains available; it is not a list of 100 XML knobs.

## Extract any installed tune

The independent development adapter calls GENIE's `RunOpt::BuildTune`,
`AlgConfigPool`, `Algorithm::FindConfig` and `Algorithm::GetConfig`. It exports
the raw pool, resolved configurations and the actual ordered source registries.
It does not instantiate concrete cross-section/event models or calculate physics.
The small configuration adapter additionally reproduces the EventGenerator
global registry append and Default event-list overlay, with source attribution.

```bash
source /Users/pbarham/opt/genie-dev/setup_m5.sh >/dev/null
.venv/bin/python scripts/build_reference.py --adapter export_genie_catalogue
.venv/bin/python scripts/export_parameter_catalogue.py \
  --tune G21_11a_00_000 --generator-list EM --output out/my-xml-catalogue
```

The tool **preserves ambient XML overrides** and records them. On this machine,
`setup_m5.sh` sets `GXMLPATH` to the base config directory. That overrides tune
files: the observed carbon removal energy becomes .025 instead of G21's .020
GeV. For the controlled comparison receipts only, we explicitly unset
`GXMLPATH GXMLPATHS GALGCONF GENIE_REWEIGHT GENIE_PDG_TABLE GUSERPHYSOPT` after
sourcing the environment. Do not unset them when documenting a user's actual run.

Use `--tune G18_10a_02_11b --generator-list CCQE` for the tested weak example;
omit `--generator-list` to export the tune's Default list. Tune support means
configuration extraction, not differentiable implementation of that tune.
Use the matching GENIE build/environment; extraction does not modify GENIE.

Outputs:

- `native.json`: typed raw registries, resolved values, native precedence layers,
  missing configuration dependencies, XML path resolution and loaded libraries.
- `catalogue.json.gz`: every registry occurrence with consumer-qualified identity,
  winning/shadowed registries, XML file/line, and configured reachability. Raw pool
  entries are retained even when a concrete configuration cannot be resolved.
- `parameters.csv` and `xml-declarations.csv`: inspectable occurrence and source
  catalogues. Non-registry XML leaves include kF tables. Vector/matrix entries map
  back to their XML declarations; duplicate declarations remain ambiguous.
- `source-read-candidates.json`: lexical scalar/vector/matrix/registry reads,
  optional defaults and computed-key candidates across GENIE source families.
- `summary.json`, identities, native receipt and hash manifest: reproducibility,
  XML/matrix assets, libraries, counts and explicit gaps.

`--resume` verifies the native checkpoint and its configuration/library identity.
Postprocessing can resume after a mapper repair without repeating GENIE work;
its separate processing identity is recorded. Failures and partial logs remain.

## Evidence and limits

Controlled local exports resolve 531 configurations for G21 and 546 for G18;
these are all available configurations, including alternatives, not active
models. G21 has 1,663 distinct registry keys across the pool and resolved views.
Neither count is a count of independent physics controls. See the
[snapshot](../../audit/xml-parameters-2026-10-30/README.md).

Missing Common* sets in unused alternatives are recorded, rather than causing
GENIE's fatal exit to discard the catalogue. G21 has 39 such unresolved
configurations, G18 has 45. The configured EM and CCQE graphs have no unresolved
references in these exports. The G18 Default graph has one unresolved charm
hadronizer reference. The XML flux-driver fragment is not a standalone XML
document and is recorded as a parse failure. These are not hidden successes.

Configured reachability includes alternative hybrid branches and event modules.
It is **not an executed-call trace or a probe/target activity claim**. Concrete
`LoadConfig` can change registries, and `GetParam` can search subalgorithms;
dynamic factories, service lookups and activity still need model-specific audit.
The existing G21 runtime export remains complementary evidence. Scalar, integer,
boolean, selector and opaque entries are separated; doubles are only continuous
candidates until their physics/numerical role is reviewed. Units cannot generally
be inferred from arbitrary XML. No unseen runtime read is claimed from a grep.

## Step 1: canonical fit specification

`parameters/g21.py` reviews **36 XML-configurable controls** for the existing
G21 electron C12 model: RES/DIS/QE/MEC scales, RES Mv/Omega/width limits, BY/PDF
controls, AGKY coefficients and multiplicity weights, C12 removal energy and
the XML radial-support parameter. This is a supported subset, not completed G21
XML coverage. The [ledger](../../audit/xml-parameters-2026-10-30/coverage.md) records
bindings, units and provenance. The three width limits are optional
`GetParamDef` controls; baseline RES XML omits them, but adding them to XML is
supported by GENIE. They are distinct from internal-only hard-coded inputs.

`FitSpec` accepts named coordinates, scales, bounds and optional explicit
Gaussian priors. Aliases are canonicalized before duplicate checking. Shared
parameters remain single tree leaves. It rejects inactive weak controls,
unimplemented XML controls, discrete switches and phase-two inputs before JIT.
The native PDF floor at .8 is rejected as a free coordinate at that nonsmooth
point. The scanner reads NUCL-R0 directly from CommonParam/NUCL: editing only
Tunable will not change that reference fold.

```bash
.venv/bin/python scripts/plan_xml_fit.py \
  --catalogue out/my-xml-catalogue/catalogue.json.gz \
  --spec config/xml-fit-example.json --output out/my-fit-plan
```

This plan command checks reviewed nominal values against the catalogue; it does
not silently import an arbitrary overlay/tune into the C12 model. Its certificate
uses one labelled example point; actual preparation certifies the actual dataset.
The example's bounds/scales are illustrative numerical choices, not priors.

## Step 2: dependency-based preparation

```python
import json
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from genie_diff_scanner.inference.fit_spec import FitSpec
from genie_diff_scanner.inference.preparation import prepare

spec = FitSpec.from_dict(json.load(open('config/xml-fit-example.json')))
bound = spec.bind(parameters)  # complete c12.Parameters, not an eight-vector
fit = prepare(bound, model, points, coarse_rule, fine_rule,
              checkpoint_dir='out/new-fit-preparation')
z = jnp.zeros(len(spec.free))
checked = fit.checked(z)       # values and scaled derivatives must both refine
value, gradient = jax.jit(jax.value_and_grad(fit.loss))(z, data, errors)
```

Points are `(E, Eprime, cos(theta))`; loss data/errors are point cross sections
in nb/(sr GeV). The loss is diagonal chi-square plus only explicitly supplied
priors. The hot loss alone does not certify convergence: use `checked` at
acceptance checkpoints. Physical boundaries, parameter validity and component
failures are retained; no smoothing or zero-gradient substitution is introduced.

The exact strategy can now use any subset of the original eight plus ten AGKY
controls and C12 removal energy. The multiplicity spline stays inside AD and
removal-energy variation triggers live tensor interpolation/contraction.
Nuclear quadrature, RES basis and unjoined DIS weights are cached only for this
allowed dependency set. A free Wcut needs a lower bound above certified support
and an upper bound below 2.9 GeV (the exact spline-moment domain);
otherwise the planner uses the general fold. Steps outside the certified fast
domain are rejected, never evaluated using stale preparation.

BY, RES width limits, NUCL-R0 and other supported selections use the general
moving-boundary calculation inside AD. Only fixed tensor unit values are cached
on that route. This is conservative dependency planning, not yet fine-grained
caching of every RES/DIS subexpression. It does not inherit the eight-fit timing.

Prepared cache identities include fixed parameters, free-coordinate identities,
asset contents, both quadratures, join mode, implementation and JAX/x64 state.
Point checkpoints are atomic and hash-verified; preparation reports progress
every 15 seconds during computation. The in-memory assembler currently holds
one quadrature level's nodes; the original benchmark driver offers streaming
assembly for large datasets. Generic full-model batched AD can also use more
memory; establish a bounded benchmark before a large fit.

Checks cover native inheritance/overlays and a custom algorithm filename in master config,
runtime registry agreement, alias collisions, rejected categories, cache
invalidation/recovery, live KNO/removal-energy derivatives, and general BY and
width-limit derivatives against finite differences. No new expanded descent or
all-XML physics validation is claimed by this milestone.
