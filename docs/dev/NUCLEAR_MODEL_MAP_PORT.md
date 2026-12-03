# NuclearModelMap resolution and public-probability dispatch

`nuclear_map.py` resolves fresh immutable native maps to a selected child
algorithm/configuration, source key, live child parameters and distinct measure
semantics. It does not implement a new common nuclear distribution or promote
any child beyond that child's qualified domain.

The input must be the final inherited native registry. Native
`NuclearModelMap::Configure(string)` imports every global `NuclearModel*`
algorithm entry before loading the map (`NuclearModelMap.cxx:124–148`); the
registry-based configure path already expects those choices. XML inheritance
and global precedence must be settled before `ModelMap.from_registry` is called.
Missing defaults, missing child registries and unknown model algorithms fail
explicitly. No child is substituted by a Fermi gas.

`LoadConfig` scans sorted registry keys and inserts refinements into a map keyed
by Z (`NuclearModelMap.cxx:169–196`). The first sorted isotope key therefore wins
for every isotope of that element; later same-Z entries do not override it.
Unmatched Z uses `NuclearModel`. Child configuration identity is retained,
including LocalFGM/Correlated versus LocalFGM/Default. A new immutable map
represents each configuration. Native repeated `Configure` does not clear the
old refinement map; that lifecycle defect is not a physics compatibility mode.

`ModelMap.resolve` takes normalized child registries keyed by `Algorithm(name,
config)` and an optional native global Fermi-table fallback. It returns the
resolved scalar tree and exact source keys. `fermi_momenta` dispatches the native
global/local service, including the BR target parametrization and LocalFGM
radius dependence. Portable Fermi tables and verified spectral assets remain
explicit inputs. `public_probability` delegates each child's public interface:

| Child | Native public probability | Separate qualified profile |
| --- | --- | --- |
| LocalFGM | Histogram bin mass for w<0; constant-one stub for w>=0 | Conditional momentum/removal and radial service, subject to original domain/refinement checks; MB replacement excluded |
| FGMBodekRitchie | Histogram bin mass for w<0; constant-one stub for w>=0 | Conditional momentum/removal measure |
| EffectiveSF | Histogram bin mass for w<0; constant-one stub for w>=0 | Initial histogram/channel measure |
| SpectralFunc | Raw joint spectral weight | Normalized joint p/removal measure for exact C12/Fe56 assets |
| SpectralFunc1d | Raw momentum weight, ignores w | Explicit public-shape projection only; generated-state profile unavailable |

The constant-one histogram-model branch is an interface stub, **not** a joint
removal probability. The API never divides bin masses by widths or silently
normalizes raw weights. Nonfinite coordinates used by a branch are invalid;
an unused coordinate retains its native inactivity. The `profiles` field is a
capability list, not per-call acceptance: the selected family still owns all
parameter, target, boundary and quadrature checks. SF1d reports the native
`kNucmFermiGas` type, despite its spectral table origin. MB replacement can be
inactive when force-positive resampling takes precedence, as in native code.

The [native qualification](../../audit/full-port-execution-2026-10-31/nuclear-map/qualification-v6/summary.json)
contains six fixtures: actual G21/G18 default maps and two explicit mixed maps
under each tune. Ninety-six target/species routing rows cover He4, C12, C13,
O16, Si28, Ar40, Fe54 and Fe56; all five child algorithms are reached. There are
1,344 native map/direct-child probability comparisons. The 88 supported rows
agree with standalone child dispatch within 1.12e-16 absolute, and both Fermi
services agree within 2e-14 GeV. Eight unsupported exact-isotope 2D SF rows
return zero in native code; production refuses the unavailable asset instead
of labeling it a successful physical zero. Discrete map selectors introduce
no continuous XML derivative coordinates; the resolved live parameter trees
retain each family's independently qualified derivatives.

The map tests exposed and preserve two interface details: the w>=0 constant
stub and ROOT's rounded internal-bin lookup. The latter is separately validated
at [30,901 eager/JIT native edge points](../../audit/full-port-execution-2026-10-31/nuclear-lookup/qualification-v4/summary.json).
Earlier incomplete map attempts are retained: v1 was cancelled while waiting
for the lock after a table-path correction; v2 incorrectly assumed a global
Fermi-table key (the selected children carry it); v3/v4 exposed the two
interface details above. Final v6 reuses verified native v5 results under the
final lookup hash, with zero new native calls.

```sh
.venv/bin/python scripts/build_nuclear_map_reference.py
.venv/bin/python scripts/validate_nuclear_map.py --output out/map-new
.venv/bin/python scripts/validate_nuclear_map.py --output out/map-new --resume
.venv/bin/python scripts/validate_nuclear_map.py --output out/map-reanalysis \
  --reuse-native-from out/map-new
.venv/bin/pytest -q tests/test_nuclear_map.py
```

Native map, child registries, exact library/config/data identities and preserved
case receipts accompany the evidence. Only a narrow development header-access
shim exposes native selection; no GENIE source, layout or ABI changes. No full
nuclear cross-section fold or tune closure follows from this dispatch slice.
