# Quasielastic form-factor providers and transverse enhancement

The pure JAX/x64 provider module implements these explicit native profiles:

| Provider selector | Native configuration | Elastic / axial providers | Active XML controls |
|---|---|---|---:|
| `LwlynSmithCC` | `LwlynSmithFFCC/Dipole` | BBA07/Default, DipoleAxial/Default | 40 |
| `LwlynSmithNC` | `LwlynSmithFFNC/Default` | BBA07/Default, DipoleAxial/Default | 41 |
| `MKCC` | `MKFFCC/Default` | Galster/MK, DipoleAxial/MK | 6 |
| `MKEM` | `MKFFEM/Default` | Galster/MK, no axial term | 4 |

`models/qel_form_factors.py:form_factors` returns dimensionless
`[F1V, xiF2V, FA, Fp]`, with positive spacelike Q² in GeV². These are provider
outputs, not cross sections. The model does not impose a weak process predicate
or lepton threshold: those belong to the consuming cross-section model.
Each parameter dictionary must contain exactly the active continuous XML keys.
The resolved nominal dictionaries are saved in the native fixture, including
the distinct MK axial defaults. Hard-coded pion/BBA07 masses and PDG masses are
separate low-level inputs. There is no production XML/native-library dependency.

The implementation retains native conventions even where a conventional rewrite
would differ. LS NC's proton electric term has no extra `1/(1+tau)` factor; its
magnetic subtraction divides by MuP, and MuP=0 remains undefined. MK uses the
mean PDG proton/neutron mass for tau and Galster's neutron electric factor, but
its pseudoscalar numerator uses the hit-nucleon mass. BBA07's existing MuP=0
singularity is preserved. SU3-D/F are loaded but inactive for these nonstrange
outputs; strange-hadron methods are outside this profile.

`models/transverse_enhancement.py` resolves isotope/range topology on the host,
then keeps every selected A/B value live inside AD. A and B resolve independently.
Exact isotope keys take precedence over inclusive A ranges; overlapping ranges
use the first `(LowA,HighA)` pair in lexicographic order. The native loader only
enumerates `1<=Z<140`, `Z<=A<3Z` and ranges `1<=LowA<=HighA<420`.
Out-of-range or noncanonical keys are reported as ignored. Missing either map
or exactly B=0 produces the native identity fallback. B=0 is explicitly marked
as a derivative boundary; A=0 with B!=0 has its continuous derivative.
Nonfinite active input or negative enhancement radicand is invalid.

The optional provider composition with a TE selection expresses the native
LS/MKCC hook; the independently qualified pieces are the named providers with
TE disabled and the native TE Sachs wrapper. This receipt does not promote
their composition to a new cross-section or integral qualification. MKEM has
no TE hook and rejects that option.

Native evidence lives in
[`qel-form-factors/qualified-v1`](../../audit/full-port-execution-2026-10-31/qel-form-factors/qualified-v1).
The bounded pilot compared 240 provider outputs and 350 TE outputs at Q² from
0 to 5 GeV², both hit species, all six weak probe signs/flavors and both EM signs.
TE cases include H, B11, C12, O16, Ar40 and Pb208, missing maps, isotope overrides,
overlapping ranges and the zero-width fallback. A first pilot attempted an
unregistered A419 ion: native PDGLibrary aborted before returning a complete
batch. That failed attempt is preserved, and A419 map enumeration is covered
by source review/unit checks; no A419 physical target qualification is asserted.

The full campaign uses two centered steps for all 91 provider-coordinate
occurrences and every active coefficient in the default and explicit custom TE
maps. Each immutable vector has a fresh native process, active namespace/source/
library hashes, resolved XML precedence and compressed output. A resumable
request/output hash check protects reuse. `summary.json` is the acceptance record;
pilot/partial-progress files alone do not establish gradient qualification.
The completed receipt passes all 91 provider-coordinate occurrences (43 unique
parameter names) and eight active TE map coefficients at both steps. Maximum
absolute derivative residual divided by `max(abs(native output),1)` is
3.03e-10 for providers and 1.17e-10 for TE. Ten focused tests pass in 2.15 seconds;
five isolated execution cases pass with no GENIE/ROOT environment, imports,
images, subprocesses or reference-tree reads, including provider JVP/VJP checks.
At Q²=0, BBA07 coordinate derivatives are not qualified; exact B=0 and RT=0
boundaries do not have ordinary two-sided TE derivatives. New parameter domains
require renewed validity and derivative checks.

Source identity: GENIE `b230cbdd6b35bedcd0725cd0962a9ff57d58d695`, files
`Physics/QuasiElastic/XSection/LwlynSmithFF{,CC,NC}.cxx`, `MKFF{CC,EM}.cxx`,
`TransverseEnhancementFFModel.cxx`, and
`Framework/Utils/ConfigIsotopeMapUtils.cxx`, plus the previously validated
[elastic/axial formulas](ELASTIC_PORT.md). Equations and conventions are due to
the GENIE Collaboration, Costas Andreopoulos, Igor Kakorin and Brian Coopersmith;
native copyright/license headers remain in the read-only reference tree.
This independently expressed port does not change GENIE, scanner, or the
accepted 36-control C12 implementation. Full P10/P11 completion, other provider
configurations, strange transitions and nuclear consumers remain separate work.
