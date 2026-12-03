# Initial P17 leptonic slice

Standalone JAX/x64 kernels now implement `NuElectronPXSec/Default` and
`IMDAnnihilationPXSec/Default` from pinned GENIE
`b230cbdd6b35bedcd0725cd0962a9ff57d58d695`. They provide native-y differential
densities, exact interval/full-support integrals and a separate native-total
profile. NuElectron also provides an analytic recoil-energy/angle delta measure
and finite rectangular bins. GENIE and ROOT are used only by the development
reference adapter; production functions make no native calls.

This is a bounded P17 delivery. Bardin radiative IMD, IBD, charm, strange,
anomaly-mediated and high-energy channels remain separate work. No complete
tune or all-P17 qualification is claimed.

## Supported physics and parameters

`NuElectronPXSec` covers all six neutrino/antineutrino flavors. Electron flavor
uses the native combined CC+NC+interference channel; muon/tau flavors use NC.
Unsupported probes/currents fail explicitly. Target multiplicity is the number
of electrons, Z, with explicit per-free-electron behavior. The sole active XML
physics parameter is `WeinbergAngle` in radians, inherited from the resolved
`CommonParamList/WeakInt`. Its nominal and perturbed values and all active XML
derivatives are tested against freshly loaded native processes.

Native inherited `FermiConstant` and `FineStructureConstant` registry entries
are **not read by NuElectronPXSec**. The implementation uses compiled `kGF`
and `kElectronMass`; fresh 20% overrides of both inherited entries leave native
values and totals unchanged. They are rejected as active XML fit coordinates,
not silently added as zero Jacobian columns. Compiled constants remain explicit
low-level inputs, with their phase-two scope distinguished from XML controls.

`IMDAnnihilationPXSec` supports the electron-antineutrino CC annihilation channel
with its muon threshold. It has no active continuous XML physics controls;
nonempty physics-parameter selections raise. Both families have the numerical
integrator controls `gsl-integration-type`, `gsl-relative-tolerance` and
`gsl-max-eval`, including optional source defaults. These are convergence
settings, not fit coordinates. Native tightened and non-adaptive integration
checks are retained. Standalone polynomial integrals are analytic.

## Measures and native compatibility limits

Outputs use natural units: dσ/dy and integrals in GeV^-2, and dσ/dT in GeV^-3.
The native conversion is 389379.37193781993 nb per GeV^-2. For NuElectron,
`y_native = 1 - (T_e + m_e)/E`; it is not the recoil fraction `T_e/E`.
The raw native differential support can extend below zero y, even at positive
incident energy. The outgoing recoil energy and angle are correlated:
`cos(theta_e) = (1+m_e/E)*sqrt(T_e/(T_e+2*m_e))`. The two-dimensional result is
represented as a delta measure, not a fabricated ordinary point density.

Native `NuElectronXSec`/`IMDXSec` totals integrate the narrower
`KPhaseSpace::YLim` interval
`[1e-6, 1-(m_FS^2+m_e^2)/(2*m_e*E)-1e-6]`. Consequently the native-total profile
and the full raw-support integral are separate functions. The native PDG
final-state mass is an explicit total-provider input. Reversed native limits
at very low NuElectron energy, or in a small region just above the annihilation
threshold, are rejected as invalid; they are not accepted negative cross sections.

The first native comparison also exposed a clone convention: native Integral
copies `Interaction` without retaining `kIAssumeFreeElectron`. Differential C12
with that bit is per electron, while native Integral uses Z=6. A direct electron
target has Z=0 and native Integral returns zero. The initial 12/294 comparison
failure is [preserved](../../audit/full-port-execution-2026-10-31/leptonic/nu-electron-v1/failure.json).
The corrected native-total comparison explicitly supplies Z; the physical
free-electron raw-measure integral remains separate. Direct-target PDG=11 native
total zero is diagnostic behavior, not a qualified physical free-electron total.

## Evidence and qualification domain

The [NuElectron receipt](../../audit/full-port-execution-2026-10-31/leptonic/nu-electron-v1/summary.json)
contains:

- 240 differential points and 54 native totals at each of three Weinberg angles
  (0.45, 0.501716712132, 0.55), with fresh native finite differences at two steps.
- All six flavors; point energies 0.0001, 0.002, 0.02, 1, 20 and 1000 GeV;
  native totals at energies at least 0.002 GeV; H1/C12/Ar40 and per-electron checks.
- 48 raw-measure integral comparisons using independent native 4/8-point
  quadratures, their XML derivative checks, 18 finite recoil/angle bins and
  108 exact/adjacent-representable support-edge checks.
- Three comparisons against the root integrator's independent `GEVGDriver`
  oracle, with its separate reference path retained.

The [annihilation receipt](../../audit/full-port-execution-2026-10-31/leptonic/imd-annihilation-v1/summary.json)
contains 52 differential points, 12 native totals, eight raw-measure integrals,
18 support-edge checks and both numerical-control variations. Energies include
below/at/above the muon threshold and 12, 20, 100 and 1000 GeV. All probe,
target, numerical and support restrictions are declared in the machine-readable
[family capabilities](../../audit/full-port-execution-2026-10-31/leptonic/capabilities.json).

These are sampled qualification domains, not proofs of accuracy throughout an
arbitrary energy/parameter box. XML-angle gradients are qualified; external
energy/mass shape derivatives are tested analytically and by standalone finite
differences, without pretending the compiled native constants are XML controls.
Point values at support edges retain the sharp native convention. Shape
derivatives at coincident clipping bounds require separate domain treatment.

Native configuration processes are isolated and checkpointed with source,
binary, XML, PDG and loaded-library identities. Ambient XML/PDG overlays are
rejected, and G21 `CommonParam.xml` resolution is checked against nominal tune
precedence. Failed attempts remain in the evidence directory. The warm
294-value NuElectron JAX batch measured about 5.3 microseconds on the final replay;
this excludes compilation and is not a whole-tune performance claim.

## Reproduction

```sh
.venv/bin/python scripts/build_leptonic_reference.py
source /Users/pbarham/opt/genie-dev/setup_m5.sh >/dev/null
unset GXMLPATH
.venv/bin/python scripts/validate_leptonic.py --output audit/NEW-NUE
.venv/bin/python scripts/validate_leptonic.py --model IMDAnnihilationPXSec \
  --output audit/NEW-ANNIHILATION
.venv/bin/python -m pytest -q tests/test_leptonic.py
```

The validation commands reuse only matching, verified native checkpoints in an
existing output directory. The 12 focused tests also cover malformed inputs,
unsupported parameter/current selections, physical zero, target multiplicity,
native-total versus raw-support differences, JVP/VJP, moving bin edges and
leading-component-axis `.total` behavior.

## Checked source-domain extensions

The versioned [common leptonic and IBD interface](COMPILED_LEPTONIC_IBD.md)
adds native-y bins, outgoing spectra and annihilation energy/cosine
rectangles. The new native-cut total restores the requested electron count
while the literal native-total projection retains the native clone count.
The owning native integrator is independently observed through the
[heading 16 evidence](../../audit/heading-closure-2026-11-10/heading16-leptonic-ibd/ACCEPTANCE_MATRIX.md).
