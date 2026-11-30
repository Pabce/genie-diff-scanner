# Tune status

The one place progress is counted. A cell is `pass`, `fail`, `unsupported` or
blank (not yet attempted) for each of the four checks in
[VALIDATION.md](VALIDATION.md). A tune is done when every row of its grid is
`pass` or `unsupported` with a reason.

## Tunes and what they share

The 43 tune directories in the pinned GENIE checkout reduce to the inclusive
configurations below. Tunes on one row differ only in `HadronTransp-Model`
(final-state interactions), which cannot change an inclusive cross section.

| Tunes | Nuclear model | QEL-CC | MEC-CC | RES | COH |
| --- | --- | --- | --- | --- | --- |
| G18_10a/b/c/d | LocalFGM | Nieves, dipole | Nieves-Simo-Vacas | Berger-Sehgal | Berger-Sehgal |
| G18_10i/j | LocalFGM | Nieves, z-expansion | Nieves-Simo-Vacas | Berger-Sehgal | Berger-Sehgal |
| G24_20i/j/k/l, AR23_20i, N24_20i | LocalFGM with correlated tail | Nieves, z-expansion | SuSAv2 | Berger-Sehgal | Berger-Sehgal |
| G21_11a/b/c/d | LocalFGM | SuSAv2 hybrid | SuSAv2 | Berger-Sehgal | Berger-Sehgal |
| GEM21_11a/b/c/d (electrons) | LocalFGM | SuSAv2 hybrid | SuSAv2 | Berger-Sehgal | none |
| G18_02a/b/c/d | Bodek-Ritchie Fermi gas | Llewellyn-Smith | Empirical | Berger-Sehgal | Berger-Sehgal |
| G18_01a/b | Bodek-Ritchie Fermi gas | Llewellyn-Smith | Empirical | Rein-Sehgal | Rein-Sehgal |

Every neutrino row also uses the same Ahrens NC elastic, empirical NC MEC,
KNO-tuned QPM DIS and the same eight small channels (charm DIS, charm QE,
nu-electron, IMD, IMD annihilation, diffractive, Pais hyperon). So after the
first tune, each further row needs at most four new pieces.

Deferred until the rows above work: G00_00a/b/z, GPRD18_10a, MK19_00a,
MAID07_00a, G21_11m, GVLE18_01a, GHE19_00a-d, GDM18_00a/b, GDNu20_01a,
GHNL20_00a, EX00_00a.

## G18_10a_02_11a

Census of 2026-11-30. Every channel was evaluated from code already in
`src/diff_xsec` plus short glue scripts (kept under `out/tune-census/g18_10a/`,
not yet library code), for muon neutrinos and antineutrinos. Reference for
check 4: the official 250-knot spline for this tune (GENIE v3_06_00), reduced
with `validation/extract_spline_reference.py`. All ratios were recomputed by
`validation/g18_10a/assemble_census.py`; the numbers are in
`validation/g18_10a/census_summary.json`.

**Summed over all channels, the carbon-12 total agrees with the spline within
0.09% at 1, 2, 5 and 10 GeV for both probes.**

Share is each channel's fraction of the muon-neutrino carbon-12 total in the
spline. "Worst" is the largest deviation from the spline over the points run
(0.5 to 30 GeV; free nucleons, C12 and Ar40 where the channel exists).

| Channel | Algorithm | Share at 1 GeV | Share at 10 GeV | 4 Spline | Worst | 2 Integral | 3 Derivative | 1 Kernel | Time per energy, warm |
| --- | --- | ---: | ---: | --- | ---: | --- | --- | --- | --- |
| QEL-CC | NievesQELCCPXSec/Dipole | 34.4% | 4.1% | pass, see note a | 0.8% | 1.3e-3, marginal | raw AD only, note b | | 1-2 s at 32 radii; 50-60 s as shipped |
| RES-CC | BergerSehgalRESPXSec2014 | 26.0% | 12.2% | pass | 0.30% | pass* | pass* | | 10 ms |
| QEL-NC | AhrensNCELPXSec | 12.6% | 1.4% | pass | 0.04% | | pass* | | 2 ms |
| RES-NC | BergerSehgalRESPXSec2014 | 10.6% | 4.8% | pass | 0.12% | pass* | pass* | | 10 ms |
| MEC-CC | NievesSimoVacasMECPXSec2016 | 9.0% | 1.3% | pass | 0.07% | pass* | pass* (scale) | | 0.6 s |
| DIS-CC | KNOTunedQPMDISPXSec | 2.8% | 55.6% | pass | 0.29% | | pass*, note c | | 0.12 s per nucleon |
| DIS-NC | KNOTunedQPMDISPXSec | 2.0% | 18.1% | pass | 0.27% | | pass*, note c | | 0.15 s per nucleon |
| MEC-NC | EmpiricalMECPXSec2015 | 1.9% | 0.2% | pass | 0.04% | | pass* | | 4 ms |
| COH-CC | BergerSehgalCOHPiPXSec2015 | 0.4% | 0.4% | pass | 0.02% | pass* | pass* | | 0.06 s |
| COH-NC | BergerSehgalCOHPiPXSec2015 | 0.3% | 0.2% | pass | 0.02% | pass* | pass* | | 0.06 s |
| DIS-CC-CHARM | AivazisCharmPXSecLO | 0 | 1.1% | pass | 0.56% | | | | 0.6 s per nucleon |
| QEL-CC-CHARM | KovalenkoQELCharmPXSec | 0 | 0.4% | pass | 0.04% | | pass* | | 0.03 s |
| NUE-EL | NuElectronPXSec | <0.01% | <0.01% | pass | 0.03% | exact | pass* | | <1 ms |
| IMD | BardinIMDRadCorPXSec | 0 | 0 (opens near 11 GeV) | pass | 0.28%, note d | | no parameters | | <1 ms |
| IMD-ANH | IMDAnnihilationPXSec | electron antineutrino only | | not run: reference holds muon flavours only | | | | | <1 ms |
| QEL-CC-LAMBDA | PaisQELLambdaPXSec | antineutrino only | | pass | 0.01% | | pass* | | 10 ms |
| DFR-CC, DFR-NC | ReinDFRPXSec | free proton only | | pass | 0.06% | pass* | pass* | | 9 ms |

`pass*` means measured in the census scripts, not yet a committed test.
Blank means not yet run in the form [VALIDATION.md](VALIDATION.md) asks for.
Check 1 at jittered parameters has not been run for any channel.

Notes:

- a. QEL-CC is within 0.8% except at 10 GeV exactly, which is
  `IntegralNuclearInfluenceCutoffEnergy`: the native model switches off nuclear
  effects there, the cross section jumps by about 2%, and the spline knot sits
  between the two sides. Native feature, not reproduced as a smooth curve.
- b. For QEL-CC the public `jacobian()` raises at every point; raw `jax.jvp`
  through the kernel gives the axial-mass derivative and matches finite
  differences to 4e-9.
- c. DIS derivatives match finite differences to 1e-8 through the existing
  integral (about 5 s). The fast fixed-node quadrature is 1-4% off for the
  Bodek-Yang and Wcut derivatives until its panels follow the PDF grid.
- d. IMD at 30 GeV reads 0.28% off through interpolation near threshold and
  0.01% at an exact spline knot.

Not covered by the census: differential lepton spectra (totals only), electron
and tau flavours, O16 and Fe56 except for coherent, energies below 0.5 GeV and
above 30 GeV.

### What is missing for this tune

1. A resolver from the tune's XML (tune directory, tuned overlay, defaults) to
   each channel's parameters, with shared parameters such as `QEL-Ma` and
   `CabibboAngle` bound once. Every census script typed these by hand.
2. One function per channel returning sigma(E; parameters) for a probe and
   target, with the species, resonance, quark and cluster sums and GENIE's
   probe/target vetoes, and a tune-level sum. The census glue is the prototype.
3. Removal of the gates that return NaN outside a few fixture rows
   (`core/weak_res.py`, `core/kno_integrals.py`, `core/dis_integrals.py`,
   `core/prediction_adapter.py`, `core/nieves_dispatch.py`) and default
   tolerances of 1e-6 to 1e-7 that reject converged results.
4. QEL-CC: a radial-order option (32 radii reproduce 810 to 1e-4, about 40
   times faster) and working public derivatives.
5. DIS: pass the struck-quark selector through the integral, and PDF-grid
   panels for the fast quadrature.
6. Committed tests for checks 2 to 4, and check 1 at jittered parameters
   against the native adapters in `reference/`.
