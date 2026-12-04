# Lepton spectra through the tune interface

Stage two of the tune-first programme (2026-12-01): every channel of a closed
tune row gives its outgoing-lepton spectrum at a fixed beam energy, with
gradients, through `genie_diff_scanner.tunes`. Totals are stage one and stay as they
are (TUNE_STATUS.md).

## Observable

- **Point density** d2sigma/dE' dcos(theta_l): E' is the total energy of the
  outgoing lepton in the lab, theta_l its angle to the beam, at beam energy E;
  per target nucleus (per nucleon for a free nucleon), in GeV^-3 (natural units,
  like the totals in GeV^-2). nb/(GeV sr) is GeV^-3 times
  `models.tensor_em.GEV2_TO_NB` divided by 2 pi.
- **Bin integral** over [E'_a, E'_b] x [cos_a, cos_b], GeV^-2 per target. A
  bin mean per steradian is the integral divided by dE' dcos 2 pi. A point
  density is never relabelled as a bin value.
- Channel interface (`tunes/api.py`): `Channel.spectrum(parameters, energy,
  eprime, cosine)` returns the point density at arrays `eprime`, `cosine` of one
  shape, a pure JAX function like `sigma`. A channel with no point density in
  GENIE's event chain (nucleon-averaged NewQELXSec QE: GENIE samples the struck
  nucleon, so only lab-lepton regions are defined deterministically) provides
  `Channel.spectrum_bins(parameters, energy, eprime_edges, cosine_edges)`
  instead, returning an (n_E', n_cos) array. `TuneModel.spectrum` and
  `TuneModel.spectrum_bins` sum the channels, integrating point densities over
  bins by Gauss-Legendre where bins are asked for. A channel without either
  raises `Unsupported` when asked; it is never a silent zero.
- A free-nucleon elastic channel (QE, NC elastic, IMD on an electron at rest) is
  a line in (E', cos), not a density: it provides dsigma/dcos only through
  `spectrum_bins` (the line integrated across the E' range of each bin).

## What GENIE's spectrum is, channel family by family

The reference definition is the independent scanner in tune mode with
`--fold auto`, which follows GENIE's event-generator chain:

| Family | Kinematics in GENIE's chain | Here |
| --- | --- | --- |
| SuSAv2 QE and MEC, Nieves MEC (hadron tensors) | lepton sampled from the nuclear tensor first | direct point density |
| RES, DIS (all models) | FermiMover moves the nucleon (momentum from the tune's nuclear model: LocalFGM, LocalFGM with the correlated tail, or Bodek-Ritchie; energy as FermiMover is configured, by default E_N = M_A - sqrt(p^2 + M_{A-1}^2)), then W, Q2 are sampled; event W/Q2 limits applied after the move | point density folded over the nuclear state, with the event phase-space veto. `spectrum` is GENIE's event convention (each interaction's density normalised state by state, times its spline; [OBSERVABLES.md](OBSERVABLES.md)); `spectrum_raw` is the raw state average, the scanner's quantity |
| Empirical MEC (CC, NC, EM) | di-nucleon cluster moved first, W and Q2 sampled from the shape normalised for that cluster state | folded over cluster states, shape normalised state by state (as the scanner's EM path); GENIE's sampler bound is not reproduced (below) |
| Rosenbluth QE (electrons, free-nucleon route of the hybrid) | reached only for a free nucleon at rest (`QELEventGeneratorSuSA.cxx:75` hands a target that is not a nucleus to `QELEventGenerator`; every nucleus goes to SuSAv2) | a line on a free nucleon (bins) |
| Nieves and Llewellyn-Smith QE through NewQELXSec, Ahrens NC QE | struck nucleon averaged; QELEventGenerator keeps the vertex radius and rethrows the nucleon momentum, so each radius enters normalised | bin integrals only; Nieves on a nucleus in GENIE's event convention since 2026-12-02 (`spectrum_bins_raw` keeps the plain average; [OBSERVABLES.md](OBSERVABLES.md)) |
| Coherent pion (Berger-Sehgal, Rein-Sehgal) | lepton from (Q2, y) or (x, y) on the nucleus at rest | point density by the Jacobian to (E', cos) |
| Scattering on atomic electrons (NUE-EL, IMD, IMD-ANH) | two-body kinematics on an electron at rest; NUE-EL's primary lepton is the recoil electron (`Interaction::FSPrimLeptonPdg`), IMD's muon is placed on the two-body line although the Bardin cross section includes radiated photons | bins on the two-body line |
| QEL charm and hyperon (QEL-CC-CHARM, QEL-CC-LAMBDA) | nucleon at rest, as their totals (QELXSec) | bins, one line per final baryon |
| Charm DIS (DIS-CC-CHARM) | moved nucleon, charm-hadron threshold as an event limit | folded like DIS |
| Diffractive pion (DFR-CC, DFR-NC) | listed for a free proton only (`DFRInteractionListGenerator`), not moved | point density with \|t\| integrated, by the Jacobian |

For RES, DIS and charm DIS on a nucleus there are two spectra. The scanner's
fold is the raw average over nuclear states: a state counts by its cross
section, and the integral over the lepton plane is the Fermi-averaged total,
not the spline total (0.96 of it for RES-EM and 0.88 for DIS-EM on C12 at
1.108 GeV). GENIE's events have the spline's rate and every nuclear state
gives one event: `Channel.spectrum` returns that (since 2026-12-01),
`Channel.spectrum_raw` the raw fold, and `TuneModel.spectrum`,
`spectrum_bins` and `spectrum_jvp` take `convention="event"` or `"raw"`. The
scanner comparisons of this document are in the raw convention. On C12 the two
differ by -9% to +5% for RES-EM and -4% to +17% for DIS-EM at the Sealock
kinematics (37.5 degrees, 0.96 to 1.5 GeV), by -16% to +20% for numu RES-CC at
1 GeV and cos 0.9, and by tens of percent at the lowest lepton energies.

Not in the event convention yet: QEL-NC, QEL-CC-LAMBDA and QEL-CC-CHARM on a
nucleus. GENIE moves the nucleon (`FermiMover`) and samples Q2 for it
(`QELKinematicsGenerator`), so its leptons are smeared around the line of a
nucleon at rest on which the library's bins sit.

## Checks (the four of VALIDATION.md, for spectra)

1. **Kernel**: point densities against the scanner at nominal and moved XML
   parameters (overlay directory in `GXMLPATH`; the scanner has no
   `--xml-path`). Direct models to 1e-4; folded models to the scanner fold's
   own sampling error (it needs 65536 states or more for 0.5%).
2. **Integral**: the spectrum integrated over the whole lepton plane against the
   channel's total. Direct and bin channels must reproduce `sigma` to 1e-3 (the
   same physics integrated in another order). Folded channels: coarse against
   fine fold quadrature.
3. **Derivative**: autodiff of the spectrum against its finite differences.
4. **End to end**: scanner spectra on the standard targets at standard
   kinematics; for channels the scanner cannot evaluate (NewQELXSec QE,
   coherent pion, neutrino empirical MEC), check 2 against the validated total
   is the end-to-end check, and the cell says so. Neutrino empirical MEC also
   has one GENIE event sample (G18_02a, below). Event samples are the
   reference for the event convention of RES/DIS ([OBSERVABLES.md](OBSERVABLES.md)),
   not for the raw fold, which the scanner checks.

## Status

As of 2026-12-01 every generator of the seven closed rows has a lepton
spectrum (point density or bins) with gradients, on free p and n where GENIE
generates it and on C12, O16, Ar40 and Fe56, for numu and numubar (electrons
for GEM21; anti-nu_e for IMD-ANH), and passes checks 1 to 3 below, or check 2
alone where the scanner cannot evaluate the channel.

**Electron neutrinos** (nu_e, anti-nu_e) are checked per kernel family and
nuclear state rather than per row (`validation/spectra_nue_summary.json`,
`tests/test_spectra_nue.py`, 39 tests, 3.3 min, 3.3 GB). NC generators are the
muon-neutrino functions: algorithm, parameters and differentiable set identical
in 84 of 84 row, generator and probe cases, values bit-equal on the four
distinct nuclear states. Against the scanner on C12 and Ar40, both probes, at
0.5, 1 and 3 GeV (charm DIS at 6 and 10 GeV):

| Family | Cases | Worst / peak |
| --- | --- | --- |
| Direct tensors: Nieves MEC-CC, SuSAv2 QEL-CC and MEC-CC | 70 | 1.6e-11 |
| Free p, n: RES-CC (Berger-Sehgal, Rein-Sehgal), DIS-CC, DIS-CC-CHARM | 56 | 4.2e-10 |
| RES-CC folds: local Fermi gas, Bodek-Ritchie (both resonance models), correlated gas (scanner convention) | 80 | 3.4e-4 to 5.8e-4 |
| DIS-CC folds: local Fermi gas, Bodek-Ritchie, correlated gas | 60 | 9.5e-4 to 1.5e-3 (worst at 0.5 GeV, where low-W DIS is tiny) |
| DIS-CC-CHARM folds | 12 | 1.5e-3 |

Folds ran at 65536 scanner states; the correlated gas only at C12 nu_e and
Ar40 anti-nu_e, every third point (17 s per RES point). Bin channels tile the
nu_e sigma within 6e-5 (every QEL-CC variant, QEL-CC-LAMBDA, QEL-CC-CHARM);
plane integrals: SuSAv2 QEL-CC 0.99988 to 1.00023, SuSAv2 MEC-CC 0.99973 to
1.00022, Nieves MEC-CC 1.00007 to 1.00069, empirical MEC-CC 1.000000,
Berger-Sehgal COH-CC 0.999998 to 1.000000, Rein-Sehgal COH-CC below. 28 jvp
cases, worst 3.1e-4 (DIS-CC Wcut on Bodek-Ritchie, as for muons), the rest
5e-6 or better. Every CC channel takes the lepton mass of the probe's flavour
(support edges, Q2 floors, Jacobians, charm thresholds, lines); no muon mass is
hard-wired (IMD is the only code that names the muon), and an 80 MeV electron
has a spectrum where a muon has none (tested).

| Tune | Spectra | Check 1 (scanner) | Check 2 (integral) | Check 3 (derivative) | Notes |
| --- | --- | --- | --- | --- | --- |
| GEM21_11a (electrons) | all four generators on C12, O16, Ar40, Fe56; RES-EM and DIS-EM on free p and n; QEL-EM on a free nucleon as bins (elastic line) | QE, MEC 2e-11 of peak; RES 7e-5 and DIS 1.2e-4 of peak at 524288 scanner states, shrinking with the scanner's sample count; moved XML (38 keys, C12) 7e-5 | QE, MEC plane integral / sigma 0.999995 to 1.000003; RES, DIS coarse/fine fold 9e-7 | 32 jvp cases, worst 7e-5 | `tests/test_spectra_gem21_11a.py`, `validation/gem21_11a/spectra_summary.json` |
| G18_10a_02_11a (numu, numubar) | point densities: MEC-CC, COH-CC/NC, RES-CC/NC and DIS-CC/NC (folded on C12, O16, Ar40, Fe56; direct with the Jacobian on free p, n); bins: QEL-CC, QEL-NC; MEC-NC by the empirical cluster fold. Small channels: bins for NUE-EL, IMD, IMD-ANH (anti-nu_e only), QEL-CC-CHARM, QEL-CC-LAMBDA; DFR-CC/NC point density on a free proton; DIS-CC-CHARM folded. Every generator has a spectrum | MEC-CC 2e-11 of peak; free-nucleon RES, DIS 8e-11 (DIS through the charm threshold at 6 GeV 7e-10); nuclei RES 6e-5 and DIS 4.3e-4 of peak at 524288 scanner states (3.3e-4 and 1.6e-3 at 65536); moved XML (58 keys, C12) MEC 2e-11, RES 3.3e-4, DIS 8e-4; DIS-CC-CHARM 1.0e-3 of peak on C12 and Ar40 at 65536 states, 4e-10 on free p, n; DFR not checkable (the scanner returns zero) | QEL-CC bins / sigma 0.99994 to 1.000001 (including 12 GeV, above the nuclear cutoff); QEL-NC 1.000000; MEC-CC 1.00009; COH-NC 0.99985, COH-CC 0.99994 with the unreachable-Q2 sliver; RES, DIS coarse/fine fold 2e-6, 1.5e-4; line bins / sigma: NUE-EL, IMD-ANH exact, IMD 1e-8, QEL-CC-CHARM 7e-5, QEL-CC-LAMBDA 2.5e-5; DFR plane / sigma 0.99987 to 1.00009; DIS-CC-CHARM free proton plane / sigma 1.00014, fold coarse/fine 7e-6 | 73 jvp cases; worst 2.4e-4 (DIS-CC, Wcut) among the 59 with d ln S / d ln p of 1% or more; small channels 62 cases, worst 3.5e-8 | `tests/test_spectra_g18_10a.py`, `tests/test_spectra_g18_10a_small.py`, `validation/g18_10a/spectra_summary.json`, `validation/g18_10a/scanner_spectra.json` |
| G18_10i_00_000 (numu, numubar) | bins: QEL-CC (Nieves, z-expansion), QEL-NC; folded: RES-CC/NC, DIS-CC/NC (G18_02a's parameters, Wcut = 1.7 on the poles, on G18_10a's nuclear state, so validated here, not reused); MEC-CC and COH are G18_10a's (identity asserted). Small channels are G18_10a's (asserted, charm nuclear state included) except QEL-CC-LAMBDA (QEL-Ma 0.99, bins / sigma 2e-5) | RES 2.6e-4 and DIS 1.0e-3 of peak at 65536 scanner states (C12 both probes, Ar40; 36 cases) | QEL-CC bins / sigma 0.99998 to 1.0000000 | 9 jvp cases, worst 2.0e-4; Wcut on the poles 1.9e-6 | `tests/test_spectra_g18_10i.py` (17 tests), `validation/g18_10i/spectra_summary.json` |
| G21_11a_00_000 (numu, numubar) | point densities: QEL-CC and MEC-CC (SuSAv2) on nuclei; QEL-CC on free p, n as bins (Llewellyn-Smith line); RES/DIS are G18_10i's on the same nuclear state, COH G18_10a's, QEL-NC G18_10i's (asserted). Small channels are G18_10i's (asserted) | QEL-CC, MEC-CC 2e-11 of peak on C12, O16, Ar40, Fe56, both probes (48 cases); moved XML 2e-11 | plane / sigma 0.99993 to 1.00042; free-nucleon bins 1.0000000 (n) and 0.9999993 (p) | 16 jvp cases, worst 2e-8 | `tests/test_spectra_g21_11a.py` (34 tests), `validation/g21_11a/spectra_summary.json` |
| AR23_20i_00_000 = G24_20i_00_000 (numu, numubar) | bins: QEL-CC (correlated Nieves), QEL-NC; point density: MEC-CC (SuSAv2); folded: RES-CC/NC, DIS-CC/NC over GENIE's correlated LocalFGM chain, radius by radius (16 radii). G24_20i asserted identical, nuclear state included. Small channels as G18_10a except QEL-CC-LAMBDA (QEL-Ma 0.994989) and DIS-CC-CHARM on the correlated gas (4.4e-4 of peak in the scanner's convention; GENIE's chain differs from it by up to 6.7% of peak, as for DIS) | MEC-CC 2e-11; RES 7e-4 and DIS 8e-4 of peak in the scanner's convention (`build_scanner_fold`; C12, Ar40, both probes, 48 cases; moved XML, 52 keys, the same). GENIE's chain differs from the scanner's by 2 to 4.5% in the bulk (below) | QEL-CC bins / sigma 0.99994 to 1.0000000; per-radius fold against the radius-averaged fold 3.5e-4; coarse/fine 8e-4 | 16 jvp cases, worst 2e-5, except DIS-CC Wcut: 9e-3 at the standard step, 1.6e-4 at steps up to 1e-4 (the finite difference crosses knots of the cached low-W spline) | `tests/test_spectra_ar23_20i.py` (21 tests), `validation/ar23_20i/spectra_summary.json` |
| G18_02a_00_000 (numu, numubar) | bins: QEL-CC (Llewellyn-Smith over Bodek-Ritchie nucleons), QEL-NC (Ahrens); folded: RES-CC/NC (Berger-Sehgal), DIS-CC/NC over the Bodek-Ritchie state (one momentum histogram with its tail, FermiMover's default energy), direct on free p, n; MEC-CC and MEC-NC by the empirical cluster fold; COH is G18_10a's (asserted). Small channels as G18_10a except QEL-CC-LAMBDA (QEL-Ma 0.99) and DIS-CC-CHARM on the Bodek-Ritchie state (scanner 1.3e-3 of peak, coarse/fine 3e-5) | RES 5.8e-4 and DIS 1.0e-3 of peak at 65536 scanner states (60 cases: C12, Ar40 both probes, O16, Fe56, free p, n; free nucleons 9e-11); moved XML (50 keys) 5.7e-4. The MEC fold against the scanner's MEC-EM fold (same class, electrons, C12 and Ar40, 18 cases): 3.2e-4 of peak, 2.1e-4 with the three shape keys moved (spectrum changes up to 7 times) | QEL-CC bins / sigma within 3.4e-6 (four nuclei, 0.4 to 12 GeV); QEL-NC exact; MEC plane / sigma 1.000013 (CC), 0.999923 (NC); fold coarse/fine 9e-7 (RES), 6e-5 (DIS). GENIE events (2e5 MEC-CC, numu C12 at 1 GeV): chi2 38.1 / 41 bins with GENIE's sampler bound applied to the library's shape, 3154 / 41 without (below) | 72 jvp cases, worst 2.9e-4 (DIS-NC Wcut), 1.7e-4 (MaxNWidthForGNRes), the rest 7.5e-6 or better | `tests/test_spectra_g18_02a.py` (36 tests), `validation/g18_02a/{spectra_summary,scanner_spectra,mec_cc_events}.json` |
| G18_01a_00_000 (numu, numubar) | folded: RES-CC/NC (Rein-Sehgal), direct on free p, n; point density: COH-CC/NC (Rein-Sehgal) by the (x, y) Jacobian; QEL, DIS and MEC are G18_02a's (asserted, nuclear state included); all eight small channels are G18_02a's | RES 6.0e-4 of peak (36 cases: C12, Ar40 both probes, O16, free p, n; free nucleons 1.6e-10); moved XML (10 keys) 5.5e-4; Pauli blocking switched on in an overlay agrees to 1e-5 for both resonance families | COH plane / sigma 0.99993 (NC), 0.99649 (CC); the model's x, y rectangle holds points no lepton reaches, of any mass: 0.36% of sigma for a muon at 1 GeV, 0.27% for an electron, up to 1.7% for NC at 0.5 GeV (7e-5 at 3 GeV); plane plus that part gives sigma to 1e-5; RES coarse/fine 6e-6 | 11 jvp cases, worst 1.5e-6 | `tests/test_spectra_g18_01a.py` (25 tests), `validation/g18_01a/{spectra_summary,scanner_spectra}.json` |

- MEC-NC (empirical) is in every neutrino row by the cluster fold. Its rate is
  each tune's own NC quasi-elastic total, so it is not one function across
  rows: G18_10i and G21_11a share G18_10a's nucleon histograms (asserted);
  AR23/G24 use the central histogram cut where the removal energy turns
  negative. Plane / sigma 0.99992 (G18_10a, AR23), 1.000000 (G18_10i,
  G21_11a); derivatives 3.5e-6 or better. Each earlier row's summary has a
  `mec_nc_empirical_cluster_fold` section.

- The fold is `models/inelastic_fold.py` (`spectrum(species, Lab, Kernel, rule)`),
  independent of the current: the free-nucleon densities f(E*, m, W, Q2), the
  inverted event W/Q2 limits and the W surfaces where a density kinks are
  arguments; `tunes/channels/fold_local_fgm.py` supplies the LocalFGM species
  of any nucleus. With carbon inputs it reproduces the 2026-10-29 prototype to
  4e-16. Spectra below A = 4 are not built (the channel says so).
- DIS-EM: the spectrum follows GENIE's event chain, which uses the cached
  300-knot spline of the low-W reduction factor and the nuclear modification
  of the structure functions; GENIE's spline total, which `sigma` reproduces,
  uses neither. The two factors differ by up to 6% at low W (C12, E = 2.222
  GeV, E' = 1.1 GeV). The spectrum therefore does not integrate to `sigma` for
  DIS-EM; that is GENIE's own inconsistency, reproduced on purpose.
- Accuracy 1e-2 (2026-12-02): the weak RES and DIS folds of a radius-averaged
  state take the grouped fold of the electron channels
  (`inelastic_fold.weak_rule`; a window of W panels per momentum node, 32
  for DIS, and for RES 64 up to 3 GeV, 128 to 6 GeV, 256 above; 16 native
  bins a momentum node; the event convention's state table 32 W nodes).
  Against the full rule on numu C12 (120 points from 0.8 to 5 GeV, both
  conventions): RES-CC 2.5e-4 and DIS-CC 6.2e-4 of the peak, 16 to 100 times
  faster.
  Accuracy 1e-3, which every check in this document uses, keeps the full
  rule ([OBSERVABLES.md](OBSERVABLES.md), neutrino observables).
- Moving W boundaries that coincide (Wcut on a resonance pole) need both
  derivative terms kept; the fold skips empty panels, so the RES kernel keeps
  them explicitly.
- Three derivative defects of the fold were found with the neutrino tune and
  fixed for both tunes: momentum panels of zero width were skipped (two
  resonance caps meet at 1.93 GeV, so d/dMaxNWidthForN2Res was wrong by 100%);
  fixed quadrature edges sitting on a moving cap took the density from one
  side (`inelastic_fold.tie_to_moving` moves such an edge with the cap); the CC
  DIS charm switch-on surface moves with BY-A and BY-B (11% at 6 GeV), so
  `Kernel.boundaries` may now be a function of the nucleon's off-shell mass.
- **Scanner defect, CC DIS charm.** The scanner's nuclear fold sets
  `kISkipKinematicChk`, which drops the charm-hadron threshold from the charm
  part subtracted in CC DIS; GENIE's event chain keeps it
  (`DISKinematicsGenerator.cxx:72`). The library follows GENIE: 3.5% above the
  scanner at W = 2.4 GeV (numu, 3 GeV, C12). `dis.build_scanner_fold`
  reproduces the scanner for the comparison only.
- **Scanner defect, correlated LocalFGM (AR23_20i, G24_20i).** FermiMover
  reads `LFG-MomentumDependentErmv` with `GetParamDef`, and GENIE's
  `Algorithm::GetParam` searches the owned sub-algorithms too
  (`Algorithm.icc`), so the nuclear model's `true` applies: removal energy
  T_Fermi(r) + offset - T(p), negative removal energies thrown again
  (`LFG-ForcePositiveErmv`), which cuts the SRC tail. The scanner reads only
  FermiMover's own registry: it keeps the whole tail and puts the remnant on
  its mass shell. The library follows GENIE's chain and validates against the
  scanner through `res.build_scanner_fold` / `dis.build_scanner_fold` (the same
  code with two switches); the two differ by 2 to 4.5% in the bulk. GENIE's
  own chain has no independent reference yet.
- The nuclear-state inputs of the folds are constants, not channel parameters;
  see "Fixed nuclear-state inputs" at the end.
- **GENIE defect, weak empirical MEC sampler.** MECGenerator bounds its
  rejection by the largest shape value on a 30 x 20 grid of the W, Q2 box,
  which clips the peak, and abandons a cluster state after 1000 tries. GENIE's
  MEC-CC events therefore depart from the model's shape by up to 18% per bin.
  The library keeps the model's shape; `conditional(sampler_cap=True)` exists
  only for the event comparison.
- Pauli blocking of RES is in the fold density as GENIE's XSec applies it on a
  moved nucleon; G18_02a and G18_01a both run `NoPauliBlock`, so it is checked
  only through an overlay (1e-5).
- QEL bins on a Bodek-Ritchie nucleus restrict the centre-of-mass angles to the
  lab lepton bin (`models/nuclear_qel_lepton_bins.py`, using the Nieves panel
  geometry; `nuclear_qel_general.fold_states(..., lepton_bin=)`); totals are
  unchanged.
- SuSAv2 MEC-CC needs the tensor copy with subnormals zeroed: the unpatched
  table reads as empty on macOS.
- G18_10a's Wcut is 1.927862 GeV (from the tune's XML), not the 1.954 of some
  other tunes.
- COH-CC: the total includes Q2 that no muon reaches at fixed E (0.4% at 1 GeV
  on C12); the spectrum cannot contain it, so check 2 adds that sliver back.
  On a free neutron the QEL-CC line reaches E' = E + 1.3 MeV.
- Every generator of the seven rows has a spectrum, so a whole-tune
  `spectrum_bins` needs no `generators=`. Each row's tests check that it equals
  the sum of the channels' own bins on a free proton (numubar, 11 channels,
  DFR included), and on C12 for G18_10a, G18_10i, G21_11a and G18_01a (a C12
  whole tune costs 40 to 65 s, minutes on AR23's per-radius folds, so AR23 and
  G18_02a test the proton only). `spectra_unbuilt.mark` stays as a safety net
  for configurations outside the seven rows.
- **Scanner and DFR.** The scanner evaluates the diffractive model at fixed x,
  y without integrating |t| and returns zero; DFR rests on check 2, whose sigma
  is an independent quadrature.
- The scanner's charm-threshold defect (above) does not touch DIS-CC-CHARM: for
  a charm interaction it tests the event limits itself, so its fold equals
  GENIE's chain there (apart from AR23's tail and binding).
- Lines that double back: a lepton slower in the centre of mass than the
  centre of mass itself passes each lab angle twice (IMD always; QEL-CC-CHARM
  from threshold, 2.57 GeV, to about 2.72 GeV). The bins take up to five pieces
  of the line per bin (`small._segments`).
- DIS-CC-CHARM declares no derivative, as its total; the tune's `spectrum_jvp`
  raises for CKM and charm-mass tangents rather than returning zero.
- IMD-ANH exists for anti-nu_e only.
- Nieves QEL-CC bins for antineutrinos on nuclei can be negative at the 1e-4
  level of sigma (the RPA-corrected density is signed): -5e-4 in the worst of
  8 x 8 bins for anti-nu_e on Ar40 at 1 GeV, -9e-5 for anti-nu_mu in 4 x 4. They
  still add up to sigma. Not compared bin by bin with GENIE (the scanner has
  no reference for NewQELXSec QE).
- Berger-Sehgal COH: `COH-Ro` acts only through the Rein-Sehgal branch GENIE
  uses for pion kinetic energies above 1 GeV (`BergerSehgalCOHPiPXSec2015.cxx`),
  so its derivative is exactly zero at low beam energy, total and spectrum
  alike; finite differences agree (the totals sweep: 0 at 1 GeV, -3.0e-12 at
  20 GeV, matched to 5e-8; the spectrum on C12 for numu: exactly 0 by both at
  1 GeV, autodiff against finite differences 2e-7 at 5 GeV, where
  d ln S / d ln Ro is about -0.16). A physical zero, not a missing dependency.

## Fixed nuclear-state inputs (possible upgrade)

Recorded 2026-12-01 as accepted for now and kept for a future upgrade. The
folds over the nuclear state (RES, DIS, charm DIS, empirical MEC) read these
XML inputs once, when the channel is built, so a spectrum's derivative with
respect to them is not available; they are not in the channel's parameters, so
nothing reports a zero gradient for them, and each channel's notes name them.
The totals do not depend on them (GENIE's RES/DIS/charm totals use a nucleon at
rest; the Bodek-Ritchie QEL and MEC totals already declare no gradient for the
Fermi momentum, a staircase in GENIE).

| Nuclear model (rows) | Fixed inputs of the spectrum | What exposing them needs |
| --- | --- | --- |
| LocalFGM (G18_10a, G18_10i, G21_11a, GEM21_11a) | `NUCL-R0` (vertex radius), `LFG-MomentumMax` | the vertex-radius law and the local Fermi histogram as JAX functions of these inputs, with the moving histogram and radius edges resolved |
| LocalFGM with the correlated tail (AR23_20i, G24_20i) | as above, plus `SRC-Fraction`, `LFG-MomentumCutOff`, the removal-energy offset | in addition the tail weight and the `LFG-ForcePositiveErmv` rejection edge, which moves with the offset |
| Bodek-Ritchie (G18_02a, G18_01a) | `RFG-MomentumCutOff`, the Fermi-momentum table | the tail edge as a moving boundary; the table is GENIE's staircase, so only its continuous use can be differentiated |
