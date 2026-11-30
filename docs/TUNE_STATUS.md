# Tune status

The one place progress is counted. A cell is `pass`, `fail`, `unsupported` or
blank (not yet attempted) for each of the four checks in
[VALIDATION.md](VALIDATION.md). A tune is done when every row of its grid is
`pass` or `unsupported` with a reason.

## Tunes and what they share

The 43 tune directories in the pinned GENIE checkout reduce to the inclusive
configurations below. Tunes on one row differ only in `HadronTransp-Model`
(final-state interactions), which cannot change an inclusive cross section.

| Tunes | Nuclear model | QEL-CC | MEC-CC | RES | COH | State of the total cross section, 2026-11-30 |
| --- | --- | --- | --- | --- | --- | --- |
| G18_10a/b/c/d | LocalFGM | Nieves, dipole | Nieves-Simo-Vacas | Berger-Sehgal | Berger-Sehgal | in the library; all four checks run |
| G18_10i/j | LocalFGM | Nieves, z-expansion | Nieves-Simo-Vacas | Berger-Sehgal | Berger-Sehgal | in the library; QE checked against local splines |
| G24_20i/j/k/l, AR23_20i, N24_20i | LocalFGM with correlated tail | Nieves, z-expansion | SuSAv2 | Berger-Sehgal | Berger-Sehgal | in the library; QE checked only against capped GENIE runs (2.5 to 3%) |
| G21_11a/b/c/d | LocalFGM | SuSAv2 hybrid | SuSAv2 | Berger-Sehgal | Berger-Sehgal | in the library; changed channels within 0.05% |
| GEM21_11a/b/c/d (electrons) | LocalFGM | SuSAv2 hybrid | SuSAv2 | Berger-Sehgal | none | in the library; all four channels within 0.22% |
| G18_02a/b/c/d | Bodek-Ritchie Fermi gas | Llewellyn-Smith | Empirical | Berger-Sehgal | Berger-Sehgal | in the library; changed channels within 0.05% where GENIE is deterministic |
| G18_01a/b | Bodek-Ritchie Fermi gas | Llewellyn-Smith | Empirical | Rein-Sehgal | Rein-Sehgal | in the library; changed channels within 0.1% |

"In the library" means `diff_xsec.tunes.build_tune(tune, probe, target)`
builds every generator of the tune's Default list from its XML, with nothing
`Unsupported`, for muon neutrinos and antineutrinos (electrons for GEM21) on
carbon-12, and its test file `tests/test_tune_<tune>.py` passes. Argon-40 and
other targets are listed per tune below. "Changed channels" are those whose
algorithm differs from G18_10a; the rest are G18_10a's at the tune's parameter
values.

Every declared gradient was compared with finite differences
(`validation/derivative_sweep.py`, one summary per tune under `validation/`).
Across the seven rows none fails; parameters without a gradient are listed per
tune and under "Open defects" below.

Every neutrino row also uses the same Ahrens NC elastic, empirical NC MEC,
KNO-tuned QPM DIS and the same eight small channels (charm DIS, charm QE,
nu-electron, IMD, IMD annihilation, diffractive, Pais hyperon). So after the
first tune, each further row needs at most four new pieces.

Deferred until the rows above work: G00_00a/b/z, GPRD18_10a, MK19_00a,
MAID07_00a, G21_11m, GVLE18_01a, GHE19_00a-d, GDM18_00a/b, GDNu20_01a,
GHNL20_00a, EX00_00a.

## G18_10a_02_11a

`diff_xsec.tunes.build_tune("G18_10a_02_11a", probe, target)` builds all 18
generators from the tune's XML and returns `components`, `total`, `jvp` and
`jacobian`. Status as of 2026-11-30, for muon neutrinos and antineutrinos on
carbon-12 (free proton for diffractive):

- **Summed over all channels the carbon-12 total is within 0.5% of the official
  spline from 1 to 8 GeV for both probes** (`tests/test_tune_g18_10a.py`).
- Check 4 uses the official 250-knot spline for this tune (GENIE v3_06_00),
  reduced with `validation/extract_spline_reference.py` at 50 points per
  decade. The "worst" column is from `validation/g18_10a/spline_summary.json`,
  over 1 to 30 GeV unless a range is given.
- Check 2 and a sample of check 3 are committed tests
  (`tests/test_tune_channels.py`). Check 3 was also run for every parameter a
  channel declares differentiable (`validation/derivative_sweep.py`,
  results in `derivative_summary.json`): 201 gradients, 191 match finite
  differences, 10 are parameters the total does not depend on, none fail.
- Check 1 was run in integrated form (`validation/g18_10a/jittered_check.py`,
  results in `jittered_summary.json`): 28 fit parameters were moved together by
  up to 5%, GENIE's splines were regenerated at the nominal and the moved
  values, and the response sigma(moved)/sigma(nominal) was compared with this
  library's. The column gives the worst disagreement of that response and, in
  brackets, how large the response was.

Share is each channel's fraction of the muon-neutrino carbon-12 total.

| Channel | Algorithm | Share at 1 GeV | Share at 10 GeV | 4 Spline, worst | 2 Integral | 3 Derivative, declared gradients | 1 Native response | Warm time per energy |
| --- | --- | ---: | ---: | --- | --- | --- | --- | --- |
| QEL-CC | NievesQELCCPXSec/Dipole | 34.4% | 4.1% | pass, 0.55%, note a | pass at 2e-3, note b | pass, 43 of 43 | pass, 0.8% (6%), note c | 0.6 s |
| RES-CC | BergerSehgalRESPXSec2014 | 26.0% | 12.2% | pass, 0.09%, note d | pass | pass, 15 of 15 | pass, 0.02% (1%) | 5 ms |
| QEL-NC | AhrensNCELPXSec | 12.6% | 1.4% | pass, 0.01% | pass | pass, 7 of 7 | pass, 0.01% (6%) | 2 ms |
| RES-NC | BergerSehgalRESPXSec2014 | 10.6% | 4.8% | pass, 0.06% | pass | pass, 15 of 15 | pass, 0.07% (2%) | 5 ms |
| MEC-CC | NievesSimoVacasMECPXSec2016 | 9.0% | 1.3% | pass, 0.03% | pass | pass, 1 of 1; NSV-Q3Max has none | not exercised, note e | 50 ms |
| DIS-CC | KNOTunedQPMDISPXSec | 2.8% | 55.6% | pass, 0.07% | pass | pass, 21 of 21, note f | pass, 0.06% (3%) | 10 ms |
| DIS-NC | KNOTunedQPMDISPXSec | 2.0% | 18.1% | pass, 0.13% | pass | pass, 18 of 18, note f | pass, 0.06% (2%) | 10 ms |
| MEC-NC | EmpiricalMECPXSec2015 | 1.9% | 0.2% | pass, 0.01% | pass | pass, 8 of 8; 5 shape parameters do not move the total | pass, 0.01% (6%) | 4 ms |
| COH-CC | BergerSehgalCOHPiPXSec2015 | 0.4% | 0.4% | pass, 0.01% | pass | pass, 4 of 4 | pass, 0.005% (1%) | 30 ms |
| COH-NC | BergerSehgalCOHPiPXSec2015 | 0.3% | 0.2% | pass, 0.01% | pass | pass, 3 of 3 | pass, 0.002% (1%) | 30 ms |
| DIS-CC-CHARM | AivazisCharmPXSecLO | 0 | 1.1% | pass, 0.12% from 5 GeV | pass | none exposed yet | pass, 0.004% (2%) | 30 ms |
| QEL-CC-CHARM | KovalenkoQELCharmPXSec | 0 | 0.4% | pass, 0.01% from 5 GeV | pass | pass, 6 of 6 | not exercised, note e | 1 ms |
| NUE-EL | NuElectronPXSec | <0.01% | <0.01% | pass, 0.03% | closed form | pass, 1 of 1 | not run | <1 ms |
| IMD | BardinIMDRadCorPXSec | 0 | 0 (opens near 11 GeV) | pass, 0.004% at exact knots | closed form | no parameters | not run | <1 ms |
| IMD-ANH | IMDAnnihilationPXSec | electron antineutrino only | | builds; not checked | | | not run | <1 ms |
| QEL-CC-LAMBDA | PaisQELLambdaPXSec | antineutrino only | | pass, 0.01% | pass | pass, 43 of 43 | pass, 0.005% (1%) | 1 ms |
| DFR-CC, DFR-NC | ReinDFRPXSec | free proton only | | pass, 0.06% | pass | pass, 3 of 3 each | not run | 10 ms |

Notes:

- a. At exactly 10 GeV the native Nieves model switches off nuclear effects
  (`IntegralNuclearInfluenceCutoffEnergy`) and the cross section steps by about
  2%. The step is kept; the spline knot there sits between the two sides.
  `NUCL-R0` and the cutoff energy are parameters without a gradient.
- b. The Nieves inner quadrature changes the total by 1.3e-3 when doubled.
- c. The 0.2 to 0.8% scatter, changing sign with energy, is the same size as the
  scatter against the official spline at nominal parameters. GENIE integrates
  this channel with a 500-throw nucleon average.
- d. At 0.5 GeV the port is up to 0.4% from the spline, and 2% just above
  threshold. Not investigated; GENIE caches this model on an internal 100-knot
  spline. The default RES rule has since gone from 12 x 12 to 16 W nodes per
  panel and 20 log-Q2 nodes: 12 log-Q2 nodes were 0.4% low at 60 GeV, 20 are
  within 2e-5 from 5 to 100 GeV, and 16 W nodes keep the Wcut gradient right
  where Wcut equals a resonance mass (G18_01a). The "worst" column for RES is
  from the earlier rule.
- e. None of the 28 moved parameters changes this channel in GENIE, so the
  comparison says nothing. Needs its own parameters (`MEC-CC-XSecScale`,
  `CabibboAngle`).
- f. Wcut is a moving limit. The first DIS rule slid every high-W node when
  Wcut moved; nodes crossing small jumps in the integrand made the total a
  staircase in Wcut and the gradient 6 to 40% wrong. Now only the two panels
  touching Wcut move, and `test_wcut_derivative_is_not_a_staircase` pins it.
  For the Bodek-Yang shape parameters the gradient is exact for the fixed-node
  rule; a census measurement against the slow PDF-grid-aware integral found it
  1 to 4% from the converged derivative. Charm-Mass, PDF-Q2min and the KNO
  shape parameters have no gradient yet.

Two traps found while validating, both now handled in the scripts:

- A 30-knot `gmkspl` spline must not be compared by interpolation. Doing so
  showed apparent 2 to 4% mismatches at 0.7 to 1 GeV that vanished when the
  same knots were used for both sides of a ratio.
- A reduced reference with 20 points per decade showed an apparent 16% charm
  QE deficit just above threshold; at the official knots it is 0.01%.

### Left for this tune

1. Check 1 for MEC-CC, charm QE, NUE-EL, IMD and DFR with parameters that move
   them, and a second seed for the rest.
2. Gradients for charm DIS, `NSV-Q3Max`, `NUCL-R0` and the DIS parameters
   listed in note f; PDF-grid panels for the DIS shape gradients.
3. Ar40, O16 and Fe56 for every channel of this tune against a reference (the
   census did Ar40 with glue; the later tunes checked their changed channels
   on these nuclei through the library), and electron and tau flavours.
4. IMD-ANH against an electron-antineutrino reference.
5. Differential lepton spectra. Everything above is totals.
6. Structural inputs still come from fixture manifests under `config/` and two
   files under `audit/`; move them next to the channel modules.
7. Memory: one probe of the tune with gradients compiled holds about 6 GB
   (2.4 GB of it the RES gradient program). Run it alone through
   `scripts/memguard.py`.

## AR23_20i_00_000 and G24_20i_00_000

The two are configured identically; G24_20i_06_22c differs only in
`SRC-Fraction` (0.151364), which moves QEL-CC by 0.02 to 0.13%. All three build
through the library for muon neutrinos and antineutrinos on C12 and Ar40
(`tests/test_tune_g24_20i.py`, 35 tests). References are local `gmkspl` runs at
exact knots (`validation/g24_20i/native_knots.json`).

| Channel | Algorithm | Module | Agreement | Gradients |
| --- | --- | --- | --- | --- |
| QEL-CC on nuclei | NievesQELCCPXSec/ZExp on LocalFGM with correlated tail | `channels/qe_nieves_correlated.py` | within 2.5% (neutrinos) and 3% (antineutrinos) of capped GENIE runs, note h | 49 of 52; removal-energy offset withdrawn, note i |
| QEL-CC on free nucleons | NievesQELCCPXSec/ZExp | `channels/qe.py` | 0.04% | as G18_10i |
| MEC-CC | SuSAv2MECPXSec | `channels/mec_susav2.py` (from G21_11a) | 0.02% in the census; the test holds it to 5e-4, note g | as G21_11a |
| QEL-NC, MEC-NC | as G18_10a, at this tune's QEL-Ma | `channels/qe.py`, `channels/mec.py` | 0.001% | as G18_10a |
| RES, DIS, COH and the small channels | as G18_10a, at this tune's values | unchanged | build, finite and positive; not compared separately | as G18_10a |

- g. Local GENIE returns zero for SuSAv2 MEC: its reader fails on one
  subnormal number in the carbon tensor file on this machine. References were
  made from a copy with that number set to zero; the library reads the
  original file and takes that number as zero.
- h. The native reference is the limit here. With this nuclear model GENIE's
  nominal integration (100000 evaluations) does not finish one knot in five
  minutes locally, and with the cap lowered its answer moves non-monotonically:
  20 to 30% low at 600 evaluations, 3 to 10% low at 2400, within 1% of the port
  at 9600. The neutrino knots are from a cap of 9600, the antineutrino knots
  (two per target) from a cap of 150. A proper check needs an official AR23_20i
  spline.
- i. Fixed: a single momentum rule for the Fermi sphere and the tail moved its
  nodes with `SRC-Fraction` across kinks of the response, and the gradient was
  15% off. Sphere and tail are now integrated separately and mixed with their
  analytic share; `SRC-Fraction` and `LFG-MomentumCutOff` agree with finite
  differences to 1e-9 and 2e-8 and pass the three-step test. The
  removal-energy offset `RFG-NucRemovalE` has no gradient here: autodiff is
  0.05 to 0.7% from finite differences because the kernel's angular-integral
  derivative is wrong at isolated nucleon states. The constant-removal channels
  of G18_10a and G21_11a use the same kernel and pass (1.3e-5 and 4e-11
  against 1e-4).

The gradient sweep ran at 1 GeV on C12 only. QEL-CC costs about 3 s per energy
below 10 GeV and 0.05 s above. `DIS-XSecScale` appears in this tune's tunable
set but the pinned `QPMDISPXSec` does not read it; `DIS-CC-XSecScale` keeps its
default 1.032.

## G18_10i_00_000

Differs from G18_10a only in the axial form factor of QEL-CC
(NievesQELCCPXSec/ZExp). Census of 2026-11-30 against local `gmkspl`
references at exact knots (`out/tune-census/g18_10i/`). **The library builds it
as is**: `build_channel(resolve_tune("G18_10i_00_000"), "QEL-CC", probe, target)`.

| Probe, target | Knots | Mean | Range | Knots beyond 1% |
| --- | ---: | ---: | --- | ---: |
| neutrino, C12, below 10 GeV | 15 | +0.04% | -0.55% to +0.75% | 0 |
| antineutrino, C12, below 10 GeV | 15 | -0.02% | -1.9% to +2.3% | 3 |
| neutrino, Ar40, 1 to 5.4 GeV | 9 | -0.01% | -0.44% to +0.47% | 0 |
| antineutrino, Ar40, 1 to 5.5 GeV | 9 | +0.08% | -0.45% to +1.6% | 1 |
| neutrino, C12, above 10 GeV | 4 | +0.57% | +0.55% to +0.63% | 0 |
| antineutrino, C12, above 10 GeV | 4 | -0.34% | -0.41% to -0.26% | 0 |

- The antineutrino outliers are the size of GENIE's own noise: two `gmkspl`
  seeds differ from each other by 2.0% rms (4.9% at worst) at the same carbon
  knots, and the port's finer rule moves those points by 0.1% or less.
- Above 10 GeV, where GENIE is deterministic, the port is steadily 0.6% high
  for neutrinos and 0.3% low for antineutrinos. G18_10a shows the same offsets
  against the official spline. Not understood yet; within tolerance.
- The channel declares 50 parameters, 48 with gradients (BBA07, the magnetic
  moments, `QEL-T0`, `QEL-Tcut`, `QEL-FA0`, `QEL-Z_A1..4`, `CabibboAngle`, the
  scale and the removal energy). `QEL-Z_A1` and `QEL-FA0` were checked against
  finite differences (2e-11).

Every other channel is G18_10a's, so this tune is at the same state as
G18_10a.

## G18_02a_00_000

Bodek-Ritchie Fermi gas instead of the local Fermi gas. In the library for
muon neutrinos and antineutrinos (`tests/test_tune_g18_02a.py`, 52 tests);
G18_02b/c/d build through the same code. References are local `gmkspl` runs at
exact knots (`validation/g18_02a/native_knots.json`); where GENIE averages
thrown nucleons they are means over five or six seeds. The test holds the port
to 5e-4 where GENIE is deterministic and to 1% (or three standard errors of
the seed mean) below 10 GeV.

| Channel | Algorithm | Module | Targets | Agreement where GENIE is deterministic | Agreement below 10 GeV | Gradients |
| --- | --- | --- | --- | --- | --- | --- |
| QEL-CC on nuclei | LwlynSmithQELCCPXSec/Dipole through NewQELXSec | `channels/qe_llewellyn_smith.py` | C12, O16, Ar40, Fe56 | 0.008% above 10 GeV (0.1% at one Ar40 knot) | 0.2% rms against the seed mean, note k | 44 of 44 |
| QEL-CC on free nucleons | LwlynSmithQELCCPXSec/Dipole | same | p, n | 0.03% | | |
| QEL-NC | AhrensNCELPXSec with Fermi-gas suppression | `channels/qe_ahrens_fermi_gas.py` | C12 | 0.003% | | 9 of 9 |
| MEC-CC | EmpiricalMECPXSec2015, a fraction of CCQE | `channels/mec_empirical.py` | C12 | 0.008% above 10 GeV | inherited from QEL-CC | 45 of 45; 5 shape parameters do not move the total |
| MEC-NC | EmpiricalMECPXSec2015 | same | C12 | 0.003% | | 10 of 10; 5 shape parameters do not move the total |

The Fermi momentum of the recoil species (the Pauli edge) and the removal
energy have gradients that pass the three-step test. The Fermi momentum of the
struck species and `RFG-MomentumCutOff` have none: GENIE tabulates the
Bodek-Ritchie distribution on a fixed momentum grid and compares each grid
point with them, so GENIE's own total is a staircase in both
(`test_staircase_parameters_are_not_declared_differentiable`). Deuterium
QEL-CC raises `Unsupported`; GENIE uses a tabulated momentum distribution
there, and the port was 0.7% low.

- k. Below 10 GeV GENIE averages this channel over 500 thrown nucleons, so its
  spline is noisy: one seed scatters by 0.66% rms on C12 and 0.8% on Ar40.
  Against the mean of five or six seeds the port's scatter is 0.2% rms with a
  mean of +0.06 to +0.10%. Above 10 GeV GENIE is deterministic and the port
  agrees to 1e-4, with none of the offset seen for the Nieves model.

Gradients checked against finite differences: `QEL-Ma` in every channel
(2e-8 or better), the empirical CC fraction and the Fermi momentum. A native
run at `QEL-Ma` = 1.05 matches the port to 1e-4 above the cutoff.

## G18_01a_00_000

Equals G18_02a except for resonance and coherent production. In the library
for muon neutrinos and antineutrinos, and for the tuned variant
G18_01a_02_11a, whose XML moves `RES-Ma`, `Wcut` and `RES-CC-XSecScale`
(`tests/test_tune_g18_01a.py`, 66 tests). References are local `gmkspl` runs
at exact knots, 0.5 to 10 GeV (`validation/g18_01a/native_knots.json`); both
models are deterministic in GENIE. The QE, MEC and NC channels are G18_02a's.

| Channel | Algorithm | Module | Targets | Agreement | Gradients |
| --- | --- | --- | --- | --- | --- |
| RES-CC | ReinSehgalRESPXSec/NoPauliBlock | `channels/res.py` | free p and n, C12; Ar40 as 18 p + 22 n | 0.03% (test holds it to 1e-3) | 10 of 10, note l |
| RES-NC | ReinSehgalRESPXSec/NoPauliBlock | same | same | 0.005% | 10 of 10 |
| COH-CC, COH-NC | ReinSehgalCOHPiPXSec | `channels/coherent_rein_sehgal.py` | C12, Ar40 | 0.003% (test holds it to 2e-4) | 3 of 3 each |

- l. The free-nucleon Rein-Sehgal kernel gives a Wcut gradient 6% low at this
  tune, because Wcut = 1.7 coincides with the D13(1700) and D33(1700) masses.
  The builder uses the nuclear kernel at A = 1 for every target, which gives
  the right gradient, and the three-step Wcut test passes. The
  `WithPauliBlock` configuration builds through the same kernel but has no
  GENIE reference here.

Below 0.4 GeV a 30-knot spline differs from the port by up to a factor of two
where the cross section is under 1e-5 of its plateau; at GENIE's own cache
energies the port agrees, so this is GENIE's cache interpolation.

## G21_11a_00_000

In the library for muon neutrinos and antineutrinos (`tests/test_tune_g21_11a.py`,
63 tests). References are local `gmkspl` runs at exact knots from 0.2 to 20 GeV
(`validation/g21_11a/native_knots.json`); GENIE integrates all of them
deterministically or with VEGAS at 5e-4.

| Channel | Algorithm | Module | Targets | Agreement | Gradients |
| --- | --- | --- | --- | --- | --- |
| QEL-CC on nuclei | HybridXSecAlgorithm/SuSAv2-QEL, which sends nuclei to SuSAv2QELPXSec | `channels/qe_susav2.py` | He4, C12, O16, Ar40, Fe56 | 0.01% | 2 of 2 on C12, 6 of 6 on Ar40 |
| QEL-CC on free nucleons | the hybrid sends these to LwlynSmithQELCCPXSec/Dipole | `channels/qe_llewellyn_smith.py` | p, n | 0.03% | 42 of 42 |
| MEC-CC | SuSAv2MECPXSec | `channels/mec_susav2.py` | He4, C12, O16, Ar40, Fe56 | 0.01%, notes g and j | 2 of 2 on C12, 6 of 6 on Ar40; `NSV-Q3Max` has none |
| RES-CC, RES-NC | as G18_10a, at this tune's values | `channels/res.py` | free p | 0.01% | as G18_10a |
| DIS-CC, DIS-NC | as G18_10a, at this tune's values | `channels/dis.py` | free p | 0.05% | as G18_10a |
| COH, NC and the small channels | as G18_10a | unchanged | | build, finite and positive | as G18_10a |

This tune's tunable set is empty, so RES-Ma is 1.12, Wcut 1.7, the scales 1.0,
and the resonance list adds F17(1970); RES and DIS were checked at these values
because no earlier tune used them.

- j. Fixed: the SuSAv2 MEC integral returned NaN when the energy was exactly a
  multiple of 5 MeV (0.5, 1.0 GeV), from a cosine one unit in the last place
  outside [-1, 1]. `models/mec_general.py` now clips it, and
  `test_mec_total_at_energies_on_the_tensor_grid` pins it. `NSV-Q3Max` has no
  gradient: at this tune's 2.0 it sits exactly at the edge of the tensor
  table, where the three-step test disagrees.

## GEM21_11a_00_000 (electrons)

`build_tune("GEM21_11a_00_000", 11, target)` builds all four generators on C12
and Ar40, and QEL-EM, RES-EM and DIS-EM on a free proton or neutron (GENIE has
no MEC-EM there). GEM21_11b/c/d differ only in `HadronTransp-Model` and build
through the same code (`tests/test_tune_gem21_11a.py`, 77 tests). Other
charged leptons raise `Unsupported`; neutrinos return nothing. References are
unmodified local `gmkspl` runs at exact knots
(`validation/gem21_11a/native_knots.json`); the carbon RES-EM entry is 6 p + 6 n
of the free-nucleon knots.

| Channel | Algorithm | Module | Targets | Agreement | Gradients | Warm time per energy |
| --- | --- | --- | --- | --- | --- | --- |
| QEL-EM on nuclei | HybridXSecAlgorithm/SuSAv2-QEL with the EM tensors | `channels/qe_susav2.py` | C12, Ar40 | 7e-5 | 2 of 2 on C12, 6 of 6 on Ar40 | 0.26 s |
| QEL-EM on free nucleons | the hybrid sends these to RosenbluthPXSec (BBA07) | same | p, n | 1e-6 | 25 of 25 on p; 39 of 40 on n, one does not move it | |
| MEC-EM | SuSAv2MECPXSec with the EM tensor | `channels/mec_susav2.py` | C12, Ar40 (Fe56 converges, no reference) | 1.5e-4 | 3 of 3 on C12, 6 of 6 on Ar40; `NSV-Q3Max` has none | 0.13 s |
| RES-EM | BergerSehgalRESPXSec2014/EM-NoPauliBlock | `channels/res_berger_sehgal_em.py` | p, n, C12 | 4e-4; 1e-6 above 1.9 GeV | 8 of 8 | 2 ms |
| DIS-EM | KNOTunedQPMDISPXSec with the photon | `channels/dis_kno_em.py` | p, n, C12 | 0.22% from 0.30 GeV, note n | 27 of 27; `PDF-Q2min` has none | 0.21 s |

- m. Resolved: the 35 XML keys of RES-EM and DIS-EM were mapped from the tune
  one by one. None differs from the prototype's defaults, so the census totals
  stand.
- n. Resolved: an unmodified DIS-EM run on C12 took 18 minutes (the cost is
  GENIE's free-nucleon cache, not the number of knots). The port is within
  0.06 to 0.22% of it from 0.30 GeV; the earlier outliers below 0.7 GeV came
  from the capped reference. DIS-EM does not use the fixed panels of
  `channels/dis.py`: for electrons below 2 GeV most of the cross section sits
  at Q2 < 1 GeV^2, where the integrand follows the kinks of the PDF grid, and
  those panels were 2% off at 0.3 GeV. It integrates W on panels that end where
  the Bodek-Yang scaling variable crosses a PDF knot.
- GENIE's electron coupling in the DIS model is alpha^2 pi^2 / (2 sin^4
  theta_W Q^4), so DIS-EM scales as 1/sin^4 of `WeinbergAngle`. Reproduced as
  it is.
- RES-EM with Pauli blocking raises `Unsupported`.

The original carbon prototype still runs: `examples/c12.py` reproduces the
2026-10-29 snapshot bit for bit and its 88 tests pass (those were run before
the memory rules, without the guard). A checked double-differential prediction
takes 6 to 9.5 s per point warm and a one-parameter derivative 1.7 to 3.3 s.

The double-differential prediction is still carbon-only: the nuclear fold for
RES and DIS hard-codes carbon's masses, density and nucleon counts
(`models/nuclear_c12.py`, `observables/inelastic_c12.py`). Generalising it to
other nuclei is estimated at 200 to 300 lines plus a scanner check.

## Open defects

Across the seven rows. None blocks a total; each is either a parameter
declared without a gradient (asking for its derivative raises, it is never
treated as zero), a check with a weak reference, or an unexplained offset
within tolerance.

| Where | What | State |
| --- | --- | --- |
| Nieves QEL-CC (G18_10a, G18_10i) | port 0.6% high for neutrinos and 0.3% low for antineutrinos above 10 GeV, where GENIE is deterministic | not understood; within the 1% end-to-end tolerance |
| Nieves QEL-CC, correlated tail (G24, AR23) | removal-energy offset: the kernel's angular-integral derivative is wrong at isolated nucleon states (0.05 to 0.7% in the total) | no gradient declared; passes at 1.3e-5 without the tail |
| Nieves QEL-CC, correlated tail (G24, AR23) | check 4 only against capped GENIE runs (2.5% neutrinos, 3% antineutrinos) | needs an official AR23_20i spline |
| Nieves QEL-CC | `NUCL-R0` and `IntegralNuclearInfluenceCutoffEnergy` | no gradient: clipped vertex law, and a step |
| Bodek-Ritchie QEL-CC and MEC-CC (G18_02a, G18_01a) | struck-species Fermi momentum and `RFG-MomentumCutOff` | no gradient: GENIE's own total is a staircase in both |
| QEL-CC on deuterium (G18_02a, G18_01a) | port 0.7% low | `Unsupported` |
| SuSAv2 MEC and Nieves-Simo-Vacas MEC | `NSV-Q3Max` | no gradient at the table edge |
| DIS-CC, DIS-NC, DIS-EM | `PDF-Q2min`, `Charm-Mass` and the KNO shape parameters; Bodek-Yang shape gradients 1 to 4% from the converged derivative on the fixed-node rule (neutrino DIS) | no gradient for the first group; the second needs the PDF-knot panels DIS-EM already uses |
| DIS-CC-CHARM | no gradients exposed | to do |
| RES-EM | Pauli-blocked configuration | `Unsupported` |
| Local GENIE | SuSAv2 MEC reader fails on one subnormal number in the carbon tensor file | native defect; references use a copy with it set to zero |
| Local GENIE | `GXMLPATH` from `setup_m5.sh` shadows tuned `CommonParam.xml` | unset it for every native run (docs/VALIDATION.md) |
