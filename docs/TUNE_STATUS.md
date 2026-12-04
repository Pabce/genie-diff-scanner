# Tune status

The one place progress is counted. For each tune, every generator of its
Default list gets a cell for each of the four checks in
[VALIDATION.md](VALIDATION.md): `pass`, `fail`, `open` (not run), or a reason
(`closed form`, `no XML parameters`, `none declared`). A tune is done when every
cell is `pass` or a reason. The grids below are generated from the validation
summaries by `validation/status_grid.py --write`; do not edit them by hand.

## Tunes and what they share

The 43 tune directories in the pinned GENIE checkout reduce to the inclusive
configurations below. Tunes on one row differ only in `HadronTransp-Model`
(final-state interactions), which cannot change an inclusive cross section.

| Tunes | Nuclear model | QEL-CC | MEC-CC | RES | COH | State, 2026-11-30 |
| --- | --- | --- | --- | --- | --- | --- |
| G18_10a/b/c/d | LocalFGM | Nieves, dipole | Nieves-Simo-Vacas | Berger-Sehgal | Berger-Sehgal | pass |
| G18_10i/j | LocalFGM | Nieves, z-expansion | Nieves-Simo-Vacas | Berger-Sehgal | Berger-Sehgal | pass |
| G24_20i/j/k/l, AR23_20i, N24_20i | LocalFGM with correlated tail | Nieves, z-expansion | SuSAv2 | Berger-Sehgal | Berger-Sehgal | pass |
| G21_11a/b/c/d | LocalFGM | SuSAv2 hybrid | SuSAv2 | Berger-Sehgal | Berger-Sehgal | pass |
| GEM21_11a/b/c/d (electrons) | LocalFGM | SuSAv2 hybrid | SuSAv2 | Berger-Sehgal | none | pass |
| G18_02a/b/c/d | Bodek-Ritchie Fermi gas | Llewellyn-Smith | Empirical | Berger-Sehgal | Berger-Sehgal | pass |
| G18_01a/b | Bodek-Ritchie Fermi gas | Llewellyn-Smith | Empirical | Rein-Sehgal | Rein-Sehgal | pass |

All seven rows pass every cell of their grids as of 2026-11-30 (totals only;
lepton spectra, from 2026-12-01, are tracked in [SPECTRA.md](SPECTRA.md)). `genie_diff_scanner.tunes.build_tune(tune, probe, target)` builds every generator of
each row from the tune's XML, with nothing `Unsupported`, and returns
`components`, `total`, `jvp` and `jacobian`. Each row has a test file
`tests/test_tune_<tune>.py`.

Deferred until the rows above are done: G00_00a/b/z, GPRD18_10a, MK19_00a,
MAID07_00a, G21_11m, GVLE18_01a, GHE19_00a-d, GDM18_00a/b, GDNu20_01a,
GHNL20_00a, EX00_00a.

## How the cells were filled

- **1 Moved parameters** (`validation/jittered_check.py`, summaries
  `validation/<tune>/jittered_*.json`): every XML parameter of the tune's
  changed channels is moved by up to 5% at once, GENIE's spline is made at the
  moved and at the nominal values, and the response sigma(moved)/sigma(nominal)
  is compared with this library's at GENIE's own knots. The cell gives the
  worst disagreement of the response and how large the response was. A key is
  edited only in `CommonParam.xml` and the XML files of the channel's own
  algorithm chain; keys GENIE reads with `GetParamDef` from source defaults are
  inserted into the reading algorithm's parameter set. For channels GENIE
  averages over thrown nucleons the rule is the mean of the deviations (within
  0.5%, no knot beyond 3%).
- **2 Quadrature**: the default rule against a finer one, in the tune's test file.
- **3 Gradients** (`validation/derivative_sweep.py`, summaries
  `validation/<tune>/derivative_summary.json`): every declared gradient against
  this library's finite differences at two steps. `inactive` counts parameters
  the total does not depend on.
- **4 Standard matrix** (`validation/check4_matrix.py`, summaries
  `validation/<tune>/matrix_summary.json`): muon and electron neutrinos and
  antineutrinos (electrons for GEM21) on free p and n, C12, O16, Ar40 and Fe56
  at 16 knots from 0.1 to 100 GeV (10 for GEM21), against GENIE's official
  spline where one exists, otherwise against local `gmkspl` runs at their own
  knots (`validation/local_matrix.py`). 1% relative where the reference is above
  1% of the channel's peak, 1% of the peak below that. For QE and empirical
  MEC averaged over thrown nucleons, the cross-section-weighted mean deviation
  below 10 GeV (over all knots for the correlated nuclear model, which also
  throws above 10 GeV) within 1%, and no knot carrying at least 10% of the
  channel's peak beyond 10%. A plain mean let one or two knots just above
  threshold, where a single GENIE spline scatters by 5 to 10%, decide.

References: official GENIE v3_06_00 splines for G18_10a, G18_02a and AR23_20i;
v3_04_00 for G21_11a and G18_01a; local `gmkspl` runs (GENIE b230cbdd6,
`GXMLPATH` cleared) for G18_10i and GEM21_11a. The official files are reduced
to `out/official-splines/<tune>/reduced.json`.

"as G18_10a" (or another tune) means the channel is that tune's module and
configuration and that check was run there.

## G18_10a_02_11a

<!-- grid:g18_10a -->
State: **pass**

| Channel | 1 Moved parameters | 2 Quadrature | 3 Gradients | 4 Standard matrix |
| --- | --- | --- | --- | --- |
| COH-CC-PION | pass, 5e-05 on 0.93% | pass | pass, 4 ok | pass, 16 pairs, 8e-04 |
| COH-NC-PION | pass, 2e-05 on 0.92% | pass | pass, 3 ok | pass, 16 pairs, 3e-04 |
| DFR-CC | pass, 1e-04 on 2.3% | pass | pass, 3 ok | pass, 4 pairs, 8e-04 |
| DFR-NC | pass, 1e-04 on 2.3% | pass | pass, 3 ok | pass, 4 pairs, 8e-04 |
| DIS-CC | pass, 6e-04 on 3.1% | pass | pass, 21 ok, 1 inactive | pass, 24 pairs, 8e-04 |
| DIS-CC-CHARM | pass, 4e-05 on 2.3% | pass | none declared | pass, 24 pairs, 6e-04 |
| DIS-NC | pass, 6e-04 on 2.1% | pass | pass, 18 ok, 4 inactive | pass, 24 pairs, 4e-04 |
| IMD | no XML parameters | closed form | none declared | pass, 5 pairs, 3e-04 |
| IMD-ANH | no XML parameters | closed form | none declared | pass, 5 pairs, 2e-04 |
| MEC-CC | pass, 9e-05 on 4.5% | pass | pass, 1 ok | pass, 16 pairs, 0.19% |
| MEC-NC | pass, 1e-04 on 6% | pass | pass, 8 ok, 5 inactive | pass, 16 pairs, 9e-04 |
| NUE-EL | pass, 7e-11 on 0.68% | closed form | pass, 1 ok | pass, 20 pairs, 3e-04 |
| QEL-CC | pass, mean 0.24% on 6.1% | pass | pass, 43 ok | pass, 20 pairs, weighted mean 0.49% |
| QEL-CC-CHARM | pass, 8e-06 on 2% | pass | pass, 6 ok | pass, 12 pairs, 0.2% |
| QEL-CC-LAMBDA | pass, 5e-05 on 0.77% | pass | pass, 43 ok | pass, 12 pairs, 0.48% |
| QEL-NC | pass, 1e-04 on 6% | pass | pass, 7 ok | pass, 24 pairs, 9e-04 |
| RES-CC | pass, 2e-04 on 0.97% | pass | pass, 15 ok | pass, 24 pairs, 0.9% |
| RES-NC | pass, 2e-04 on 2.4% | pass | pass, 15 ok | pass, 24 pairs, 0.83% |
| **Total** | | | | pass, 24 pairs, 0.17% |
<!-- /grid:g18_10a -->

- a. At 10 GeV (`IntegralNuclearInfluenceCutoffEnergy`) GENIE switches Nieves
  QE from the nuclear average to one nucleon at rest at the centre, a step of
  about 2%. The step is kept. `NUCL-R0` and the cutoff energy have no gradient.
- b. Fixed 2026-11-30: for a nucleon at rest (free, or above the cutoff) the
  cross section sits in a forward sliver of the scattering cosine that the
  angular rule sampled with one or two nodes. Free-nucleon QE was 2% low at
  63 GeV and 6% at 100 GeV, and nuclear QE above the cutoff +0.55% (neutrino)
  and -0.47% (antineutrino) off the official spline, the offset earlier
  recorded as not understood. The cosine is now also cut where Q2 is 0.25, 1,
  4, 16 and 64 GeV^2 (`forward_q2_cuts`); both agree to 3e-4. Values below the
  cutoff are unchanged.
- c. RES just above threshold (0.4 to 0.6 GeV) is up to 0.9% from the spline;
  GENIE interpolates this model from an internal 100-knot cache.
- d. DIS: Wcut is a moving limit and only the two panels touching it move
  (`test_wcut_derivative_is_not_a_staircase`). Fixed 2026-11-30: for CC the
  density jumps where the slow-rescaled charm term switches on, along a curve
  that moves with `BY-A` and `BY-B`; fixed nodes missed that edge, and the
  `BY-B` gradient was 4% from finite differences. Each log-Q2 row is now also
  cut on that curve (implicit-function derivative of the edge); `BY-A` and
  `BY-B` agree with the converged slope to 3e-4 (NC, which has no such edge,
  to 1e-3). `PDF-Q2min`, `Charm-Mass` and the KNO shape parameters have no
  gradient.
- e. Charm QE reads its six parameters with `GetParamDef`; check 1 inserted them
  into `KovalenkoQELCharmPXSec.xml`. IMD has no XML parameter.
- Memory: the whole-tune derivative test now takes the Jacobian one column at a
  time; one probe with every gradient program compiled at once holds about 6 GB.

## G18_10i_00_000

<!-- grid:g18_10i -->
State: **pass**

| Channel | 1 Moved parameters | 2 Quadrature | 3 Gradients | 4 Standard matrix |
| --- | --- | --- | --- | --- |
| QEL-CC | pass, mean 0.28% on 11% | pass | pass, 48 ok | pass, 20 pairs, weighted mean 0.63% |
| COH-CC-PION | pass, 5e-05 on 0.93% (as G18_10a) | pass (as G18_10a) | pass, 4 ok (as G18_10a) | pass, 16 pairs, 8e-04 (as G18_10a) |
| COH-NC-PION | pass, 2e-05 on 0.92% (as G18_10a) | pass (as G18_10a) | pass, 3 ok (as G18_10a) | pass, 16 pairs, 3e-04 (as G18_10a) |
| DFR-CC | pass, 1e-04 on 2.3% (as G18_10a) | pass (as G18_10a) | pass, 3 ok (as G18_10a) | pass, 4 pairs, 8e-04 (as G18_10a) |
| DFR-NC | pass, 1e-04 on 2.3% (as G18_10a) | pass (as G18_10a) | pass, 3 ok (as G18_10a) | pass, 4 pairs, 8e-04 (as G18_10a) |
| DIS-CC | as G18_10a (as G18_02a) | as G18_10a (as G18_02a) | pass, 21 ok, 1 inactive (as G18_10a) | pass, 24 pairs, 6e-04 (as G18_02a) |
| DIS-CC-CHARM | pass, 4e-05 on 2.3% (as G18_10a) | pass (as G18_10a) | none declared (as G18_10a) | pass, 24 pairs, 6e-04 (as G18_10a) |
| DIS-NC | as G18_10a (as G18_02a) | as G18_10a (as G18_02a) | pass, 18 ok, 4 inactive (as G18_10a) | pass, 24 pairs, 4e-04 (as G18_02a) |
| IMD | no XML parameters (as G18_10a) | closed form (as G18_10a) | none declared (as G18_10a) | pass, 5 pairs, 3e-04 (as G18_10a) |
| IMD-ANH | no XML parameters (as G18_10a) | closed form (as G18_10a) | none declared (as G18_10a) | pass, 5 pairs, 2e-04 (as G18_10a) |
| MEC-CC | pass, 9e-05 on 4.5% (as G18_10a) | pass (as G18_10a) | pass, 1 ok (as G18_10a) | pass, 16 pairs, 0.19% (as G18_10a) |
| MEC-NC | as G18_10a (as G21_11a) | as G18_10a (as G21_11a) | pass, 8 ok, 5 inactive (as G18_10a) | pass, 16 pairs, 9e-04 (as G21_11a) |
| NUE-EL | pass, 7e-11 on 0.68% (as G18_10a) | closed form (as G18_10a) | pass, 1 ok (as G18_10a) | pass, 20 pairs, 3e-04 (as G18_10a) |
| QEL-CC-CHARM | pass, 8e-06 on 2% (as G18_10a) | pass (as G18_10a) | pass, 6 ok (as G18_10a) | pass, 12 pairs, 0.2% (as G18_10a) |
| QEL-CC-LAMBDA | as G18_10a (as G18_02a) | as G18_10a (as G18_02a) | pass, 43 ok (as G18_10a) | pass, 12 pairs, 0.48% (as G18_02a) |
| QEL-NC | as G18_10a (as G21_11a) | as G18_10a (as G21_11a) | pass, 7 ok (as G18_10a) | pass, 24 pairs, 9e-04 (as G21_11a) |
| RES-CC | as G18_10a (as G18_02a) | as G18_10a (as G18_02a) | pass, 15 ok (as G18_10a) | pass, 24 pairs, 0.91% (as G18_02a) |
| RES-NC | as G18_10a (as G18_02a) | as G18_10a (as G18_02a) | pass, 15 ok (as G18_10a) | pass, 24 pairs, 0.85% (as G18_02a) |
| **Total** | | | | not compared: the local reference covers only the channels above |
<!-- /grid:g18_10i -->

Differs from G18_10a in the axial form factor of QEL-CC (NievesQELCCPXSec/ZExp)
and, being the untuned 00_000 configuration, in parameter values. Every other
generator is identical (algorithm, every parameter, resonance list) to a channel
of G18_10a, G18_02a_00_000 or G21_11a_00_000, which
`tests/test_tune_g18_10i.py` asserts for all four flavours; those cells are
taken from that tune. The QE matrix is against local `gmkspl` runs with 41
knots to 100 GeV on all six targets.

## AR23_20i_00_000 = G24_20i_00_000

<!-- grid:g24_20i -->
State: **pass**

| Channel | 1 Moved parameters | 2 Quadrature | 3 Gradients | 4 Standard matrix |
| --- | --- | --- | --- | --- |
| MEC-CC | pass, 4e-05 on 2.7% | pass (as G21_11a) | pass, 8 ok (as G21_11a) | pass, 16 pairs, 0.47% |
| QEL-CC | pass, mean 6e-04 on 23% | pass | pass, 49 ok | pass, 20 pairs, weighted mean 0.51% |
| COH-CC-PION | as G18_10a | as G18_10a | pass, 4 ok (as G18_10a) | pass, 16 pairs, 8e-04 |
| COH-NC-PION | as G18_10a | as G18_10a | pass, 3 ok (as G18_10a) | pass, 16 pairs, 3e-04 |
| DFR-CC | as G18_10a | as G18_10a | pass, 3 ok (as G18_10a) | pass, 4 pairs, 8e-04 |
| DFR-NC | as G18_10a | as G18_10a | pass, 3 ok (as G18_10a) | pass, 4 pairs, 8e-04 |
| DIS-CC | as G18_10a | as G18_10a | pass, 21 ok, 1 inactive (as G18_10a) | pass, 24 pairs, 0.13% |
| DIS-CC-CHARM | as G18_10a | as G18_10a | none declared | pass, 24 pairs, 6e-04 |
| DIS-NC | as G18_10a | as G18_10a | pass, 18 ok, 4 inactive (as G18_10a) | pass, 24 pairs, 0.1% |
| IMD | no XML parameters | closed form | none declared | pass, 5 pairs, 3e-04 |
| IMD-ANH | no XML parameters | closed form | none declared | pass, 5 pairs, 2e-04 |
| MEC-NC | as G18_10a | as G18_10a | pass, 8 ok, 5 inactive (as G18_10a) | pass, 16 pairs, 9e-04 |
| NUE-EL | as G18_10a | closed form | pass, 1 ok (as G18_10a) | pass, 20 pairs, 3e-04 |
| QEL-CC-CHARM | as G18_10a | as G18_10a | pass, 6 ok (as G18_10a) | pass, 12 pairs, 0.2% |
| QEL-CC-LAMBDA | as G18_10a | as G18_10a | pass, 43 ok (as G18_10a) | pass, 12 pairs, 0.48% |
| QEL-NC | as G18_10a | as G18_10a | pass, 7 ok (as G18_10a) | pass, 24 pairs, 9e-04 |
| RES-CC | as G18_10a | as G18_10a | pass, 15 ok (as G18_10a) | pass, 24 pairs, 0.9% |
| RES-NC | as G18_10a | as G18_10a | pass, 15 ok (as G18_10a) | pass, 24 pairs, 0.84% |
| **Total** | | | | pass, 24 pairs, 0.16% |
<!-- /grid:g24_20i -->

The two are configured identically; G24_20i_06_22c differs only in
`SRC-Fraction` (0.151364), which moves QEL-CC by 0.02 to 0.13%. QEL-CC is
`channels/qe_nieves_correlated.py`, MEC-CC is G21_11a's SuSAv2 module.

- With the correlated nuclear model local GENIE cannot integrate QE at nominal
  settings (its adaptive angular integral does not converge for the thrown
  nucleons); the moved-parameter check used a cap of 9600 evaluations for both
  runs. The official v3_06_00 spline settles the absolute check: the
  cross-section-weighted QE deviation is within 0.51% on every probe and
  target. Single knots scatter by 1 to 4% (15% at the first knot above the
  muon-neutrino threshold), even above 10 GeV, because GENIE throws a nucleon
  momentum there too for this model.
- Sphere and correlated tail are integrated separately and mixed with their
  analytic share, so `SRC-Fraction` and `LFG-MomentumCutOff` have exact
  gradients. The removal-energy offset `RFG-NucRemovalE` has none here: the
  kernel's angular-integral derivative is wrong at isolated nucleon states
  (0.05 to 0.7% of the total). Without the tail (G18_10a, G21_11a) it passes.
- QEL-CC costs about 3 s per energy below 10 GeV and 0.05 s above.
- `DIS-XSecScale` is in this tune's tunable set but the pinned `QPMDISPXSec`
  does not read it.

## G21_11a_00_000

<!-- grid:g21_11a -->
State: **pass**

| Channel | 1 Moved parameters | 2 Quadrature | 3 Gradients | 4 Standard matrix |
| --- | --- | --- | --- | --- |
| MEC-CC | pass, 5e-05 on 4.8% | pass | pass, 8 ok | pass, 16 pairs, 0.47% |
| QEL-CC | pass, 3e-05 on 4.7% | pass | pass, 50 ok | pass, 20 pairs, 0.56% |
| COH-CC-PION | as G18_10a | as G18_10a | pass, 4 ok (as G18_10a) | pass, 16 pairs, 8e-04 |
| COH-NC-PION | as G18_10a | as G18_10a | pass, 3 ok (as G18_10a) | pass, 16 pairs, 3e-04 |
| DFR-CC | as G18_10a | as G18_10a | pass, 3 ok (as G18_10a) | pass, 4 pairs, 8e-04 |
| DFR-NC | as G18_10a | as G18_10a | pass, 3 ok (as G18_10a) | pass, 4 pairs, 8e-04 |
| DIS-CC | as G18_10a | as G18_10a | pass, 21 ok, 1 inactive (as G18_10a) | pass, 24 pairs, 6e-04 |
| DIS-CC-CHARM | as G18_10a | as G18_10a | none declared | pass, 24 pairs, 6e-04 |
| DIS-NC | as G18_10a | as G18_10a | pass, 18 ok, 4 inactive (as G18_10a) | pass, 24 pairs, 4e-04 after GENIE v3_04_00's NC scale 1.032 |
| IMD | no XML parameters | closed form | none declared | pass, 5 pairs, 3e-04 |
| IMD-ANH | no XML parameters | closed form | none declared | pass, 5 pairs, 2e-04 |
| MEC-NC | as G18_10a | as G18_10a | pass, 8 ok, 5 inactive (as G18_10a) | pass, 16 pairs, 9e-04 |
| NUE-EL | as G18_10a | closed form | pass, 1 ok (as G18_10a) | pass, 20 pairs, 3e-04 |
| QEL-CC-CHARM | as G18_10a | as G18_10a | pass, 6 ok (as G18_10a) | pass, 12 pairs, 0.2% |
| QEL-CC-LAMBDA | as G18_10a | as G18_10a | pass, 43 ok (as G18_10a) | pass, 12 pairs, 0.48% |
| QEL-NC | as G18_10a | as G18_10a | pass, 7 ok (as G18_10a) | pass, 24 pairs, 9e-04 |
| RES-CC | as G18_10a | as G18_10a | pass, 15 ok (as G18_10a) | pass, 24 pairs, 0.91% |
| RES-NC | as G18_10a | as G18_10a | pass, 15 ok (as G18_10a) | pass, 24 pairs, 0.85% |
| **Total** | | | | pass, 24 pairs, 3e-04 |
<!-- /grid:g21_11a -->

QEL-CC is `HybridXSecAlgorithm/SuSAv2-QEL` (nuclei to the SuSAv2 tensors, free
nucleons to Llewellyn-Smith), MEC-CC `SuSAv2MECPXSec`. The tunable set is
empty, so RES-Ma is 1.12, Wcut 1.7, the scales 1.0, and the resonance list
adds F17(1970).

- The official spline is v3_04_00. Its NC DIS is exactly 3.1% above the port at
  every energy: before GENIE commit 18473c80c ("adding DIS parameter for each
  mode") NC DIS was scaled by the single DIS scale 1.032, now by
  `DIS-NC-XSecScale` (1.0). The cell compares after that factor; against
  v3_06_00 (G18_10a, G18_02a, AR23) NC DIS passes as it is.
- Local GENIE returns zero for SuSAv2 MEC: its reader fails on one subnormal
  number in the carbon tensor file. Native runs use a copy with it set to zero;
  the library reads the original and takes that number as zero.
- Fixed earlier: SuSAv2 MEC returned NaN at energies that are multiples of
  5 MeV (an unclipped cosine in `models/mec_general.py`). `NSV-Q3Max` has no
  gradient: at 2.0 it sits on the edge of the tensor table.

## G18_02a_00_000

<!-- grid:g18_02a -->
State: **pass**

| Channel | 1 Moved parameters | 2 Quadrature | 3 Gradients | 4 Standard matrix |
| --- | --- | --- | --- | --- |
| MEC-CC | pass, 3e-04 on 11% | pass | pass, 45 ok, 5 inactive | pass, 16 pairs, weighted mean 0.34% |
| MEC-NC | pass, 1e-07 on 15% | pass | pass, 10 ok, 5 inactive | pass, 16 pairs, 9e-04 |
| QEL-CC | pass, 7e-04 on 7.4% | pass | pass, 44 ok | pass, 20 pairs, weighted mean 0.55% |
| QEL-NC | pass, 1e-07 on 14% | pass | pass, 9 ok | pass, 24 pairs, 9e-04 |
| COH-CC-PION | as G18_10a | as G18_10a | pass, 4 ok (as G18_10a) | pass, 16 pairs, 8e-04 |
| COH-NC-PION | as G18_10a | as G18_10a | pass, 3 ok (as G18_10a) | pass, 16 pairs, 3e-04 |
| DFR-CC | as G18_10a | as G18_10a | pass, 3 ok (as G18_10a) | pass, 4 pairs, 8e-04 |
| DFR-NC | as G18_10a | as G18_10a | pass, 3 ok (as G18_10a) | pass, 4 pairs, 8e-04 |
| DIS-CC | as G18_10a | as G18_10a | pass, 21 ok, 1 inactive (as G18_10a) | pass, 24 pairs, 6e-04 |
| DIS-CC-CHARM | as G18_10a | as G18_10a | none declared | pass, 24 pairs, 6e-04 |
| DIS-NC | as G18_10a | as G18_10a | pass, 18 ok, 4 inactive (as G18_10a) | pass, 24 pairs, 4e-04 |
| IMD | no XML parameters | closed form | none declared | pass, 5 pairs, 3e-04 |
| IMD-ANH | no XML parameters | closed form | none declared | pass, 5 pairs, 2e-04 |
| NUE-EL | as G18_10a | closed form | pass, 1 ok (as G18_10a) | pass, 20 pairs, 3e-04 |
| QEL-CC-CHARM | as G18_10a | as G18_10a | pass, 6 ok (as G18_10a) | pass, 12 pairs, 0.2% |
| QEL-CC-LAMBDA | as G18_10a | as G18_10a | pass, 43 ok (as G18_10a) | pass, 12 pairs, 0.48% |
| RES-CC | as G18_10a | as G18_10a | pass, 15 ok (as G18_10a) | pass, 24 pairs, 0.91% |
| RES-NC | as G18_10a | as G18_10a | pass, 15 ok (as G18_10a) | pass, 24 pairs, 0.85% |
| **Total** | | | | pass, 24 pairs, 0.31% |
<!-- /grid:g18_02a -->

Bodek-Ritchie Fermi gas: QEL-CC is Llewellyn-Smith through NewQELXSec
(`channels/qe_llewellyn_smith.py`), QEL-NC Ahrens with the tabulated
suppression (`channels/qe_ahrens_fermi_gas.py`), MEC the empirical model
(`channels/mec_empirical.py`).

- The Fermi momentum of the recoil species and the removal energy have
  gradients that pass the three-step test. The Fermi momentum of the struck
  species and `RFG-MomentumCutOff` have none: GENIE compares them with a fixed
  momentum grid, so its own total is a staircase in both. The Fermi-momentum
  tables are not XML keys and were not moved in check 1.
- Deuterium QEL-CC raises `Unsupported` (GENIE uses a tabulated momentum
  distribution there; the port was 0.7% low).

## G18_01a_00_000

<!-- grid:g18_01a -->
State: **pass**

| Channel | 1 Moved parameters | 2 Quadrature | 3 Gradients | 4 Standard matrix |
| --- | --- | --- | --- | --- |
| COH-CC-PION | pass, 9e-06 on 6.2% | pass | pass, 3 ok | pass, 16 pairs, 8e-04 |
| COH-NC-PION | pass, 8e-05 on 5.4% | pass | pass, 3 ok | pass, 16 pairs, 9e-04 |
| MEC-CC | pass (as G18_02a) | pass (as G18_02a) | pass, 45 ok, 5 inactive (as G18_02a) | pass, 16 pairs, weighted mean 0.34% |
| MEC-NC | pass (as G18_02a) | pass (as G18_02a) | pass, 10 ok, 5 inactive (as G18_02a) | pass, 16 pairs, 9e-04 |
| QEL-CC | pass (as G18_02a) | pass (as G18_02a) | pass, 44 ok (as G18_02a) | pass, 20 pairs, weighted mean 0.55% |
| QEL-NC | pass (as G18_02a) | pass (as G18_02a) | pass, 9 ok (as G18_02a) | pass, 24 pairs, 9e-04 |
| RES-CC | pass, 1e-05 on 6.9% | pass | pass, 10 ok | pass, 24 pairs, 0.89% |
| RES-NC | pass, 6e-04 on 6.4% | pass | pass, 10 ok | pass, 24 pairs, 0.84% |
| DFR-CC | as G18_10a | as G18_10a | pass, 3 ok (as G18_10a) | pass, 4 pairs, 8e-04 |
| DFR-NC | as G18_10a | as G18_10a | pass, 3 ok (as G18_10a) | pass, 4 pairs, 8e-04 |
| DIS-CC | as G18_10a | as G18_10a | pass, 21 ok, 1 inactive (as G18_10a) | pass, 24 pairs, 6e-04 |
| DIS-CC-CHARM | as G18_10a | as G18_10a | none declared | pass, 24 pairs, 6e-04 |
| DIS-NC | as G18_10a | as G18_10a | pass, 18 ok, 4 inactive (as G18_10a) | pass, 24 pairs, 4e-04 after GENIE v3_04_00's NC scale 1.032 |
| IMD | no XML parameters | closed form | none declared | pass, 5 pairs, 3e-04 |
| IMD-ANH | no XML parameters | closed form | none declared | pass, 5 pairs, 2e-04 |
| NUE-EL | as G18_10a | closed form | pass, 1 ok (as G18_10a) | pass, 20 pairs, 3e-04 |
| QEL-CC-CHARM | as G18_10a | as G18_10a | pass, 6 ok (as G18_10a) | pass, 12 pairs, 0.2% |
| QEL-CC-LAMBDA | as G18_10a | as G18_10a | pass, 43 ok (as G18_10a) | pass, 12 pairs, 0.48% |
| **Total** | | | | pass, 24 pairs, 0.3% |
<!-- /grid:g18_01a -->

Equals G18_02a except for Rein-Sehgal RES and coherent production; the tuned
variant G18_01a_02_11a moves `RES-Ma`, `Wcut` and `RES-CC-XSecScale` and builds
through the same code.

- `ReinSehgalRESPXSec` reads `MaxNWidthFor*Res` with `GetParamDef` (6, 4, 2);
  no XML file of this tune sets them (only MAID's does). Check 1 inserts them
  into `ReinSehgalRESPXSec.xml`; editing MAID's copy moved nothing in GENIE.
- The free-nucleon Rein-Sehgal kernel gives a Wcut gradient 6% low where Wcut
  equals a resonance mass (1.7 GeV); the builder uses the nuclear kernel at
  A = 1, which is right, for every target.
- The official spline is v3_04_00; NC DIS as for G21_11a.

## GEM21_11a_00_000 (electrons)

<!-- grid:gem21_11a -->
State: **pass**

| Channel | 1 Moved parameters | 2 Quadrature | 3 Gradients | 4 Standard matrix |
| --- | --- | --- | --- | --- |
| DIS-EM | pass, 2e-04 on 17% | pass | pass, 27 ok | pass, 2 pairs, 0.22% |
| MEC-EM | pass, 6e-05 on 4.8% | pass | pass, 9 ok | pass, 4 pairs, 3e-04 |
| QEL-EM | pass, 4e-05 on 1% | pass | pass, 72 ok, 1 inactive | pass, 6 pairs, 2e-04 |
| RES-EM | pass, 1e-04 on 0.8% | pass | pass, 8 ok | pass, 2 pairs, 3e-04 |
| **Total** | | | | not compared: the local reference covers only the channels above |
<!-- /grid:gem21_11a -->

All four generators build on nuclei; on a free nucleon QEL-EM (Rosenbluth),
RES-EM and DIS-EM (GENIE has no MEC-EM there). GEM21_11b/c/d differ only in
`HadronTransp-Model`. Other charged leptons raise `Unsupported`.

- RES-EM and DIS-EM on nuclei are Z sigma_p + N sigma_n, as in GENIE; the
  matrix checks them on free p and n, QE and MEC on every nucleus.
- DIS-EM integrates W on panels that end where the Bodek-Yang scaling variable
  crosses a PDF knot; fixed panels were 2% off at 0.3 GeV.
- GENIE's electron DIS coupling is alpha^2 pi^2 / (2 sin^4 theta_W Q^4), so
  DIS-EM scales as 1/sin^4 of `WeinbergAngle`. Reproduced as it is.
- RES-EM with Pauli blocking raises `Unsupported`.
- The carbon double-differential prototype (`examples/components/c12.py`) still runs.
  Lepton spectra of every row, on all standard nuclei, are in
  [SPECTRA.md](SPECTRA.md).

## Open defects

None blocks a total. A parameter without a gradient raises when its derivative
is asked for; it is never treated as zero.

| Where | What | State |
| --- | --- | --- |
| Nieves QEL-CC, correlated tail (G24, AR23) | removal-energy offset: the kernel's angular-integral derivative is wrong at isolated nucleon states | no gradient declared |
| Nieves QEL-CC | `NUCL-R0`, `IntegralNuclearInfluenceCutoffEnergy` | no gradient: clipped vertex law, and a step |
| Nieves QEL-CC below 0.5 GeV | the two GENIE references disagree: averaged over all probes and targets the official v3_06_00 splines lie 1.0% (plus or minus 0.2%) above the port at 0.4 GeV, local GENIE b230cbdd6 1.5 to 3% below it at 0.25 to 0.4 GeV; from 0.6 GeV all agree within 0.3% | port between them; not resolved (GENIE version or statistics) |
| Bodek-Ritchie QEL-CC and MEC-CC | struck-species Fermi momentum, `RFG-MomentumCutOff` | no gradient: GENIE's own total is a staircase |
| QEL-CC on deuterium (G18_02a, G18_01a) | port 0.7% low | `Unsupported` |
| SuSAv2 MEC, Nieves-Simo-Vacas MEC | `NSV-Q3Max` | no gradient at the table edge |
| DIS-CC, DIS-NC, DIS-EM | `PDF-Q2min`, `Charm-Mass`, KNO shape parameters | no gradient, except `PDF-Q2min` of DIS-EM: since 2026-12-02 a derivative on its branch above 0.8 GeV^2 (0.80001 gives the nominal prediction; at or below 0.8 the derivative is NaN, never the zero of the constant branch; [OBSERVABLES.md](OBSERVABLES.md) item 4). DIS-CC and DIS-NC: none yet |
| DIS-CC-CHARM | no gradients exposed | to do |
| RES-EM | Pauli-blocked configuration | `Unsupported` |
| Spectra | everything above is total cross sections | lepton spectra are tracked in [SPECTRA.md](SPECTRA.md) |
| Spectra, folded channels | nuclear-state inputs (`NUCL-R0`, `LFG-MomentumMax`, `SRC-Fraction`, `LFG-MomentumCutOff`, removal-energy offset, `RFG-MomentumCutOff`, Fermi-momentum table) are constants of the RES/DIS/charm/empirical-MEC spectra | possible upgrade, listed in [SPECTRA.md](SPECTRA.md#fixed-nuclear-state-inputs-possible-upgrade) |
| Local GENIE | SuSAv2 MEC reader fails on one subnormal tensor entry | native defect; native runs use a patched copy |
| Local GENIE | `GXMLPATH` from `setup_m5.sh` shadows tuned `CommonParam.xml` | unset it for every native run |
