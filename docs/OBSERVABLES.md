# Fit-ready observables

Stage three (2026-12-01): predictions that can be compared with a published
measurement and fitted, built on the tune interface (`diff_xsec.tunes`,
[SPECTRA.md](SPECTRA.md)). User decisions, 2026-12-01:

- The first target is the Sealock C12 electron data (250 points, the earlier
  G21 fits' benchmark), through GEM21_11a and the tune interface. A neutrino
  measurement follows; its data release and flux need the user's approval to
  download.
- Observables follow **GENIE's event convention** for every channel, so that a
  fitted tune reproduces GENIE's own simulation. The raw state average (the
  scanner's convention, what `Channel.spectrum` returns today for RES and DIS)
  stays available for validation.

## GENIE's event convention

GENIE chooses an interaction by its spline, then samples kinematics. What the
lepton spectrum of its events is depends on how the nuclear state enters the
second step (checked in genie-dev):

| How the kinematics are sampled | Channels | Event spectrum | In the library |
| --- | --- | --- | --- |
| lepton sampled from the nuclear tensor first | SuSAv2 QE and MEC, Nieves MEC | the point density itself | raw = event |
| vertex radius drawn first (VertexGenerator, by the density) and kept (`QELEventGenerator.cxx:103`); nucleon momentum and lepton angles thrown again on every accept-reject try (`:158`) | QEL-CC through NewQELXSec (Nieves on LocalFGM; Llewellyn-Smith on Bodek-Ritchie) | the spline times the vertex average of each radius's normalised spectrum, sigma sum_r w_r bin_r / sigma_r | Nieves (G18_10a, G18_10i): `spectrum_bins` (event), `spectrum_bins_raw` (the plain average sum_r w_r bin_r) since 2026-12-02; Llewellyn-Smith on Bodek-Ritchie: no radius dependence, raw = event; correlated Nieves (AR23, G24): **not built**, the bins are the plain average |
| free nucleon at rest | Rosenbluth QEL-EM of the GEM21 hybrid (`QELEventGeneratorSuSA.cxx:75` hands a target that is not a nucleus to `QELEventGenerator`; every nucleus goes to SuSAv2) | one state | raw = event |
| nucleon fixed while W, Q2 are sampled (`FermiMover`, then `RESKinematicsGenerator.cxx:109-228` / `DISKinematicsGenerator`) | RES-CC, RES-NC, RES-EM, DIS-CC, DIS-NC, DIS-EM, DIS-CC-CHARM on a nucleus | for each interaction i (a resonance on a struck nucleon; a struck quark of a struck nucleon): sigma_i,spline(E) times the state average of f_i,state / sigma_i,state | `spectrum` (event), `spectrum_raw` (state average) |
| cluster fixed | empirical MEC | the same | already so |
| nucleon fixed while Q2 is sampled (`FermiMover`, `QELKinematicsGenerator`, `PauliBlocker`) | QEL-NC, QEL-CC-LAMBDA, QEL-CC-CHARM on a nucleus (QEL-EM in a tune without SuSAv2) | the spline times a line smeared by the nucleon's motion, normalised state by state | **not built**: the bins are the line of a nucleon at rest |
| target at rest | COH, DFR (hydrogen only), NUE-EL, IMD | unchanged | raw = event |

sigma_i,state is the interaction's integral over the W, Q2 region GENIE
samples for that nuclear state: its kinematic limits with the moved, off-shell
nucleon, and the event cuts (Wcut, the charm threshold). It depends on the
state only through the beam energy in the nucleon's rest frame and the
off-shell mass. `models/event_fold.py` tabulates it on a 64 x 4 grid of the two
for each struck species, rebuilt from the parameters inside every call, and the
fold divides each interaction's density by the interpolated value.
sigma_i,spline is the library's own total: for a resonance, the struck species'
total shared among the resonances as for a nucleon at rest; for weak DIS, the
total of each struck quark; for charm and electron DIS, the nucleon's total
shared among the quarks as at rest.

A nuclear state in which an interaction has no phase space gives no event.
GENIE then starts the whole event again, interaction included, so the missing
rate goes to every channel of the generator list. The library sets such a state
to zero channel by channel: the plane integral of a channel is its total times
the share of states with phase space (0.943 for charm DIS on C12 at 5 GeV, 1 in
the other cases checked), so next to a threshold the sum over a tune is below
GENIE's by that common factor.

GENIE's sampler artefacts are not reproduced. Its rejection bound is a maximum
cached for another state within 5% (0.25 GeV) in rest-frame energy, times 1.25;
a try above it is only logged, so the densest part of such a state is
under-sampled. After 1000 tries a state is abandoned and the event started
again, which removes states with a small cross section, the ones the event
convention weights up.

`Channel.spectrum` and `Channel.spectrum_bins` return the event convention;
`Channel.spectrum_raw` keeps the state average where the two differ (None
elsewhere and on a free nucleon); `TuneModel.spectrum`, `spectrum_bins` and
`spectrum_jvp` take `convention="event"` (default) or `"raw"`.

Settled (2026-12-01):
- The kink of the event spectrum at Wcut = 1.7 GeV was numerical. The W
  integral of a nuclear state ran to the kinematic end of W, but the Q2 range
  closes on its floor a little before (8 MeV for an electron with
  Q2 > 0.02 GeV^2); an upper cut inside that zone got a slope it does not
  have, and the zone was bounded by the panel edge at the 1.7 GeV poles. The
  integral now ends where the range closes (`event_fold.Limits.w_end`). At
  1.7 GeV central differences converge to `jax.jvp` (3e-5 at a step of 1e-4,
  4e-9 at 1e-6). The kinks that remain are the model's and are in the total
  too: 1.713 GeV, the Delta's normalisation cap, and the largest W of a nucleon
  at rest at each beam energy (1.7203 GeV at 1.108 GeV).
- DIS and Wcut: autodiff is right in both conventions; central differences
  converge to it as the step shrinks (DIS-EM raw 2e-9 and event 7e-6 at 1e-5
  of Wcut; DIS-CC 5e-7 and 6e-5). GENIE's 300-knot spline of the low-W factor
  is rebuilt from Wcut and its knots move, so S(Wcut) has structure on that
  scale: a difference quotient over 0.3% to 1% of Wcut is 50% to more than
  100% off the local derivative. The local slope is not the mean slope; the
  structure is about 1e-3 of the DIS component for a 1% change of Wcut.
- The numu RES-CC GENIE sample: with `MaxXSec-SafetyFactor` of
  RESKinematicsGenerator raised from 1.4 to 4 the tries above the bound fall
  from 7472 to 260 and chi2 over the 32 bins from 75.9 to 26.3 (raw fold
  2716). The 5% residual was the sampler's bound.

## Observable layer (`diff_xsec.observables`, on `TuneModel`)

- **Target**: a composition {nucleus: count} with an explicit normalisation
  (per nucleus, per nucleon, per molecule, per neutron); no implicit
  conversions.
- **Points**: (E, E' or omega or p_l, theta or cos) to d2sigma/dE' dOmega, or
  d2sigma/dp dcos, with explicit unit factors (nb/(sr GeV) for electron data).
  A point is never a bin average.
- **Bins**: rectangles in (E' or T_l or p_l, cos), irregular per cosine slice,
  integrated exactly by `spectrum_bins` (the edge map E' <-> p_l is monotonic).
- **Flux**: a histogram or piecewise-linear flux, energy quadrature split at
  flux edges and channel thresholds, normalised or not, flux heights optional
  fit coordinates (as `observables/flux_mixture.py` does for the older
  interface).
- **Output**: the prediction vector, its channel breakdown, and jvp/vjp/
  Jacobian over a chosen parameter subset, one parameter or one channel at a
  time where memory needs it.
- **Fit**: chi2 with the measurement's covariance (diagonal random errors for
  Sealock), the existing optimisers in `diff_xsec.inference`, comparison plots
  with the chi2/dof box of AGENTS.md (effective dof labelled `nu_eff`).

Built (2026-12-01), `diff_xsec.observables.lepton`:
- `Target(nuclei, per, unit)`: the nuclei of one unit with their numbers, and
  what the sum is divided by (`Target.nucleus(pdg)`, `Target.per_nucleon(pdg)`).
- `Points.from_energy_transfer(E, theta, omega)`: beam energy, cos(theta),
  E' = E - omega.
- `PointSpectrum(tune, probe, target, points, convention="event", accuracy=...)`:
  d2sigma/dOmega dE' in nb/(sr GeV) per unit of the target,
  `models.tensor_em.GEV2_TO_NB / (2 pi)` times the tune's d2sigma/dE' dcos,
  every generator summed. `value()` returns the total and the channels;
  `jacobian(names, together=False)` the derivative with respect to the named
  parameters, total and channels, forward mode channel by channel, one pass
  per parameter or all the parameters of a channel in one pass; `jvp(tangent)`
  a direction. A parameter without a declared derivative raises. The points
  are evaluated one beam energy per call.

- `PointSpectrum.value_and_jacobian(names, together=True)`: the prediction and
  its Jacobian from the same passes. A parameter a channel declares as its
  overall scale (`Channel.scales`: the XSecScale of QEL-EM, MEC-EM, RES-EM and
  DIS-EM) costs no pass: its column is the channel's value over the scale.

Bins and a flux are in `observables.neutrino` (below). Reverse mode does not fit in memory (6.4 GB for one
folded point: the state table is inside the differentiated function). Points
are not batched: with the grouped fold a batch is 10% faster for 0.3 to 1 GB
more.

## Validation

1. Event convention (`validation/event_convention_summary.json`,
   `tests/test_spectra_event.py`): the plane integral against the total, within
   1e-3 in nine of ten cases (RES-EM C12 1.108 GeV 1.00013, raw 0.959; DIS-EM
   1.00012, raw 0.884; DIS-CC 1.5e-3 on a 512-point grid; charm DIS at 5 GeV
   0.9425, the share of states with phase space); the state table against a
   finer one (2e-4); GENIE event samples of one channel on C12 (2e5 events
   each) as the reference shape: e- RES-EM at 1.108 GeV 96.5 over 55 bins with
   the sample's interactions weighted to the library's shares (21.4 over 23
   above E' = 0.3 GeV), against 1379 for the raw fold; numu RES-CC at 1 GeV
   75.9 over 32 bins, against 3020 for the raw fold; autodiff against finite
   differences (RES 1e-8, Wcut 1e-6 to 3e-6, BY-A 7e-6); the raw convention
   unchanged (all spectra tests).
2. Observable layer (`tests/test_observables_sealock.py`): units and
   normalisation against `TuneModel.spectrum`; pinned predictions; the
   Jacobian one parameter at a time against all together, against `jvp` and
   against central differences; undeclared and unknown parameters raise.
   Flux and bins, when built: exact cases (polynomial fluxes), coarse/fine
   quadrature.
3. Sealock (`validation/sealock/observable_summary.json`), GEM21_11a on C12,
   250 points:
   - Raw convention against the older C12 path (`observables/c12.py`) at the
     same fold nodes: QEL-EM and MEC-EM 3e-15, DIS-EM 2e-11, RES-EM 1.1e-6 of
     the channel's peak; the total within 4e-5 of a random error.
   - Event against raw: the total differs by -0.11 to +2.57 random errors
     (ratio 0.998 to 1.070). chi2 per point at nominal: 10.91 raw (the older
     path's 10.91), 11.60 event.
   - Fold for the fit (`accuracy=1e-2`, `inelastic_fold.Grouped`): fixed
     momentum nodes, one per four native 1 MeV bins at their centroid with
     their weight; for each node only the W panels its nucleons reach (at most
     32 for RES-EM, 80 for DIS-EM; a node that reaches more gives NaN and
     `PointSpectrum` raises); for DIS-EM the W panels end on a 20 MeV grid
     along GENIE's 300-knot low-W spline and at the two knots to each side of
     every step of the function it interpolates, not at every knot. Against the
     fine rule (4, 10, 8) the total is within 0.06 of the budget (0.02 of each
     random error) at nominal and two displaced vectors (32 points); every
     Jacobian column times its fit scale within 0.14 of it (16 points, against
     (2, 6, 6)); against the rule it replaces, within 0.04 of the budget on all
     250 points. The window holds for Wcut from 1.3 to 2.4 GeV and the width
     limits halved or doubled.
   - Parameters: 36 with a declared gradient; 34 move a point by more than
     0.02 of its random error for one fit-coordinate scale (BY-X1 and BY-X2 do
     not). Of the 36 controls of `config/xml-fit-all-supported.json`, 34 can be
     fitted: PDF-Q2min has no declared derivative and NUCL-R0 is not a
     parameter (the nuclear state is built once from the XML). WeinbergAngle
     and EM-Q2-min are declared and are not in that file.
   - Cost: one value of the 250 points 4.9 s (raw 1.7 s), 1.9 GB; value and
     Jacobian over the 34 fittable parameters 48 s (raw 8.9 s), 2.9 GB; first
     calls 9 s and 58 s. One loss and gradient call for the eight controls of
     the early C12 fit, raw convention: 4.4 s, against 7.60 ms for that
     prepared fit (after 509 s of preparation, 11.7 GiB) and 11 s per step of
     the live 36-control path. Before the grouped fold: 89 s a value, 30 min a
     Jacobian.
   - Where the time went (one beam energy, full rule): 3.3e5 (RES-EM) and
     1.4e6 (DIS-EM) density evaluations per point and struck species, most of
     them on W panels outside the nucleon's reach and of no width; the event
     normalisation was half of each evaluation. Now 3.4e4 and 4.3e4. Work done
     per beam energy (the totals, the state tables) is 2.5 s of a value and
     19 s of a Jacobian: the next lever, with channels that take the four
     energies in one call.
4. Sealock fits (`validation/sealock/fit_comparison.json`; driver
   `scripts/sealock_tune_fit.py`, plots by `scripts/plot_sealock_tune_fit.py`
   in `output/sealock-fit/`), GEM21_11a on C12, 250 points, random errors, no
   priors. Only the 35-control event fit from the reference endpoint met its
   stopping rule (below); effective dof are the local-linear
   leverage allocation of `scripts/fit_quality.py` with active bounds held.
   - The early prepared fit (docs/FAST_C12_FIT.md), like for like (its eight
     controls, start, objective, coordinate scales, Wcut domain 1.6866 to
     2.9 GeV and backtracking descent; raw convention): the tune interface
     takes the same step length with the same number of trials at each of the
     50 steps and goes from chi2/N 10.912576 to 4.534925, against 10.912565 to
     4.534915 (largest difference on the way 2.3e-5, 2.2e-6 at the end); final
     parameters within 3.4e-4 of a coordinate scale (Wcut, 5.8e-5 GeV). One
     loss and gradient 4.6 s against 7.6 ms (10 ms when rerun on 2026-12-01);
     no preparation against 509 s; 0.9 GiB against 11.7 GiB; the 50 steps
     441 s against 1.4 s after the preparation. The early benchmark rerun on
     2026-12-01 reproduces its record to the last digit (killed by the 7 GB
     process watchdog after step 30, resumed from its saved points to step 50:
     chi2/N 4.534915245988643).
   - The older 36-control fit (LONG_GAUSS_NEWTON.md, chi2 528.8371): at its
     endpoint the tune interface, raw, gives 528.8441, the components within
     0.0019 of a random error. With PDF-Q2min back at nominal the same point
     gives 572.52: PDF-Q2min, which the tune interface cannot fit, is worth 44
     units there.
   - Full fit, raw, 34 controls from nominal (projected Gauss-Newton with the
     trust region, box bounds, Wcut cap 2.335267203 GeV and KNO domain of
     `diff_xsec.inference`): 2728.14 to 576.96 at the 40-step limit, still
     falling 0.14% a step (the older fit was at 558 after 40 of its 100
     steps); chi2/nu 576.96/217; per spectrum 112.30/51.06, 88.67/53.54,
     131.20/58.00, 244.80/54.39. 8.9 s a value and Jacobian, 11.0 s a step
     (older path 7.27 s with three workers), 1.1 GiB. From the older fit's
     endpoint with its PDF-Q2min held: 528.84 to 517.37 in 20 steps (limit),
     chi2/nu 517.37/223; per spectrum 103.88/53.01, 90.11/54.61,
     124.18/59.40, 199.20/55.99, against the older fit's 106.93/52.23,
     88.84/53.92, 125.30/58.61, 207.77/55.25.
   - Full fit, event convention, same controls and optimiser: 2899.09 to
     638.37 at the 40-step limit from nominal; chi2/nu 638.37/216; per
     spectrum 129.48/50.89, 93.57/52.89, 133.02/57.77, 282.31/54.46; 47 s a
     value and Jacobian, 53 s a step, 3.2 GiB. From the older fit's endpoint:
     2155.85 to 521.29 in 13 steps, chi2/nu 521.29/220; per spectrum
     102.17/52.16, 88.22/53.35, 125.92/58.71, 204.99/55.77; Wcut returns from
     the cap to 1.6945 GeV. The two conventions fit equally well with
     different parameters: each endpoint evaluated in the other convention
     gives chi2 1069 to 2303, the event prediction up to 12 to 15% above the
     raw one at the raw-fitted parameters.
   - The prediction steps in Wcut: GENIE's low-W DIS spline has 300 knots
     that move with Wcut, and its values jump when a knot crosses a multi-pion
     threshold (at Wcut 1.69449 GeV DIS-EM moves by up to 0.07 of a random
     error, chi2 by 0.7, in both conventions and with the full fold rule).
     Settled 2026-12-02: `inference/wcut_intervals.py` takes the Wcut values
     of `inference/join_branches.py` (checked against the steps the tune
     interface has, `out/sealock/fit/wcut-events-check.json`); the driver keeps
     each Gauss-Newton step inside one smooth interval, and at an interval's
     end evaluates the neighbouring interval directly and enters it only if
     chi2 is lower there. An interval is 0.1 to 1 MeV of Wcut, so with
     `--recross` a step stopped at an end that still lowered chi2 by 2 or more
     sends the next step across the intervals again.
   - PDF-Q2min (settled 2026-12-02): DIS-EM declares its derivative on the
     branch above 0.8 GeV^2 (`assets/grv98.floor_on_smooth_branch`; 0.80001
     gives the nominal prediction; at or below 0.8 the derivative is NaN and
     `PointSpectrum` raises, never the zero of the constant branch). Weak DIS
     has none yet.
   - The 35-control fits (the 34 and PDF-Q2min), each continuing the
     34-control fit of its convention and start; projected Gauss-Newton as
     above (`validation/sealock/fit_comparison.json`, section
     `converged_35_controls`; plots `output/sealock-fit/finish-*`):

     | Fit | chi2 | joint chi2/nu | chi2/nu_eff at 0.961, 1.108, 1.299, 1.501 GeV | Steps | Stop | s a step |
     | --- | --- | --- | --- | --- | --- | --- |
     | older 36-control reference | 528.84 | 528.8/220 | 106.93/52.23, 88.84/53.92, 125.30/58.61, 207.77/55.25 | 100 | step budget | 7.3 (three workers) |
     | raw, from nominal | 356.68 | 356.7/220 | 67.71/52.12, 76.26/54.35, 120.19/59.30, 92.52/54.22 | 40 + 277 | prediction below precision | 15.9 |
     | raw, from the reference endpoint | 341.09 | 341.1/219 | 65.62/51.02, 74.95/53.91, 107.61/58.80, 92.92/55.27 | 20 + 299 | prediction below precision | 12.8 |
     | event, from nominal | 464.94 | 464.9/222 | 91.39/52.82, 89.02/53.80, 116.94/58.89, 167.60/56.49 | 40 + 60 | step budget (not extended) | 53.8 |
     | event, from the reference endpoint | 353.48 | 353.5/218 | 70.0/51.5, 74.1/53.5, 117.4/58.6, 92.0/54.4 | 13 + 149 | stopping rule met | 63.4 |

     The stopping rule: chi2 falls by less than 1e-6 of itself over three
     accepted steps inside one Wcut interval with the projected gradient of
     chi2/N below 1e-3. The event fit from the reference endpoint met it
     (projected gradient 7.4e-4). The two raw fits stopped where a step's
     predicted fall of chi2 is below the precision of a value (chi2 flat to
     1e-5 over their last steps, projected gradient 2.5e-3 and 2.6e-3): not a
     convergence claim. The step times include the other jobs that shared
     the machine (8.9 s a value and Jacobian alone). Memory 1.1 GiB (raw),
     3.3 GiB (event).
   - The reference endpoint is the better start in both conventions. Raw:
     Wcut at its cap (2.335 GeV), two KNO multiplicity weights at their lower
     bound. Event: Wcut held at the lower end of its smooth interval
     (1.7096 GeV), BY-Cv2U and one KNO weight at their lower bound. The two
     minima differ: Wcut, the DIS-EM and NRB-EM scales (1.17 and 1.24 raw,
     3.93 and 0.23 event), the Bodek-Yang valence and sea coefficients, the
     KNO shape and the removal energy (0.041 against 0.018 GeV) move by 3 to
     28 coordinate scales; each endpoint evaluated in the other convention
     gives chi2 2366 and 2595 (raw fits) and 1001 (event fit). Both fit the
     data equally well, with RES-EM-XSecScale at 0.24 to 0.44 and DIS
     doing the work of the resonances: machinery fits of every supported
     control without priors, not a physics tune.
   - Against the older 36-control fit (chi2 528.84): 341.09 raw and 353.48
     event, every spectrum lower (most at 1.501 GeV, 207.8 to 92.9). PDF-Q2min
     moves to 0.849 (raw) and 0.893 (event).

## Neutrino observables (2026-12-02)

Chosen as the next stage after the Sealock fit (the user asked for the following
stage to be picked and worked on overnight; a neutrino dataset was the stated
next target). Nothing was downloaded: the flux here is analytic and the
reference is a GENIE sample made locally.

`diff_xsec.observables.neutrino`, beside the electron points:
- `composite(name or ((ion, count), ...), per)`: CH, CH2, H2O, C, O, Ar, Fe or
  any composition; `per` = "nucleon" (sum of n A), "molecule", "nucleus" (one
  nucleus only), "neutron", "proton" or a number. Hydrogen is a free proton
  (GENIE's free-nucleon channels). `genie_weights(target)` gives gevgen's `-t`
  weights for the same composition, n A / sum(n A) with A the mass number:
  GENIE's point geometry counts nuclei as weight / A
  (`GMCJDriver::InteractionProbability`), so for CH `1000060120[12/13],
  1000010010[1/13]` is one nucleus of each per molecule.
- `Bins(slices, variable, lepton_mass)`: irregular bins of the charged lepton,
  a list of (cos_lo, cos_hi, edges) with edges in p, T or E'; each edge maps
  monotonically to E'.
- `Flux.histogram(edges, contents)`, `Flux.linear(knots, heights)`,
  `Flux.from_function(f, low, high, breaks=...)`; normalised (a flux-averaged
  cross section) or not (then `units` is required and the result is a rate per
  target unit, 1e-38 cm^2 x flux units x GeV).
- `FluxAveragedBins(tune, probe, target, bins, flux, generators="charged",
  convention="event", accuracy=1e-2, energy_order, bin_order, breaks, per_width)`:
  for each bin the sum over nuclei and channels of int dE phi int_bin
  d2sigma/dE' dcos, over int phi when normalised; 1e-38 cm^2 per target unit
  per bin, or per unit of the bin variable and of cos with `per_width`.
  `generators="charged"` takes every generator whose primary lepton is the
  charged lepton (the -CC generators and IMD), the set of GENIE's "CC" list
  below the IMD threshold. `value()`, `value_and_jacobian(names)` (forward
  mode, channel by channel and energy node by energy node; `Channel.scales`
  columns free; the flux heights ("flux", i) of a histogram or linear flux
  exact and free, the observable being h.A / h.b), `quadrature_check()`.
- Panels: `panels=[...]` ends the beam-energy panels at the given energies
  (with `breaks` and the flux's range) in place of a histogram's or
  piecewise-linear flux's own edges. The cross section is the Lagrange
  interpolant through each panel's Gauss-Legendre nodes, integrated exactly
  against every flux basis function (`panel_weights`), so a published flux in
  0.05 GeV bins costs the nodes its smooth envelope needs, not three a bin; the
  flux heights stay exact linear coordinates and int phi is exact. A channel's
  threshold and the lowest E' of the bins belong among the panels. Test: two
  panels across 20 flux bins (or 21 knots) give the 20-panel value and
  Jacobian to 1e-12 for a cross section of degree below the order.
- Threads: `threads` beam energies at once for a channel with a point density
  (default 4; a RES or DIS fold already spreads over several cores),
  `bin_threads` for a bin channel (default 8; a QE bin integral uses one
  core). Energies start longest first and are summed in energy order, so the
  numbers are those of one energy after another. The first call of each
  program shape compiles alone: different forward-mode programs compiling at
  once took over 10 GB. A channel with `spectrum_regions` (QE) gets the
  reachable bins of an energy in one call, its per-radius totals once.
- Energy: Gauss-Legendre of `energy_order` per panel, panels ending at the
  flux's edges or knots and at `breaks`. Bins: a channel's point density by
  `bin_order` x `bin_order` Gauss-Legendre in (E', cos); a channel without one
  by its own `spectrum_bins` (nucleon-averaged QE, lines).
- Pruning (kinematic zeros, each checked against the unpruned evaluation in
  the tests): at each energy only bins with E'_lo < E reach a density channel
  (points padded to a multiple of 8 bins: a few compiled shapes); a channel
  whose spline is zero there is skipped in the event convention (GENIE gives
  no event; the threshold is one of fixed masses, so the derivative is zero
  too); Nieves QE on a nucleus is integrated only in bins its kinematic window
  reaches (`qe_reachable`: nucleon momenta below 0.4 GeV, above the largest
  local Fermi momentum, binding between 0 and 0.1 GeV, 50 MeV margin in energy
  transfer), 43% fewer bin-energy pairs in the case below.

Weak RES and DIS folds at accuracy 1e-2 now use the grouped fold of the
electron channels (`inelastic_fold.weak_rule`: 16 native bins per momentum
node, 4 W nodes per panel, 4 azimuths; a window of 32 W panels for DIS, and for
RES 64 up to 3 GeV, 128 to 6 GeV, 256 above, where a nucleon reaches more poles
and caps), and the event convention's state table 32 W nodes instead of 64
(`event_fold.X_NODES_GROUPED`). Against the full rule (1e-3) on numu C12, 30
points at each of 0.8, 1.5, 3 and 5 GeV, both conventions
(`out/neutrino-observables/grouped_check.py`): RES-CC within 2.5e-4 of the
peak, DIS-CC within 6.2e-4; 16 to 100 times faster (event convention 0.023 to
0.041 s a point in batches of 30, raw 0.005 to 0.008; full rule 0.47 to
0.87 s). No NaN. The first grouped rule (4 native bins, the 64-node table) was
within 3.1e-5 and 3.9e-4 at about twice the cost of a point; 32 table nodes
alone move the event-convention points of the case below by 6.2e-5 (RES) and
6.7e-6 (DIS) of the peak and save 0.5 s of the 2 s a call, while lower W and
Q2 orders in the table moved RES by 1% and lower DIS totals orders moved the
DIS spline by 5.5% without saving time (`fixed_part_check.py`). Accuracy 1e-3
and finer, and states summed over vertex radii (the correlated gas), keep the
full rule; the spectra tests use 1e-3, the observable tests 1e-2.

Checks (`tests/test_observables_neutrino.py`, 29 tests): exact flux averages
of toy channels polynomial in E, E' and cos for every flux kind, normalised or
not, per bin or per width; composite targets as the sum of their nuclei; the
Jacobian over tune parameters, declared scales and flux heights against the
closed forms and central differences; on G18_10a, the skipped bins and
energies are zeros of the full evaluation, every density vanishes from
E' = E on, QE's regions give its grid bins exactly, several threads give the
numbers of one (value and Jacobian), and autodiff matches central differences
(RES-CC on H and C12, MEC-CC).

The realistic case (`validation/neutrino_observables/summary.json`, scripts in
`out/neutrino-observables/`): G18_10a_02_11a, numu, every CC generator, CH per
nucleon, the flux E^2 exp(-E/0.4) + 0.05 exp(-E/1.2) on 0.1 to 5 GeV
(normalised, panels every 0.25 GeV to 2 GeV, then 2.5, 3, 4, 5), 6 cosine
slices x 8 momentum bins, event convention.
- Quadrature, each order doubled alone against the working rule (3 nodes a
  panel, 36 in all; 2 x 2 points a bin): energy, the bins change by up to 4.1%
  of the largest bin (RES 3.6%, QE 0.5%, the rest below 0.5%); bin points
  3 x 3, RES 4.6%, DIS 0.5%, MEC 0.6%. Channel sums move by less than 1%. The
  worst bin is the most forward and most energetic (cos > 0.94, 2 to 3 GeV),
  where a 1 GeV-wide bin and the Delta peak sweeping through it need more
  points (RES -9 to -12% there). Coherent and diffractive pions take 16 x 16
  points (8 x 8 is within 0.8% of the largest bin, 2 x 2 was 11% low in sum).
- Against 1e6 GENIE events (local GENIE b230cbdd6, splines for C12 and H by
  generator list with 30 knots to 5.5 GeV, gevgen on the CH mixture with the
  same flux and the CC list, RES and DIS sampler bounds raised to 4: 91 tries
  above the bound, 73 RES states abandoned), per nucleon, the sample's
  statistical errors only, nothing fitted. With the finest library value
  (density channels 6 nodes a panel and 3 x 3 points; QE 6 nodes, unchanged
  with 12), library over GENIE summed over the bins: QE 1.0006, MEC 1.0011,
  RES 1.0018, DIS 0.9991, total 1.0009; COH 0.994 (5585 events), DFR 1.017
  (1985); chi2 over the bins RES 45.2/48, DIS 50.6/48,
  MEC 66.9/48, COH 21.5/25, DFR 22.0/28; QE 99.7/48 in GENIE's event
  convention by vertex radius (143.5/48 as the plain average); total
  58.3/48 (77.4/48 with the plain QE)
  (`output/neutrino-observables/ch-genie-finest.png`). At the working rule
  the total was 242.6/48, RES 334/48: the residual was the library's
  quadrature.
- QE. The plain average (the NewQELXSec integral with the bin as limits) gave
  143.5/48 at an unchanged sum: not the library's quadrature (230/48 with 3
  energy nodes a panel, 143.5 with 6, 143.8 with 12; the Nieves bin rule over
  the flux within 0.45% of the largest QE bin of the fine rule, accuracy
  1e-4) and not GENIE's 30-knot QE spline (reweighting GENIE's QE events to
  the library's QE total, 136.2/48). The cause was the event convention:
  QELEventGenerator keeps the vertex radius drawn by the density and rethrows
  only the nucleon momentum and the lepton angles, so each radius's spectrum
  enters normalised, sigma sum_r w_r bin_r / sigma_r. The cross section varies
  from 0.67 to 1.18 of its mean across the radii of C12; the two conventions
  differ by -5% to +5% bin by bin over the flux (single energies -4% to +6%),
  with the same plane integral. Built in `tunes/channels/qe.py`
  (`spectrum_bins`, with `spectrum_bins_raw` the plain average): QE 99.7/48,
  92.9/48 with GENIE's spline reweighted to the library's total.
- GENIE's QE sampler bound is not a cause: a QE-only sample with
  QELEventGenerator's MaxXSec-SafetyFactor raised from 1.6 to 4 (5e5 events,
  no try above the bound) agrees with the QE events of the 1e6-event sample,
  chi2 45.8/48.
- The energy rule is settled: QE with 12 nodes a panel against 6 moves the
  most forward low-momentum bins by -3 to +3% and chi2 by about 1. QEL-CC
  against the QE-only sample (471k events in the bins; it has no charm QE,
  so QEL-CC alone): 71.0/48 with 6 nodes, 69.7/48 with 12, 64.9 and 64.5/48
  with GENIE's spline reweighted to the library's QE total; against the QE
  events of the 1e6 CC sample (323k): 99.9, 101.2, 92.9, 94.8/48. The two
  GENIE samples agree with each other better than either with the library,
  so a residual of 1 to 3% in single bins remains, marginal against the
  larger sample. The four most forward low-momentum bins (cos > 0.86,
  p < 0.4 GeV) are 5 to 20% high in both samples but contribute 7 to 12 of
  chi2 (`out/neutrino-observables/qe_final.py`). Not chased further.
- Cost (2026-12-02, Apple M5 Pro with 15 cores, `threads` 6 and
  `bin_threads` 12; `library_run.py`, `validation/neutrino_observables/
  summary.json` "cost"). One value at the working rule: 121 s after
  compilation (C12 QE 49 s, RES 40 s, DIS 27 s, everything else 5 s), 238 s
  with it. The Jacobian over the seven main parameters (QEL-Ma, RES-Ma,
  RES-Mv, BY-A, BY-B, MEC-CC-XSecScale, Wcut; forward mode, a pass per
  parameter and channel): 620 s after compilation (RES 373 s, DIS 188 s, QE
  54 s), 786 s with it; peak memory 10.2 GB. The fine rule (6 nodes a panel,
  3 x 3 points a bin; the one GENIE's sample needs, see the quadrature item):
  320 s a value after compilation, 438 s with it, 7.5 GB, and it reproduces
  the finest value of the GENIE comparison to 1e-5 of the largest bin.
  Before: 977 s for one value with compilation (about 750 s for a second),
  the finest value about 45 min, one energy after another.
- What changed: beam energies from threads, longest first and summed in
  energy order (the numbers are those of one after another; QE bin integrals
  use one core each and scale from 9.8 s on one thread to 1.6 s on 12); a
  lock that compiles each program shape alone (several forward-mode
  programs compiling at once took over 10 GB); QE's reachable bins of an
  energy in one call (`spectrum_regions`, per-radius totals once an energy,
  identical numbers, 1.3 to 1.5 times faster); the grouped fold with 16
  native bins a node and a 32-node state table (above). The values move by
  at most 2.3e-5 of the largest bin (RES; DIS 3.7e-6, every other channel
  unchanged), the Jacobian columns by 2e-5 of their largest entry (Wcut
  9e-4).
- The Jacobian against central differences of the whole observable
  (`fd_check.py`, step 1e-4 of the value): QEL-Ma within 5.0e-9 and RES-Ma
  within 4.6e-9 of the largest entry. G18_10a's Wcut (1.93 GeV) has
  non-smooth points within about 2e-4 GeV of it, which a central step of
  1e-4 Wcut crosses (17% off); one-sided differences converge to the
  autodiff slope as the step falls (`wcut_sides.py`: at 1.2e-5 GeV, RES
  1.8e-4 and 4.7e-4, DIS 3.2e-3 of the largest entry).
- The brief's targets (a value well under a minute, a Jacobian over the main
  parameters in a few minutes) are not met: 2 and 10 minutes at the working
  rule, 5 minutes a value at the fine rule. What sets the cost: the C12 RES
  and DIS folds in the event convention (a nuclear fold per lepton point and
  energy, 192 points and under 1 s of state table a call; a forward pass
  costs 2.3 (DIS) to 3.1 (RES) values per parameter) and the C12 QE bins (a
  nuclear integral per bin and energy, about 1000 of them). `together=True`
  (all tangents of a channel in one pass) took RES from 70 to 51 s on four
  energies with the same Jacobian (1e-16), at 11.7 GB on four threads; it
  stays an option.
  The working rule's RES error, up to 4.6% of the largest bin in the most
  forward energetic bins, is what a fit to a sample of GENIE's size would
  see; there the fine rule is the one to use.

Not built: the per-radius QE event convention for the correlated Nieves
QEL-CC of AR23 and G24 (`qe_nieves_correlated`; its bins stay the plain
average, though GENIE's events are generated the same way). GENIE's event convention for QEL-NC, QEL-CC-LAMBDA and
QEL-CC-CHARM on a nucleus (their bins are the line of a nucleon at rest, as
before); none of them is in a muon-neutrino CC observable except charm QE,
which is below 1e-3 of the bins here. Bins in (p_T, p_||) are not rectangles
in (p, cos) and are not built.

### Public datasets the layer can take (for the user's choice)

From memory of the publications; each must be checked against its data
release before use.
- MicroBooNE, numu CC inclusive on argon, d2sigma/dp_mu dcos_mu per nucleon
  in the BNB flux (PRL 123, 131801 (2019); later releases in more variables).
  Used: see the next section. (The 2024 inclusive release, arXiv:2402.19216,
  37 MB with Wiener-SVD A_c matrices, has no (p_mu, cos) double-differential.)
- T2K ND280, numu CC inclusive on hydrocarbon, d2sigma/dp dcos per nucleon
  (PRD 98, 012004 (2018)). The layer takes the bins and the ND280 flux
  histogram; the target is the FGD scintillator, mostly CH with small
  amounts of O, N, Si, Ti: either CH per nucleon (an approximation to state)
  or the full composition, whose minor nuclei the tune interface has not been
  validated on. Needs the flux file and covariance.
- MINERvA, numu CC inclusive on CH in (p_T, p_||) of the muon (PRD 101,
  112007 (2020), medium-energy flux). Needs a bin type for (p_T, p_||)
  rectangles (a point density integrates there directly with the Jacobian
  p_T / p^2; the nucleon-averaged QE bins need (E', cos) regions, so their
  regions would have to be cut), the flux file and covariance.

## MicroBooNE inclusive numu CC on argon (2026-12-02)

The user chose this dataset and approved the download. The arXiv:1905.09694v3
ancillary files (cross section, covariance, migration matrix, BNB numu flux, and
a supplement; about 300 KB) are in `data/local/microboone-2019`, ignored by git.
Their SHA-256 hashes are in the summary.
`scripts/microboone_cc_inclusive.py` (value, check, jacobian modes) and
`scripts/plot_microboone_cc_inclusive.py`; summary in
`validation/microboone_cc_inclusive/summary.json`, plots in
`output/microboone-cc-inclusive/`.

- **Data:** 42 bins in measured (p_mu, cos theta_mu), 9 cosine slices,
  per argon nucleon, 1e-38 cm^2/GeV, with the total covariance (statistical
  plus systematic). The data are not unfolded. A true-space prediction is
  forward-folded with the published migration matrix S, where
  S_ij = P(measured in i | generated in j). S has 42 bins plus a
  true-momentum overflow (p > 2.5 GeV). Measured bin i is
  sum_j S_ij sigma_j / (dp dcos)_i, where sigma_j is the flux-averaged bin
  integral, as in the paper's eq. 1.
- **Prediction:** `FluxAveragedBins(tune, 14, composite("Ar", "nucleon"),
  ...)` with the event convention.
  - The bins are the 42 measured shapes as true bins, plus the overflow as
    9 slices x 4 momentum bins from 2.5 GeV to the flux's end (6.8 GeV).
    The overflow is 1.4% of the CC rate, and 59% of it is measured in
    bin 42.
  - The flux is the published histogram (136 bins of 0.05 GeV), normalised.
  - Energy panels (`panels`) end at each channel's threshold on Ar40 (MEC
    0.115, QE 0.14, COH 0.245, RES 0.27, DIS 0.2775 GeV: the last zero of
    each spline on a 2.5 MeV grid), at the lowest E' of each momentum edge,
    and on an envelope 0.1 to 0.25 GeV wide below 2 GeV and 0.5 to 1.8 GeV
    wide above. That makes 23 panels, or 69 nodes.
- **Quadrature (G18_10a):**
  - Doubling the energy order moves no bin by more than 0.6% of its data
    error. The panels are therefore enough: one panel per flux bin would
    take 408 nodes.
  - Doubling the bin order (2 x 2 to 4 x 4 points) moves bins by up to 8%
    of an error and the chi2 from 145.4 to 142.6.
- **G18_10a_02_11a against the data (full covariance):**
  - With the overflow folded, chi2 is 142.6/42 at 4 x 4 points
    (145.4 at the working rule).
  - Without the overflow, chi2 is 104.6/42 (107.0 at the working rule).
    The paper quotes 103.9/42 for GENIE v3.0.6 with the same tune, and does
    not say whether its prediction folded the overflow. This library
    reproduces that number when the overflow is left out.
  - The paper's procedure (S including the overflow, the efficiency folded
    with it) implies the overflow belongs in the prediction. So the folded
    number is the one to quote, and `--overflow exclude` is there for the
    paper's comparison.
  - The flux-averaged CC cross section is 0.680 x 1e-38 cm^2 per nucleon;
    the paper measures 0.693 +- 0.010 (stat) +- 0.165 (syst).
  - The largest pulls are bins 37 and 42 (forward, 1.28 to 2.5 GeV) at +3.0
    and +2.8 sigma. With diagonal errors only, the chi2 is 33/42: the excess
    comes from the correlations.
- **Why there is no fit** (the user's decision, after this diagnosis):
  - The covariance's leading mode is a normalisation: 64% of its trace, and
    the integral's uncertainty is 26%. The full-covariance chi2 of G18_10a is
    lowest at 0.31 times its prediction (chi2 54.9), although the
    prediction's integral is within 2% of the data's. That is Peelle's
    puzzle.
  - Linearised fits from nominal, with relative shifts and their errors:
    - over QEL-Ma, MEC scale and RES-Ma: chi2 54, MEC -200%, RES-Ma -131%;
    - over all seven parameters: chi2 29/35, BY-A -7300%, Wcut -650%.
  - A shape-only chi2 (data and prediction normalised to unit integral,
    the covariance propagated, 41 dof) is 149 (112 without the overflow).
    Its linearised fit over QEL-Ma, MEC scale and RES-Ma wants QEL-Ma +195%
    and MEC x21.
  - Every knob raises nearly all bins by similar fractions (folded
    d ln sigma / d ln theta between 0.2 and 1.2, page 2 of the plot). In
    this binning they act as normalisations, so the forward high-momentum
    excess is not a direction any of them takes.
- **Cost (M5 Pro, threads 6/12):**
  - A value takes 409 s on the first call (compilation included): QE 136 s,
    RES 139 s, DIS 104 s.
  - The Jacobian over seven parameters takes 1322 s (RES 742, DIS 382,
    QE 168).
  - Peak memory is 12 GB.
- **AR23_20i is not compared.** Its run stopped after 1341 s with only QE
  done (550 s). Its nuclear model, LocalFGM with the correlated tail, sums
  states over vertex radii, so `inelastic_fold.weak_rule` gives its RES
  and DIS folds the full rule, not the grouped one. That is more than an
  hour a value here. A grouped rule for those states is the way to make it
  affordable.

