# C12 nuclear RES/DIS

This implementation extends the [elementary kernels](RES_DIS.md) to the
provisional `G21_11a_00_000 / EM / C12` runtime. It predicts point densities in
`Eprime,costheta_l`, per nucleus in **nb/(GeV unit cosine)**. Divide by `2*pi`
for nb/(sr GeV), and additionally by 1000 for microbarn/(sr GeV).
These are not finite experimental energy/angle averages.

## Nuclear contract

The active configuration is `LocalFGM/Default`, no SRC tail,
`KeepHitNuclOnMassShell=false`, and momentum-dependent removal disabled.
The scanner's `auto` fold samples the initial state for RES and DIS. Its
`fold-normalization=event` does **not** add an accepted-state normalization
for these two components. Rejected states contribute zero.

The radial law is proportional to `r² rho(r)` up to
`3*NUCL-R0*12^(1/3)`. C12 uses the native modified harmonic oscillator with
`a=1.69 fm`, `alpha=1.08`, including the rounded normalization constants 5.568
and 8.353. Proton and neutron local Fermi momenta each use six nucleons and
`hbarc=.1973269804 GeV fm`.

The native momentum law is a histogram, not a continuous `p²` approximation.
At `LFG-MomentumMax=1`, there are 1000 bins, fill momenta `i/999`, bin edges
`i/1000`, and an overflow final fill. The implementation integrates the moving
radial shells at which a fill momentum enters the distribution, including both
roots around the shallow nonzero-radius density maximum. Each shell's histogram
is normalized before radial averaging. Implicit root derivatives and the radial
normalization remain in AD. The empty-histogram radial tail follows the
scanner's zero-momentum fallback and is retained explicitly.

The bound struck energy is
`E_N = M_C12 - sqrt(p² + M_remnant²)`, with separate B11 and C11 remnants.
The runtime masses are 11.1748631, 10.2525479 and 10.2540193 GeV respectively.
The RFG removal-energy parameter is inactive in this RES/DIS binding branch;
its nonzero MEC dependence must still be retained in a combined prediction.

Phase space and the boost use the off-shell mass `M=sqrt(E_N²-p²)`.
The exact lab Jacobian is `2*M*p_initial_rest*p_final_lab/W`.
The RES amplitudes and several DIS factors instead use the PDG nucleon mass,
as native GENIE does. DIS structure functions use physical Q² and selected
off-shell x; its photon propagator reconstructs Q² with the PDG mass, and the
xy-to-WQ² Jacobian uses M. The native nuclear DIS factor and its coefficients
are explicit. The physical DIS pion-W floor is enforced separately from the
outer join's reconstructed-W floor.

## Two DIS joining contracts

`join_mode='scanner_cached'` is the nuclear prediction default. It reproduces
the scanner's standard 300-knot DIS suppression spline. Knot positions, AGKY
values and all cubic coefficients are recomputed inside AD. This is a
parameterized reproduction of an existing numerical approximation, not a
parameter-frozen cache. ROOT's default cubic uses not-a-knot endpoints; see
the [ROOT 6.40 TSpline3 documentation](https://root.cern.ch/doc/v640/classTSpline3.html).
GENIE's nonnegative output and linear fallback next to zero knots are retained.
The zero-first-multiplicity-weight branch changes the native grid search and
is rejected explicitly by the checked API.

`join_mode='direct'` evaluates AGKY directly. The outer DIS join uses Wo
reconstructed from x,y and the PDG mass; the direct hadronizer uses physical W.
The cached path samples suppression as a function of W and subsequently
evaluates that spline at Wo. Consequently the two paths can differ substantially
for bound nucleons, beyond ordinary interpolation error: at E=2.222 GeV,
Eprime=1.2 GeV and cosine=.9, the difference is about 8% in DIS.
They are separate, explicitly validated model contracts. Neither is silently
substituted for the other.

## Moving boundaries and numerical controls

The momentum polar axis is aligned with q, and physical W replaces the polar
angle. W partitions include resonance caps, the physical and reconstructed
joins, multiplicity thresholds, PDF knots/triangle diagonals, nuclear-x cap and
physical support. The azimuth's allowed interval is determined by the native
phase-space energy threshold. Momentum integration also splits where each W
partition enters/leaves the polar domain. Root searches bracket the polar
stationary point before solving on each monotone branch; root derivatives are
implicit, not derivatives of bisection decisions.

`Rules` contains momentum, W, azimuth and BW-normalization quadratures. The
unchecked `integral` is useful inside a differentiated calculation;
`checked_density` requires value refinement, and `checked_value_and_jacobian`
requires both value and gradient refinement. Invalid input, physical zero,
nonsmooth derivative and failed refinement remain distinct. The two-level
quadrature difference is an estimate, not a rigorous error bound.

## Parameter scope

The nuclear inelastic parameter tree has **97 scalar inputs**: the existing 76
elementary inputs, seven nuclear mass/density/radius/unit inputs, and fourteen
DIS nuclear-factor coefficients. `models.nuclear_parameters.items` lists every
leaf; `get`/`replace` accept those field names and supported native aliases.
The fit subset does not change the underlying parameter interface. The
[capability export](../../audit/nuclear-c12-2026-10-29/parameter-capabilities.json)
lists every current input and the remaining unsupported dependencies.

The nominal PDF floor `.8` remains a real nonsmooth parameter point. Full-tree
derivative checks use `.9`; selected-fit derivatives may keep the floor fixed.
Point derivatives at the Q² cut are not substitutes for moving-cut bin
derivatives. Cached-grid topology collisions likewise need nonsmooth handling.

Still outside this implemented branch: correlated LocalFGM/SRC physics, variable
integer histogram topology, alternate binding modes, other targets, optional
nuclear models, underlying PDF-fit parameters, and microscopic QE/MEC tensor
parameters. These dependencies retain explicit unsupported/inactive/discrete
classifications. Fixed tables do not satisfy the eventual full-physics scope.

## Reference validation

`reference/nuclear_inelastic.cxx` includes the **unmodified scanner translation
unit**. It exposes its actual CLI plus per-state binding, phase-space and
Jacobian evaluations. `scan` preserves the native default cache; `scan-direct`
sets `RunOpt::EnableBareXSecPreCalc(false)` before the same scanner CLI starts.
The reference repositories are not edited. Comparisons record source/config,
library, executable, PDG and external-data identities.

`scripts/validate_nuclear_inelastic.py` checks nominal/varied bound states,
native density/histogram probabilities, both separately folded components,
parameter derivatives, and reference/quadrature refinement. A 0.5% relative
plus 0.0002 nb/(GeV unit cosine) pilot scanner-comparison budget is used,
with additional sampling refinement in the small inelastic tail. This is a
development acceptance budget, not a numerical uncertainty for a student fit.
`scripts/validate_nuclear_surfaces.py` separately checks direct Wcut surface
terms and the cached spline's interior derivative against native evaluations.
Both scripts checkpoint outputs and verify receipts before reuse.

## Accepted results

The [accepted snapshot](../../audit/nuclear-c12-2026-10-29/summary.json) records:

- 576 bound-state comparisons: 144 kinematics/species states, nominal and
  perturbed parameters, each in both joining modes. Maximum nonzero relative
  error is about 3.5e-8, dominated by the already documented BW normalization.
- 42 native radial-density/histogram checks; independent radial integration
  and implicit-shell derivative tests in the offline suite.
- Eight lab kinematics in both modes, with RES and DIS checked separately.
  Worst differences from the refined scanner are 0.171% RES and 0.341% DIS.
  The small inelastic tail required 524288 Halton states, 768 radial and 2048
  momentum midpoints; other points used 65536/192/1024. Coarser comparisons and
  quadrature differences remain in the records.
- All 97 nuclear-input partial derivatives refine; four scaled random
  directions at two finite-difference steps pass in each mode. These are
  numerical directional tests, not 97 independent native parameter scans.
  `RES-Mv`, `RES-Omega`, `BY-A` and `NRB-EM-XSecScale` additionally agree with
  folded scanner finite differences in both modes.
- Independent Wcut surface checks use 144 native states; eight additional
  states check the cached spline's bulk derivative at two steps.
- After those component gates, all four C12 components agree at the same
  sixteen point/mode combinations. QE/MEC differences are below 1.4e-11 relative
  in this matrix. The combined eight-parameter Jacobian passes refinement and
  channel-scale identities. The full offline suite has **73 passing tests**;
  wheel construction and bundled PDF-topology inclusion also pass.

At E=2.222 GeV, Eprime=1.1 GeV and cosine=.9, using `scanner_cached`:

| Component | JAX | Scanner |
| --- | ---: | ---: |
| QE | 26.6796054 | 26.6796054 |
| MEC | 446.5827232 | 446.5827232 |
| RES | 7027.3781918 | 7027.3831377 |
| DIS | 5037.5275714 | 5038.0615207 |
| Total | 12538.1680919 | 12538.7069871 |

The table uses nb/(GeV unit cosine). No total was accepted through cancellation
of failed components. Tensor knots may have valid values with undefined shape
derivatives; the complete interface preserves that distinction and permits
scale-only derivatives when the table coordinates are fixed.

## Reproduction and next scope

```bash
source /Users/pbarham/opt/genie-dev/setup_m5.sh
unset GXMLPATH GENIE_REWEIGHT GENIE_PDG_TABLE
.venv/bin/python scripts/build_nuclear_reference.py
.venv/bin/python scripts/validate_nuclear_inelastic.py --output out/NEW-nuclear
.venv/bin/python scripts/validate_nuclear_surfaces.py \
  --base-audit out/NEW-nuclear --output out/NEW-surfaces
.venv/bin/python scripts/validate_c12.py --nuclear-audit out/NEW-nuclear \
  --surface-audit out/NEW-surfaces --output out/NEW-c12
```

Use `--resume` only with matching source/runtime identities. Completed native
batches have input/output receipts; native batches can also be reused from a
previous snapshot with matching native identity. The current validator reuses
completed Jacobians, directions and native derivative checks on exact resume.

`examples/components/c12.py` is the GENIE-free entry point. Its model has 100 scalar inputs,
including shared constants and the external removal-energy shift. The initial
four-component Jacobian compilation/check took about 274 seconds in this run
while other validation was active. This is not a steady-state timing or a
speedup claim; dense quadrature and batched evaluation still need profiling.
Complete energy/solid-angle bins, fit-level numerical budgets, student fit
closure, and microscopic tensor/PDF parameterization remain next work.
