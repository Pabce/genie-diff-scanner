# Smith–Moniz light targets

The pinned Smith–Moniz owning integrator uses the one-dimensional hit-rest
Q² density for A<4. The portable implementation retains the weak propagator,
squared CKM-Vud, active CC scale and hit-species multiplicity. For deuterium,
tritium and helium-3 it applies the native deuterium Pauli factor. The free
electron-flavor route applies the additional native radiative correction with
its positive approximate outgoing-electron energy constraint. The heavy
Fermi-gas density and its public 96-point momentum projection are separate.

The [native comparison](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/smith-moniz-light-v3)
covers 864 points, including open threshold zeros, three light ions and free
proton/neutron, six signed probes, and Dipole, ZExp and RunningMA axial profiles.
The largest point discrepancy is 2.06e-13 relative. Two independent refinements
of the linked native differential integral agree to 6.30e-15, and the largest
portable integral discrepancy is 3.47e-14. The maximum difference from the
literal default native integrator is 1.50% on 8 GeV RunningMA tritium νe.
The physical total uses a moving log-Q² rule, with linear fallback when the
lower bound is zero. The independently refined observer integrates the
original public density on separate linear panels.

The G21 Default configuration failed natively during algorithm construction
because its inherited LwlynSmithFFCC/Default lacks the mandatory axial child.
The explicit named presets above instantiate their own axial child. This
failure applies to the recorded runtime configuration; other tunes can
provide a different inherited Default.

The [Dipole](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/smith-moniz-light-gradients-dipole-v1/summary.json),
[ZExp](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/smith-moniz-light-gradients-ZExp-v1/summary.json)
and [RunningMA](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/smith-moniz-light-gradients-RunningMA-v1/summary.json)
campaigns use 12 native rows per preset, 42, 47 and 43 represented XML
coordinates respectively, and two native steps per coordinate. Both point and
integrated responses are tested. Maximum scaled disagreements are 1.174e-8,
5.864e-9 and 1.813e-8. The portable campaign compares two rules for every
partial and saves JVP and VJP arrays. RunningMA's E0 is inactive for A<=2.
Its native energy is lab energy when active; the phase-space energy is the
hit-rest energy. The low-level light API accepts those separately when needed.

The common model interface exposes light_dSigma_dQ2, light_Q2_bin and
light_owning_total in natural units. Bins are integrals over reported finite
Q² intervals. The checked derivative API retains exact kinematic boundary
statuses, rejects singular form-factor controls, and requires quadrature
agreement for integrated operator calls.

Heavy-target follow-on comparisons cover the [signed-removal branch and
zero lower Q²](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/smith-moniz-exothermic-total-refinement-v1)
on H4 νe and C15 νμ. At the finest retained rules, the independent linked
totals and portable values agree within 1.12e-8. The H7 electron-neutrino
threshold is 29.38 keV even though the unclipped nuclear CM Q² endpoint at
threshold is negative. The physical Q² support applies its nonnegative
condition separately from that threshold minimization.

Two [rectangular lab bins](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/smith-moniz-finite-native-v2/order-24)
compare the internal Q²/ν route against direct native density integrated
in outgoing lab energy and cosine. The exact bin-corner and energy-edge
partitions give agreement within 1.53e-15 for the retained C12 νμ and Ar40
anti-νμ cases. The common compiler can also resolve explicit alternative
charged-current FF children. An elastic and an axial z expansion with
distinct T0/Tcut keys retain separate registry coordinates.

The [C12 lab-bin native derivatives](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/smith-moniz-lab-bin-gradients-v1/summary.json)
cover 43 XML coordinates at two steps, including the live removal entry, and
agree within 2.784e-9 scaled. The common checked amplitude operators also pass
an [isolated runtime seal](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/compiled-operators-isolated-v1/seal.json).
The C12 BBA07/Dipole rectangle now has two native steps for all 44
coordinates, including the selected neutron Fermi-momentum cell. The
largest scaled error is 2.66×10⁻⁹. In a Q² bin extending beyond the
moving upper boundary, the two nuclear columns match both native rules
within 6.09×10⁻¹⁰ relative. The public interface reports an undefined
derivative at an exact edge tie and a physical zero beyond the edge.
[Finite-bin review](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/smith-moniz-heavy-finite-bin-geometry/candidate-complete-review.json)

The [heavy named-preset witness](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/smith-moniz-heavy-presets-v1)
covers C12 νμ ZExp and parameterized Ar40 anti-ντ RunningMA. The finest
linked totals agree within 2.76e-8 relative.

### Stationary outgoing-lepton observables

For a stationary hit, `light_dSigma_dEprime` evaluates the Q² density at
the corresponding outgoing energy with Jacobian 2M. The measure includes
the full lepton azimuth. `light_outgoing_lepton_bin` integrates the same
two-body curve over an energy and cosine rectangle. Near tau threshold
two separate center-of-mass angular intervals can enter the same lab bin.

Sixteen compiled predictions across eight probe and target combinations
agree with independent integration of GENIE's linked Q² density and an
on-shell stationary-nucleon recoil within 3.01×10⁻¹⁴ relative.
The comparison used 728 center-of-mass point requests at five XML
settings per provider graph, with independent 24- and 48-point integration.
One axial coordinate per preset was checked at two native steps, with
maximum scaled error 1.10×10⁻⁹. One target per preset also exercised
every active public column and both derivative products. All 16 stationary
values were replayed exactly after extending the compiler to moving hits.
[Native and public comparison](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/smith-moniz-light-outgoing/complete-review.json)
and [current-source replay](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/smith-moniz-light-outgoing/current-source-bridge.json)

### Direct nuclear densities on light targets

For A < 4, GENIE resets the Fermi momentum and removal energy to zero.
The nuclear three-dimensional formula contains the inverse Fermi-sphere
volume. Its two-dimensional projection evaluates that formula at zero
momentum on a collapsed interval. In a linked check of eight target and
probe combinations, the one-dimensional cross section was finite and
positive throughout. The direct two-dimensional call alternated between zero
and a nonfinite result on adjacent representable Q² values. The
three-dimensional call was nonfinite for all 88 interior probes at
momentum 0.15 GeV, while a separate angular veto returned zero. GENIE's
light-target owning integrator selects the one-dimensional Q² law.
[Linked dimension comparison](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/smith-moniz-light-zero-fermi-volume/summary.json)

An explicitly supplied off-shell hit can put the free electron-flavor
radiative singularity inside the allowed Q² interval. At hit energy
0.45 GeV and invariant mass 1.6 GeV, the approximate electron energy crosses
zero at Q² = 0.8420162056 GeV². On both signed free targets the linked
GENIE point was finite at 0.7720162056 GeV² and reached the native
positive-energy assertion at 0.9120162056 GeV².
[Signed radiative controls](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/smith-moniz-light-radiative-contact/native.json)

### Kinematics used by the Smith–Moniz event visitor

GENIE's `QELEventGeneratorSM` takes the energy transfer from
`SmithMonizUtils::vQES_SM_lim`. At A < 4 the residual mass, removal energy
and Fermi momentum are zero. The utility evaluates
ν = (M²_recoil + Q² − M²_target)/(2 M_target), using the target-ion mass.
The stationary-hit cross-section projection above uses the struck-particle
mass in this equation. In GENIE's A=1 ion entries, the two masses differ by
13 eV for the neutron and 19 eV for the proton in magnitude.

All 48 linked density calls were positive and lay inside both Q² ranges.
At all 36 sampled points for deuterium, tritium and helium‑3, the event
utility gave negative energy transfer. Applying the visitor's four-vector
construction gave a spacelike recoil and a lepton energy above the beam.
For example, for a 0.8 GeV muon neutrino on deuterium at Q² = 0.0840908 GeV²,
the visitor transfer was −0.680705 GeV, compared with +0.0434574 GeV for
on-shell stationary-nucleon recoil. The public outgoing observables above
implement the stationary-hit cross-section projection. This comparison
evaluated the linked utilities directly and did not sample events.
[Source and linked transfer comparison](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/smith-moniz-light-event-transfer/complete-review.json)

### Moving struck nucleons

`native_hit_dSigma_dQ2`, `light_hit_Q2_bin` and `light_hit_owning_total`
accept the neutrino energy in the hit rest frame, the lab beam energy and
the hit invariant mass. The first energy and invariant mass set the
two-body support. The amplitude uses the PDG struck mass. RunningMA reads
the lab energy for A > 2.

Ten on- and off-shell states cover both signs on free and light targets and
include two tau cases below threshold. Across the point, partial bin and
total, all 30 public values agree with direct integration of GENIE's
linked density within 1.45×10⁻¹³ relative on positive support. Two native
axial-energy-scale steps give a maximum scaled derivative difference of
5.33×10⁻¹¹. Direct and transpose products reproduce the checked columns.
GENIE's default owning integration differs from its independently refined
density integral by up to 2.35×10⁻⁶ relative on these states.
[Moving-hit comparisons](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/smith-moniz-light-moving-owners/complete-review.json)

### Native phase-space coordinates

The hit-rest point interface accepts the same four inputs for three
callbacks, with Q² supplied in GeV² as it is in the GENIE interaction.
The table gives the factor multiplying the ordinary Q² density.

| Public observable | GENIE phase space | Factor |
| --- | --- | --- |
| `native_hit_dSigma_dQ2` | `kPSQ2fE` | 1 |
| `native_hit_logQ2_response` | `kPSlogQ2fE` | 1/Q² |
| `native_hit_dSigma_dQD2` | `kPSQD2fE` | 0.7 (1 + Q²/0.7)² |

GENIE divides by Q² in its logarithmic callback. The ordinary mathematical
density per unit ln(Q²/GeV²) multiplies the Q² density by Q². The explicit
`response` name preserves that distinction. The dipole coordinate is
1/(1 + Q²/0.7) with GENIE's fixed scale of 0.7 GeV².

Across six signed lepton flavors on A=1, deuterium, helium‑3 and C12,
the 192 public values agreed with linked callbacks to 3.11×10⁻¹⁵ relative
on positive support. Two independent axial-mass steps differed by at most
5.09×10⁻⁹ on the comparison scale. The exact zero transfer and above-range
controls returned zero before the coordinate transformation. GENIE threw
its unsupported-transformation exception for the lowercase `kPSq2fE`
request at every accepted interior point.
[Native phase-space comparisons](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/smith-moniz-hit-phase-charts/candidate-complete-review.json)
