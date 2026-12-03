# Dark-DIS native defaults and explicit overlay

The selected GDM18_00a_00_000 QPMDMDISPXSec/Velocity0 factory has been
read without numerical registry overlays. One native process completed in
1.99 seconds: 31 original GetParam<double> reads and seven provider registry
exports, with no cross-section, Integral or derivative evaluations.

The 28 inputs exposed by the retained pure interface resolve to 26 XML origins
in the unmodified native configuration. Two pairs share origins: the owning
and structure-function Weinberg angles, and the structure-function and BYPDF
PDF-Q2min reads. The latter both resolve through GRV98LO/Default to 0.8;
the floor is absent from their own visible registries. The original GRV object
is shared with the selected Aivazis charm child.

| Selected input | Native default | Accepted explicit overlay |
| --- | ---: | ---: |
| ZpCoupling | 0.1 | 0.2 |
| DarkLeftCharge | 1 | 0.7 |
| DarkRightCharge | 1 | -0.3 |
| DarkScalarCharge | 1 | 0.8 |
| BYPDF PDF-Q2min | 0.8 | 0.91 |
| Structure PDF-Q2min | 0.8 | 0.8 |

The accepted overlay explicitly writes all 28 local consumer entries. Those
entries remain independent even where names or nominal values match. No
artificial 27-parameter grouping is introduced. The three additional Aivazis
CKM/mass reads share native origins but remain fixed and inactive under the
observed DarkMatter veto; they are outside the 28-input derivative API.

The origin assignment combines checked XML declarations, original lookup
precedence and child routes, full registry exports and actual getter values.
It does not claim runtime interception of which XML entry supplied each read.
The DM and mediator masses were explicitly set through AddDarkMatter(.1,3.);
they are external fixed inputs, not inferred XML defaults.

The native 0.8 floor coincides with a fixed GRV provider branch and the F1/F2
cut. No derivative qualification at that default follows from the separate
0.91 overlay. Native-default cross sections, full derivatives, the 16-row
physical total and full-tune qualification remain open. A bounded derivative
pilot is authorized on the explicit overlay with live integration geometry;
that pilot's result is separate from this mapping acceptance.

[Root mapping acceptance](../../audit/continuous-campaign-2026-11-02/dark-dis-parameter-gradient-review/acceptance.json),
[independent XML/getter review](../../audit/continuous-campaign-2026-11-02/dark-dis-parameter-gradient-review/native-defaults-result.json),
[native candidate](../../audit/full-port-execution-2026-10-31/dark-dis-native-default-getter-readback-v1/candidate.json).

## Bounded derivative pilot on the explicit overlay

One native-free actor completed in 2.85 seconds. It rebuilt the complete
12x12 integration geometry inside the differentiated function, including
XML-dependent edges, BY inverses, ROOT triangle crossings, nodes and weights.
The baseline value exactly reproduced the accepted fine value
0.0016560019687998256 GeV^-2 for the selected proton u-valence row.

An actual BY-A JVP seeded by 0.538 gave 0.0002772090430643181. Two pure
central differences agreed with scaled discrepancies 2.33e-10 and 1.55e-11;
their scaled stability was 2.17e-10. A second actual JVP seeded by gZp=0.2
reproduced the 4*sigma identity to 1.31e-16 relative. There were exactly two
JVPs and four pure finite-difference values, with no native evaluations.
Observed process peak memory was 585 MB, not a guaranteed memory bound.

All raw gradient markers remain 7 (unqualified). These are bounded operator
and cost diagnostics. The derivative-axis and native two-step checks below add separate evidence;
the full Jacobian and physical channel sum remain open.
[Independent pilot acceptance](../../audit/continuous-campaign-2026-11-02/dark-dis-gradient-pilot-review/acceptance.json).

Two further BY-A JVPs now compare q8/x12 and q12/x8 against the saved q12/x12
result. The scaled differences are 1.99573e-5 and 1.43443e-6, both below the
selected 5e-5 derivative diagnostic gate. Both primals reproduce their saved
values within 1.32e-16 relative. This actor took 4.18 seconds; the fine JVP was
reused, with no new finite differences or native evaluations. Same-evaluation
status outputs remain value0/gradient7. These differences are numerical
refinement diagnostics, not rigorous bounds. The native check below is separate;
the full Jacobian remains open.
[Independent derivative-axis acceptance](../../audit/continuous-campaign-2026-11-02/dark-dis-gradient-axis-review/acceptance.json).

## Native BY-A two-step comparison on the selected overlay

Four fresh setting geometries and four native actors now cover the two saved
central-difference steps, 2.6900000000000003e-5 and 6.725000000000001e-6.
Every setting retains the complete 12x12 rule with 96720 nonzero nodes. All four
geometries passed before native execution. Across 386880 original parent-density
evaluations, the largest native/pure value discrepancy is 2.62e-16 relative.

Independent parameter/value-scaled native-FD differences from the saved live
BY-A JVP are 2.34210e-10 and 1.55361e-11; two-step stability is 2.18674e-10.
The full geometry/native work took 31.04 active seconds, including completed
attempts preserved during saved-only validator repairs. No pure value, JVP or
completed native/geometry calculation was repeated. The original 480-second
combined cap and 60-second process caps were unchanged.

Each native setting retained the genuine owning clone, 31 original parameter
getter reads, seven full provider exports, cache preconditions, physical support,
and exact per-row before/after state/domain checks. Native startup and owning
global limits are bit-identical. The native upper Q2 bound is
36.65786751766563 versus pure geometry 36.657867517665636: one binary64 ULP.
The saved validator now uses the already-declared 5e-12 comparison tolerance;
both actual values remain recorded. The other repair loads each saved NPZ array
once instead of repeatedly decompressing it. Neither repair changed physics.

The four original integrator diagnostic entries ended intentionally after the
requested density batches. They are not accepted adaptive Integral results.
The selected C12 proton u-valence row, including Z=6 once, remains distinct from
the 16-row total. Raw derivative marker7, the explicit28/native26 distinction,
and the open full-Jacobian/default-profile/tune work are preserved.

All 96 raw chunks remain on disk. Their exact original bytes are committed as
lossless gzip archives with hashes and a saved-only restoration helper; duplicate
raw chunks are excluded from Git. Both independent review and archive readback
verified every original hash.
[Native comparison acceptance](../../audit/continuous-campaign-2026-11-02/dark-dis-native-BYA-review/acceptance.json),
[saved-only original restoration](../../audit/full-port-execution-2026-10-31/dark-dis-overlay-native-BY-A-fd-commit-v1/restore_raw.py).

## Selected overlay28 directional operator evidence

On 2026-11-03, one native-free actor evaluated the remaining 26 actual signed
nominal-coordinate JVPs at the accepted full live 12-by-12 geometry. The earlier
BY-A and ZpCoupling JVPs are reused as evidence with byte-identical fixture and
kernel, so all 28 selected overlay coordinates have individual directional
observations. There was no new baseline-only, finite-difference, native or full
Jacobian API call, and no prior A/g replay.

All 26 same-evaluation primals exactly match the saved baseline. The 15
source-inactive directions are exactly zero without projection. Both charge
directions were actually evaluated: their signed-coordinate tangents sum to
twice the primal, with root relative discrepancy 1.11e-16. The actor used 7.64
seconds under its 60-second cap, with observed peak RSS 522,338,304 bytes.

SF PDF-Q2min (coordinate22, nominal0.8) is physically shadowed locally by the
BYPDF floor0.91, but still appears in the finite numerical partition. Its actual
signed-coordinate tangent is -2.354115670845716e-11, or -1.4215657440020093e-8
relative to the value. This is retained as a numerical-partition diagnostic;
it is not forced to zero or promoted to a native physical derivative.

All raw gradient markers remain 7. These observations establish bounded operator
coverage, not validation of every active derivative, a gradient family, the
native26-default parameter space, the complete16-row sum, or a tune. Independent
finite-difference and refinement work continues with the active BYPDF-floor
coordinate. [Independent overlay28 operator acceptance](../../audit/continuous-campaign-2026-11-02/dark-dis-overlay28-review/acceptance.json).

## Active BYPDF-floor refinement and pure finite differences

The selected BYPDF PDF-Q2min consumer (coordinate27, nominal0.91) now has two
axis-JVP diagnostics and two central finite-difference stencils at relative
steps5e-5 and1.25e-5. The saved joint12-by-12 JVP was reused; no joint derivative
or baseline-only calculation was repeated. All quadrature nodes and weights
remained live at each changed point.

The q8/x12 and q12/x8 scaled derivative differences from the joint rule are
1.85556e-5 and9.95519e-8, below the5e-5 diagnostic gate. The two pure finite
differences agree with the saved joint JVP within4.12159e-11 and1.37180e-11
on the parameter/value scale; their mutual difference is2.74978e-11. The actor
used5.30seconds under60seconds, with peakRSS504,020,992bytes. Raw gradient
markers remain7; no native call was made.

Before launch, a progress-counter mismatch was corrected in a separatev2
package. Root verified whole-worker AST equality after removing only three
checkpoint aliases. The originally releasedv1 remains restored and unlaunched;
there was no numerical replay. Native comparison at these same four parameter
points is being prepared separately. This bounded check does not qualify the
native26-default parameter space, a gradient family, or the complete16-row total.
[Independent BYPDF-floor acceptance](../../audit/continuous-campaign-2026-11-02/dark-dis-BYPDFfloor-v2-review/acceptance.json).

## Native comparison for the independent BYPDF floor

Four native settings now reproduce the saved PDF-floor finite-difference values
with the structure-function floor held independently at 0.8. Each complete
12x12 geometry contains 96720 nonzero nodes; all four geometries passed before
the four native actors ran. Independent readback verified 386880 original
parent-density rows, 124 original getter reads and 28 complete provider exports.
All native/pure values agree within 4.45e-16 relative.

At half-widths 4.55e-5 and 1.1375e-5, the parameter/value-scaled native-FD
differences from the saved PDF-floor JVP are 4.12159e-11 and 3.24267e-12.
Two-step stability is 3.79733e-11. The geometry/native work used 24.0543 active
seconds, with no new pure or AD calls and no completed calculation replay.

The original owning-clone and exact per-row state/domain checks are preserved.
The four diagnostic integrator entries ended intentionally after their batches;
they are not adaptive Integral validations. The selected row, raw derivative
marker7, explicit28/native26 distinction, and unresolved physical channel sum
and full-tune claims remain unchanged. All 96 raw chunks remain locally, with
their exact bytes committed as verified gzip archives and restoration metadata.
[Independent native PDF-floor acceptance](../../audit/continuous-campaign-2026-11-02/dark-dis-native-BYPDFfloor-review/acceptance.json),
[saved-only restoration](../../audit/full-port-execution-2026-10-31/dark-dis-BYPDFfloor-native-FD-v1/restore_raw.py).

## Remaining active-coordinate axis and pure finite-difference checks

One actor completed 16 axis JVPs and 32 pure finite-difference values in 8.8282
active seconds, reusing two compiled axis operators and one forward operator.
It reused eight saved joint JVPs and performed no baseline or native replay.
The seven regular coordinates DarkLeftCharge, BY-B, BY-Cv1U, BY-Cv2U and
BY-X0/X1/X2 passed the selected axis and two-step checks. Their largest
parameter/value-scaled axis difference is 2.37006e-5; largest central-FD
difference is 6.73549e-10; largest step-to-step change is 6.37689e-10.
BY-X0 retains its negative nominal seed while its finite-difference half-widths
are positive. All raw derivative markers remain 7.

LowQ2CutoffF1F2 is explicitly unresolved. At its nominal 0.8, its moving cut
coincides with the independent structure-function PDF floor and a fixed
numerical 0.8 partition. The Whitlow physical continuation instead uses 0.35.
The central scaled-FD errors at half-widths 4e-5 and 1e-5 are 7.15426e-9 and
7.11236e-9, but the normalized one-sided gap changes from 2.56280e-8 to
1.68444e-8, a ratio 0.65727 when the step is quartered. Small central error alone
does not establish differentiability of this finite rule. The complete signed
one-sided/central values are retained for source and refinement analysis.

This evidence adds neither native stencils for these coordinates nor a full
Jacobian, native default-profile or tune qualification. The physical 16-row sum remains open.
[Independent remaining-coordinate acceptance](../../audit/continuous-campaign-2026-11-02/dark-dis-remaining8-review/acceptance.json).

## Tied-cut derivative diagnostic

Seven actual JVPs, sharing two compiled rules, completed in 5.3130 active seconds.
All four coarse offset primals are bit-identical to the saved finite-difference
values. Observed compiler changes to those primals therefore do not explain the
derivative discrepancy. Direct one-sided AD extrapolations retain a gap of
2.30066e-11, or 1.38928e-8 relative to the saved nominal value.

Doubling the Q2 rule from 12 to 24 changes the nominal value by 1.08356e-8
relative and the nominal tangent by 5.35428e-12 after value scaling. At the
smaller offset, the direct one-sided AD gap falls to 0.53037 of the coarse gap;
the fine central-secant sides still differ by 7.58417e-9 after value scaling.
The additional saved-only estimate 2*secant(h)-AD(h) leaves a scaled gap
4.68712e-9. That estimate requires a common limiting value and smooth one-sided
slopes; this pilot does not establish either assumption or a limiting derivative.

LowQ2CutoffF1F2 remains unresolved, all raw gradient markers remain 7, and the
production operator is unchanged. No native or forward-only calculation was
performed. [Independent tied-cut diagnostic acceptance](../../audit/continuous-campaign-2026-11-02/dark-dis-cut21-tie7-review/acceptance.json).

A source-only follow-up identifies four coincident 0.8 cuts: the structure
floor, LowF1 cutoff, an explicit numerical cut, and the first PDF grid knot.
At the selected independent floors 0.8 and 0.91, the density sees the effective
lookup floor 0.91. A private proposed rule uses that effective floor and moves
sub-floor auxiliary PDF knots to it, preserving the physical LowF1 boundary.
Its nominal unique panels coincide algebraically, but its perturbed finite
rules differ. New arrays, derivatives and identities are therefore required;
original native geometry and results cannot be relabelled. Preparation is
authorized for one nominal geometry comparison followed by six JVPs only after
separate release. The analytical continuum derivative remains a separate
reference option. No production correction or derivative promotion is made.
[Private cut-variant plan review](../../audit/continuous-campaign-2026-11-02/dark-dis-tied-cut-variant-review/plan-review.json).


## Private active-cut diagnostic completed

The private active-v3 rule preserves every nominal packed physical coordinate
and weight exactly across 96,720 rows; its dense-index map remains separate.
It removes redundant sub-floor auxiliary cuts while preserving the physical
LowF1 boundary. The perturbed rule is distinct from production. Six actual
JVPs shared two compiled rules; the total charge was 7.2108 process seconds,
including the failed import and successful saved geometry. A later saved-file
reader repair reused that geometry without exporting it again.

At q12-x12 and q24-x12 the nominal derivatives are -6.70719263025e-7 and
-6.70697796512e-7. Their central-FD discrepancies are 9.92738e-13 and
1.40941e-12 after nominal-value scaling, at the single tested half-width 1e-5.
The nominal derivative changes by 1.29629e-8 on that scale when q order doubles.
The q12 derivative shift relative to the original tied rule matches the saved
SF-floor numerical tangent to 6.47e-20 in absolute units. This is diagnostic
arithmetic evidence about the partition; it is not a continuum derivative proof.

All raw derivative markers remain 7. The production operator, original native
geometry and qualification gates are unchanged. Step-limit, quadrature and
physical-reference evidence are still required before derivative promotion.
[Independent private-rule diagnostic](../../audit/continuous-campaign-2026-11-02/dark-dis-tied-cut-variant-review/acceptance.json).


## Direct coupling and right-charge pure checks

Four actual axis JVPs and eight two-step finite-difference values completed in
6.9210 process seconds using the original production rule. The two axis JITs
and one forward JIT were reused across coupling (index 7) and right charge
(index 4). Their saved joint derivatives were references, without replay.
The negative right-charge seed -0.3 was retained with positive FD widths.

Maximum parameter/value-scaled axis, FD and step-stability differences were
6.19467e-7, 1.00080e-8 and 9.40165e-9, respectively, passing their declared
5e-5, 3e-5 and 3e-6 checks. These actual evaluations supplement the earlier
quartic and Euler identities. All raw derivative markers remain 7; isolated
native g/R comparisons and the tied-cut derivative remain separate obligations.
[Independent direct g/R evidence](../../audit/continuous-campaign-2026-11-02/dark-dis-g-R-review/acceptance.json).

The cut21 continuum-reference follow-up is source reviewed only: integrate
the analytic physical-density partial derivative, retaining original support,
clipping and target multiplicity, alongside each same-evaluation primal.
This differs from differentiating moving numerical nodes and weights.
Exact clipping/cut ties must be reported, and regularity plus quadrature
convergence remain unproved. Two proposed q12/q24 paired evaluations need
separate runnable review and release.
[Independent analytic-density source review](../../audit/continuous-campaign-2026-11-02/dark-dis-cut21-bulk-review/plan-review.json).

## Independent physical-density cut derivative

Two paired evaluations integrated the analytic density partial with respect to
LowQ2CutoffF1F2, with directional seed 0.8 and the original primal/support
arithmetic. The original positive-raw clipping indicator and strict Q2 < c
condition were retained, with nuclear multiplicity applied once. This evaluates
a derivative integrand; it does not differentiate the moving finite rule.

| Rule | Directional bulk integral | Scaled gap from private finite-rule JVP |
|---|---:|---:|
| q12/x12 | -6.706957218680502e-7 | 1.4215657479149288e-8 |
| q24/x12 | -6.706957307347426e-7 | 1.2474484262524685e-9 |

The scaled bulk difference between the rules was 5.354276426115382e-12.
Both primals exactly matched their saved private-rule references. Neither rule
sampled Q2=c or an unclipped-raw zero. Clipped-negative counts were 450 and
891, with dxdy weight measures 0.009330791879534605 and 0.00923823859064207;
these measures are not probabilities or uncertainties. All active nonzero-weight
nodes were included: 96720 and 193248 respectively.

The two pairs and two explicit schema witnesses used 4.019596 active seconds;
there were no AD, FD, native or separate geometry-export calls. Root independently
verified the saved values, signed differences and execution accounting. This is
bounded numerical evidence: absence of sampled ties does not prove continuous
regularity, and x refinement and dominated differentiation remain unresolved.
The production operator and raw marker 7 are unchanged. No continuum derivative,
full Jacobian, native adaptive Integral or tune is qualified by this result.
[Independent analytic-density diagnostic](../../audit/continuous-campaign-2026-11-02/dark-dis-cut21-bulk-review/acceptance.json).

## Native coupling and right-charge derivative directions

The selected explicit 28-control profile now has 8 native settings for this batch.
Independent saved-row readback verified 773760 original parent-density rows,
248 original getter reads and 56 complete provider exports.
The largest native/pure relative difference was 2.22045e-16.

| Coordinate | First FD/AD scaled difference | Second FD/AD scaled difference | Two-step stability |
|---|---:|---:|---:|
| 7 | 1.0004e-08 | 6.06324e-10 | 9.39772e-09 |
| 4 | 2.38315e-13 | 1.5478e-12 | 1.30949e-12 |

The batch used 32.509945 active seconds, with 0 fresh
geometry evaluations and 8 source-proven saved projections. It required
no new pure/AD or nominal baseline evaluations. All native exits were intentional
bounded-batch exits; the owning clone and exact per-row state checks passed.
All 192 raw chunks remain locally, with verified lossless gzip originals and
restoration metadata. Negative coordinate seeds retain their signs.

This is selected-coordinate evidence. Cut21, the native 26-default map, the
physical row sum and the adaptive Integral remain unresolved. The raw derivative
marker remains 7; no full Jacobian or global tune qualification follows.
[Independent native direction acceptance](../../audit/continuous-campaign-2026-11-02/dark-dis-g-R-native-review/acceptance.json).

## Seven regular native derivative directions

The selected explicit 28-control profile now has 28 native settings for this batch.
Independent saved-row readback verified 2708160 original parent-density rows,
868 original getter reads and 196 complete provider exports.
The largest native/pure relative difference was 5.55112e-16.

| Coordinate | First FD/AD scaled difference | Second FD/AD scaled difference | Two-step stability |
|---|---:|---:|---:|
| 3 | 3.85494e-13 | 9.23928e-13 | 1.30942e-12 |
| 9 | 1.62678e-10 | 9.47579e-12 | 1.53202e-10 |
| 13 | 6.74858e-10 | 4.10978e-11 | 6.3376e-10 |
| 15 | 7.40609e-13 | 3.35952e-12 | 2.61891e-12 |
| 24 | 1.20777e-12 | 5.13603e-12 | 3.92827e-12 |
| 25 | 1.24555e-12 | 1.24555e-12 | 0 |
| 26 | 3.67527e-13 | 2.25131e-12 | 2.61884e-12 |

The batch used 112.296312 active seconds, with 4 fresh
geometry evaluations and 24 source-proven saved projections. It required
no new pure/AD or nominal baseline evaluations. All native exits were intentional
bounded-batch exits; the owning clone and exact per-row state checks passed.
All 672 raw chunks remain locally, with verified lossless gzip originals and
restoration metadata. Negative coordinate seeds retain their signs.

This is selected-coordinate evidence. Cut21, the native 26-default map, the
physical row sum and the adaptive Integral remain unresolved. The raw derivative
marker remains 7; no full Jacobian or global tune qualification follows.
[Independent native direction acceptance](../../audit/continuous-campaign-2026-11-02/dark-dis-regular7-native-review/acceptance.json).

## Source explanation of the nominal cut branch

The source-only follow-up traces stable sorting, duplicate-edge coalescing,
scan/select tangents and both zero-weight masks. For the old nominal consumer-21
direction, the earlier equal SF-floor edge carries zero tangent, and coalescing
propagates it through the repeated edges. The remaining weighted pointwise
AD derivative agrees with the analytic bulk quadrature to one ULP at both orders.
This identifies the selected AD branch; it does not establish the derivative
of the old finite rule in a neighborhood when those cuts separate.

The selected contraction can be written F2*(A+B/c) below the cut, with B>0.
Uniform full SF/PDF bounds and clipping regularity at the selected c remain
unproved. An independent x check and a later native cut check are proposals
only; the user requested wrap-up before further execution.
[Source analysis and proof limits](../../audit/full-port-execution-2026-10-31/dark-dis-cut21-final-source-explanation-v1/explanation.md).
