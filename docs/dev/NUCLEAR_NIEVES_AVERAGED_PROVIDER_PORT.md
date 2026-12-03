# Defined bound-nucleus Nieves averaged-tensor composition

This developing fixed-state module enables the native `PrintDebugData=true`
tensor law while retaining the ordinary provider's kinematics, binding,
Coulomb correction, Qvalue shift, Pauli veto, normalization and species count.
It carries `t0` and `r00` from the same ordered Lindhard pair into the separate
averaged tensor helper. RPA-off resets the polarization coefficients but retains
these moments, as the native source does.

The free/OnShell debug branch has uninitialized moments in the pinned native
source. This API rejects it before evaluation. Its initial scope requires a
bound nucleus with A >= 4 and both species. The explicit potential is an input;
this module does not assess potential quadrature convergence or integrate an
initial nuclear state. Raw gradients remain unqualified and errors unavailable.

The new observer enables the selector in a separate linked native process,
initializes diagnostic-only logging fields, and rejects undefined states.
It preserves the ordinary observer's native public-density reconstruction,
actual provider/table/FF readbacks and separate potential projections. Exact
source replacements are recorded in
[source-v1](../../audit/full-port-execution-2026-10-31/nuclear-nieves-averaged-provider/source-v1/source-bridge.json).
No native source, layout or ABI is changed.

Two structural tests pass, including the rejected undefined branch and an
exactly zero below-threshold derivative with active invalid-input propagation.
The independent
[source review](../../audit/full-port-execution-2026-10-31/review-nuclear-nieves-averaged-provider/source.json)
finds no mismatch in the moment carry or inherited composition. The isolated
native observer builds successfully. The completed 72-state value pilot passes after
the averaged-tensor helper prerequisite. The pilot covers six
neutrino signs/flavors on C12, Ar40 and Pb208 at E=8 GeV, four BR Default/SuSA
RPA/Coulomb profiles, and `UseNuclearModel` binding. Its native default potential
is supplied explicitly. The maximum relative native discrepancy is 2.369e-13 under the unchanged
3e-11 gate. Actual provider/table/FF selectors, ordered Fermi momenta, bound-state
inputs and native public-density reconstruction are checked for every profile.
`pilot-v1/closure.json` binds all four native vectors, 72 saved pure comparisons
and runtime/source identities. This qualifies only the recorded values;
derivatives, initial-state averages, integrals and wider profiles remain
unqualified.

The [selected-control continuation](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/averaged-provider-xml-v1/summary.json)
now passes both native finite-difference steps for all 49 represented coordinates
on four fixed signed-muon C12/Ar40 states. The largest scaled discrepancy is
4.491e-8 under the original 3e-6 gate. The C12 rows are explicit support zeros.
The Ar40 rows exercise the live 42 form-factor/model inputs, table cells,
default relative shift and radius. The exact-C12 shift is present in its
vetoed rows. The global Pauli input uses LocalFGM while the owning Lindhard
branch uses the BR Default table. Coulomb is off in these derivative fixtures.

[Six isolated eager/JIT, JVP and VJP stages](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/averaged-provider-isolated-v2/seal.json)
pass on all four states, with no native libraries, modules, processes or
reference data reads. The native continuation retains the original pure
checkpoint under its source identity. Its [resume bridge](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/averaged-provider-xml-v1/resume-bridge.json)
explains changes in unused histogram and status code and freezes the unchanged
native key selectors. The isolated stages use a source snapshot so unrelated
worktree changes cannot alter an in-progress result.

Earlier processor failures remain recorded. One demanded a zero diagnostic
potential when Coulomb was disabled. Another used a boolean array mask to
choose one table cell. The final observer checks the actual disabled selector,
keeps the finite diagnostic, and validates the species by integer index.
The numerical evaluator is AST-identical across the processor repairs.
Additional configured providers and integrated initial-state and radial
expectations remain open.

The checked held manifest also accepts a resolved BBA07/ZExp provider and
live Coulomb `coulomb_inputs`. The dictionary identifies `mode`,
`scale_key`, `r0_key`, `alpha`, and the paired `coarse` and `fine` orders.
Set `r0_key` to null for the native Nieves Rmax mode. The held potential is then computed from the configured
radius and source density. A supplied fixed potential retains its older
explicit manifest route. The [linked ZExp Coulomb comparison](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/nieves-averaged-zexp-coulomb-v1/summary.json)
agrees within 4.15e-14 on three nonzero states and one deuterium support zero.
The 50 active XML columns pass 100 linked stencils within 6.00e-9 scaled.
The refinement from order32 to order64 changes the Jacobian by 1.01e-9
scaled, and the directional and transpose cross-check agrees within 4.26e-16.

### Paired operator tolerance for live Coulomb

The linked qualification compares each derivative column on the physical
yield scale. For selected XML value $p_j$, use
$s_j=\max(|p_j|,0.01)$. The paired Jacobian at each row $i$ checks
$|\Delta J_{ij}|s_j \le \epsilon + \tau |f_i|$.
Here $f_i$ is the fine-rule yield, $\epsilon$ is the declared absolute
yield floor, and $\tau$ is the smaller of the caller's relative tolerance
and the frozen qualification coefficient 3e−6.

The same column norm gives the directional bound
$\tau |f_i|\sum_j |v_j|/s_j$ for a JVP with direction $v$. It gives the
transpose bound $\tau \sum_i |u_i f_i|$ for a VJP with cotangent $u$
after multiplying the derivative error in coordinate $j$ by $s_j$.
Both follow by the triangle inequality. The operators run forward or
reverse AD directly on both configured rules. The column absolute floor
propagates as $\epsilon\sum_j |v_j|/s_j$ for a JVP and
$\epsilon\sum_i |u_i|$ for a VJP in the same scaled coordinate.
The held Coulomb profile uses these bounds even when a column or
contraction is small. The independent vertex R0 endpoint checks in the
owning profile retain their separate convergence criterion.

The original isolated replay stopped when its generic output-relative
Jacobian test encountered the tiny finite columns. Its value and failure
receipts remain archived. The scoped yield-scaled check follows the
normalization already used for all 100 native stencils.
[Original replay log](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/averaged-zexp-all-operators-isolated-v1/nieves-averaged-zexp-all/jacobian.log)

The isolated v2 replay completed the value, Jacobian, JVP and VJP stages
for the 50-coordinate ZExp+Coulomb manifest. It reused both native stencils
per column and agreed within 5.43e−9 scaled. The updated absolute-floor
formula has a separate nonzero-floor, multirow cancellation test.
[Isolated replay](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/averaged-zexp-all-operators-isolated-v2/seal.json)

## Generated carbon-12 BR average

With the bound BR histogram, table Lindhard momenta, and Pauli, RPA and Coulomb corrections switched off, the generated owner integrates the averaged tensor over the accepted source. The conditional cross section uses the ordered neutron and proton Fermi energies. At the opening of the final-Fermi-energy branch the two transfer boundaries meet at the proton Fermi momentum. Continuing both to that common point preserves their contribution when differentiating the integral.

At 0.8 GeV two linked GENIE integrations each cover all 1,001 histogram bins, of which 652 have positive mass. Increasing the momentum order from two to three and the angular order from 16 to 24 changes the rate from 1.23257863614e−10 to 1.23257867497e−10 GeV⁻² per nucleus. The installed result agrees with the finer integral within 2.85e−14 relative. [Whole-source comparison](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/nieves-generated-averaged-moments/br-whole-comparison.json)

In ROOT bin 100 the checked conditional calculation includes the source probability and reproduces the displaced axial-mass and both Fermi-cell responses. The original discontinuous boundary gave a negative proton slope. At fixed neutron momentum the corrected bin contribution has a positive proton slope of 1.06295e−14 GeV⁻³. The whole-source Fermi-cell derivative and other nuclear models have separate checks. [Whole GENIE integral](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/nieves-generated-averaged-moments/whole-native/whole-16.json) · [Signed native values](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/nieves-generated-averaged-moments/native-cell-fields/signed-values/kp.json) · [Source integration](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/nieves-generated-averaged-moments/owner/production-integration.json)

## Generated carbon-12 EffectiveSF average

The no-RPA, no-Coulomb averaged-tensor EffectiveSF owner covers 1,001
histogram bins, with 652 occupied. Independent linked quadrature refinement
changes the rate by 5.55e−9 relative. The installed rate is
1.01857891003063e−10 GeV⁻² per nucleus and agrees with the finer linked
result within 1.65e−14 relative. The eight shape-coordinate Jacobian
columns pass both signed native step sizes, with a maximum yield-scaled
difference of 8.77e−8. The native stencil uses separately generated
signed ROOT histogram weights with the linked conditional tensor response
in each bin. The standalone JVP and VJP reproduce the checked Jacobian
contractions. This scope covers the eight shape coordinates.
[Native and checked operator review](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/nieves-generated-averaged-moments/effective/review.json)

The BR equal-neutron/proton displacement preserves the Fermi-energy gap
and agrees at both linked whole-source steps. The first independent
opposite displacement, ±3e−6 GeV, gives a 1.416e−6 GeV Fermi-energy gap,
outside the 7.127e−9 GeV smooth-domain bound. Its large signed slope
discrepancies remain recorded. An in-domain seven-bin comparison at
±1e−8 and ±3e−9 GeV restores agreement in bin 100 at both steps, with
maximum 1.03e−7 yield-scaled discrepancy against the independently
displaced neutron and proton cells. Validation of the two whole-source
columns uses those smaller steps.
[Outside-domain comparison](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/nieves-generated-averaged-moments/native-cell-fields/whole-opposite-fermi-direction-v1/outside-domain-first-step-v1.json)
· [In-domain pilot](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/nieves-generated-averaged-moments/native-cell-fields/whole-regular-opposite-fermi-pilot-v1/review.json)

The averaged Nieves checked adapter reuses its qualified rate for forward
columns and transpose contractions. With a complete column executor
attached, JVP also contracts the paired checked columns and checks the
product for finite values. Ordinary JVP still uses directional AD.

The installed BR profile passed the resumed checked JVP and VJP in
48.57 and 48.68 seconds, using the previously computed paired forward
columns and the current checked prediction. The original transpose
attempt had reached its 113-second limit.
[Installed operator readback](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/nieves-generated-averaged-moments/native-cell-fields/whole-equal-fermi-direction/resumed-products-live-v2/review.json)
