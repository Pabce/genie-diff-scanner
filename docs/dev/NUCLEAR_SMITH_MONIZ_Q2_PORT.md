# Smith–Moniz regular Q² overlap

`models/nuclear_smith_moniz_q2.py` implements the regular nuclear branch of
pinned `SmithMonizUtils::Q2QES_SM_lim`. The independent construction uses the
strict convexity of ν₁−νmax and strict monotonicity of νmin−ν₂, with implicit
simple-root derivatives. Nuclear center-of-mass limits remain live, as do the
initial, final, target, residual and charged-lepton masses, kF, removal energy
and incident energy. Algorithmic bisection brackets do not become physical
root dependencies.

The declared domain has positive effective bound-nucleon energy,
b=(sqrt(mi²+kF²)−Er)²−kF²>0, target mass greater than that energy, kF>0,
and positive center-of-mass lower Q² above the residual-nucleus threshold.
A missing ν₁/νmax overlap is invalid, matching the native fatal branch rather
than inventing a physical zero. The separate νmin/ν₂ rejection retains native
collapse onto the upper Q² endpoint. The helper reports validity, collapse,
exact ties and missing overlap separately. Exact tangent/competing-root ties,
threshold equality, zero-rounded CM limits, kF=Er=0 and native minimizer/root
failure fallback behavior are outside ordinary derivative qualification.

The [accepted checks](../../audit/full-port-execution-2026-10-31/nuclear-smith-moniz-q2/xml-v3/summary.json)
include 144 native bounds over He4, C12 and Pb208, all six neutrino/antineutrino
flavors, energies 8 and 20 GeV and four Default/SuSA × parametrization profiles.
The maximum scaled value discrepancy is 1.331e-14 under a 3e-12 gate.
No collapsed interval occurred in this native value matrix.

For twelve C12 fixtures, all eight numerical inputs and the selected C12
proton/neutron Fermi-table cells and removal XML entry pass two independent
native finite-difference steps. The 22 checks have maximum scaled discrepancy
4.059e-8 under a 3e-7 gate. Every accepted perturbation retains the nominal
native endpoint activity. The classifier's arithmetic residual allowances
verify the stencil topology; they do not modify model support or smooth a tie.
This is selected-cell derivative coverage, not all-target table qualification.

The linked observer resolves the ordinary native utility and exports its
actual cached scalar values and native threshold. It calls the public Q²
utility only above that threshold. Diagnostic scalar perturbations update
squared mass caches consistently, without modifying GENIE source, ABI or PDG
data. Those perturbations are distinguished from actual XML/table overrides.
No threshold implementation or full cross-section total is qualified here.

Four independent geometry/domain tests pass, including an exact bisection
endpoint regression. The isolated twelve-fixture, eight-input eager/JIT/JVP/VJP
proof passes without GENIE/ROOT dependencies. The
[independent source review](../../audit/full-port-execution-2026-10-31/review-nuclear-smith-moniz-q2/resolution.json)
closed an exact-zero bisection endpoint defect; all other numerical function
ASTs remained unchanged. Tie derivatives remain unqualified.

Failed and superseded processing is retained. An inherited .025 GeV removal
center was corrected to the actual .02 GeV baseline before derivative work.
A target-mass finite-difference step then crossed the CM/Fermi lower-bound
transition for the anti-muon fixtures. Reducing only the target/residual-mass
stencils and requiring unchanged native topology resolves this failure with
the same production source and acceptance gates. Earlier successful native
vectors are reused only after exact input, executable, runtime, XML namespace
and payload checks. Pure values and derivatives were recomputed under the
accepted processor identity.

The [seal](../../audit/full-port-execution-2026-10-31/nuclear-smith-moniz-q2/seal.json)
records this bounded scope and the retained failures. Global threshold geometry,
full Smith–Moniz totals and complete tune dispatch remain separate work.
