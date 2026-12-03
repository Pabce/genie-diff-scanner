# Portable LHAPDF grid profile

The single-subgrid `cteq6` member0 reader is qualified for in-grid logcubic
values and regular coordinate derivatives against LHAPDF6.5.4. Preparation and
evaluation use pure JAX/x64; the table stays an external, hash-locked asset.
Unsupported extrapolation, multiple Q subgrids and alpha_s are explicit gaps.

The [seal](../../audit/full-port-execution-2026-10-31/hedis/lhagrid-seal.json)
verifies37,240 native points, four coordinate stencils, eight focused tests and
four isolated eager/JIT/JVP/VJP cases without native libraries or reference reads.
Away from x=1 the maximum scaled value error is2.02e-15. At the exact all-zero
endpoint, a separate64eps polynomial-coefficient allowance accounts for native
and JAX cancellation residuals; it is an empirical conservative roundoff scale,
not a rigorous libm bound. The ordinary2e-12 value gate is unchanged elsewhere.

Two five-point stencils stay within each interpolation cell and retain the
center positivity branch at every displaced point. Maximum scaled errors are
3.16e-11 for log(x) and8.37e-13 for log(Q²), against the unchanged2e-7 gate.
The failed original two-point stencil is preserved as truncation evidence.
Positivity kinks, knot derivatives and extrapolation are not covered by those
regular derivative checks. Exact supported outer-coordinate derivatives retain
the full one-sided branch instead of a clipped half tangent.

The asset is pinned to `pochoarus/genie_he_data` commit
`25ea060c7e42c8492c95be69360699fb81d4fcae`, with Git blob and SHA256 checks.
Only metadata and central member0 were imported locally; neither the external
PDF nor the upstream source archive is redistributed. The metadata describes
CTEQ6M, whereas the HEDIS proceedings call its LOI PDF CTEQ6D; no substitution
resolves that discrepancy. The [acquisition records](../../audit/full-port-execution-2026-10-31/hedis/source-plan-v1/review.md)
retain source attribution and the exact provenance.

This bounded PDF qualification does not qualify HEDIS structure-function XML
derivatives, densities, integrals, NLO evolution or any complete high-energy tune.

## HERA and NNPDF central-member extension

`assets.lhagrid_multi` adds exactly touching Q² subgrids with common x/flavor
axes. It selects the upper subgrid at a shared threshold and retains each
block's own one-sided logarithmic slopes. The two-Q-knot fallback remains
logarithmic bilinear interpolation. Unsupported layouts fail explicitly;
extrapolation remains outside the profile.

The exact HERA member has one162×161×11 block; NNPDF has three150-point x
blocks with24,41 and35 Q knots and13 flavors. Resolved ForcePositive=0
preserves signed values. HERA's x=1 entries are nonzero and retain their literal
signs; only NNPDF's verified zero endpoint uses the coefficient-roundoff
allowance. The earlier zero-endpoint assumption is preserved as a failed
validator attempt.

The [extension seal](../../audit/full-port-execution-2026-10-31/hedis/lhagrid-nlo-seal.json)
verifies621,388 nominal values, eight regular-coordinate derivative checks,
eight tests and six isolated eager/JIT/JVP/VJP cases. All34 native vectors
contain762,156 rows including derivative stencils. The largest nonendpoint
scaled discrepancy is9.51e-16; the largest derivative discrepancy is2.84e-10.
Two exact-binary replays have byte-identical output and record the actual
loaded-image paths/UUIDs and available library hashes. Source and result
reviews are independent. Large native vectors and PDF-derived arrays remain
local with tracked hashes and reproduction commands. This extends the PDF
reader only; it does not qualify an NLO cross section or complete tune.
