# Bounded nuclear-control derivative pilots

For the retained C12 nu_mu E=0.8 GeV LocalFGM fixture, two radial-measure
checks and five conditional derivative pilots are complete. This establishes
bounded evidence and measured cost; full folded nuclear derivatives remain open.

The physical unnormalized radial measure at fixed R0=1.4 fm is independent of
`pmax`, momentum cutoff, SRC fraction and removal energy. Its exact derivatives
therefore vanish. Merely differentiating normalized weights whose sum is one
does not test that physical normalization.

| Radial rule | Active / allocated nodes | Maximum scaled absolute Z-derivative residual |
| --- | ---: | ---: |
| r4 | 1564 / 15996 | 5.1817466e-7 |
| r8 | 3128 / 31992 | 4.5256596e-15 |

The coarse pmax residual exceeds the selected 3e-7 gate and is retained. The
fine rule passes. Cutoff and SRC radial tangents are exactly zero; every
inactive allocated weight tangent is also zero. The independent readback
checks all allocated arrays and derives the MHO normalization analytically.

Five fixed radii test pmax, cutoff, SRC, removal and radius derivatives with
p32/c24/q32/phi24. All raw value and derivative markers are zero. The r=1.3 fm
case reproduces the existing same-rule derivative anchor to 1.213e-15 scaled
error. These local checks do not establish full-radius convergence or clear
the moving-interface terms needed by the full fold.

Mean warm execution is 19.55 seconds per radius, with a maximum of 24.88 seconds
in this sample. A naive 1564-radius extrapolation is 8.49 hours before transport
and refinements; it is not a measured full-run cost. No full nuclear-gradient
run or new native finite difference was launched. The c24 pilot is distinct
from the c16 form-factor stage-A anchor.

Evidence: [root acceptance](../audit/continuous-campaign-2026-11-02/radial-nuclear-controls-review/acceptance.json),
[independent readback](../audit/continuous-campaign-2026-11-02/radial-nuclear-controls-review/pilot-result.json),
[bounded summary](../audit/full-port-execution-2026-10-31/nuclear-qel-radial/nuclear-controls-bounded-pilot-v2/summary.json).

The three full measure-array JSON originals are retained as lossless gzip files.
On a fresh checkout, restore missing files with
`python audit/continuous-campaign-2026-11-02/radial-nuclear-controls-review/restore_measure_arrays.py --restore`.
The helper verifies exact hashes and refuses to overwrite divergent originals.
