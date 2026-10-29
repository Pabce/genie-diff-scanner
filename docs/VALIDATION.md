# Validation contract

This document defines physics acceptance work. Completed evidence includes the
runtime audit, analytic moving-boundary prototype, [C12 QE](QE_C12.md),
[C12 MEC and QE regression](MEC_C12.md), and [elementary RES/DIS](RES_DIS.md).
The suite has 57 tests. QE/MEC each have 280 native points and three finite bins;
RES/DIS have 468 native points, 33 control checks at two finite-difference steps,
physical Wcut integration checks, and numerical derivative checks for all 76
explicit inputs. The full native PDF-floor derivative is undefined at .8;
validation separates nominal values/selected fits from smooth full-input tests.
The three RES width-limit derivative checks use an independently converged
integral of the native BW formula because the cached native quadrature is noisy.
This is not validation of a full G21 nuclear total or the student's fit.

## Reference hierarchy

1. Analytic identities and independent limiting-case calculations.
2. Direct kernels from the explicitly resolved GENIE source/build/configuration.
3. Scanner component predictions under matching folds, units and normalization.
4. Experimental observables constructed according to dataset definitions.

Native events may provide separate checks but are not the default numerical
oracle. Known empirical-MEC finite-retry bias in historical G18 samples does
not define G21 tensor physics or justify copying that bias.

## Configuration and provenance

Every accepted comparison records: model/tune identifier; scanner and GENIE
commits plus relevant dirty-file hashes; executable/library hashes; active XML
and data hashes; parameter vector and overrides; target/probe/kinematics; units;
cuts; folding and shape-normalization settings; quadrature controls; software
versions; command; timing; component/status results. Reference adapter code is
versioned in this repository. The static audit manifest is not this receipt.

## Values and physics invariants

- Test each component and hit species before totals. Never accept cancellation
  between two incorrect components as total agreement.
- Verify tensor-grid entries, off-grid interpolation, edge/support conventions,
  lepton contraction, dimensional factors and nuclear/species scaling.
- Verify resonance sum, line-shape normalization, DIS flavor bookkeeping,
  multiplicity-probability normalization and DIS/NRB scale coupling.
- Test nominal and multiple perturbed parameter vectors, several kinematic
  regimes and at least the targets claimed by the first release.
- Include physical zeros, nonphysical inputs, missing assets, unsupported
  models and exhausted quadrature budgets; their statuses must be distinct.
- Verify original physical cuts without fitted normalizations or arbitrary
  boundary smoothing. A total fails if any required component fails.

The scanner's raw d2 in Eprime/costheta is per GeV per unit cosine. For
azimuthally symmetric per-steradian output divide by 2*pi; nb to microbarn
requires another division by 1000. Distinguish per nucleus from per nucleon.
Record units explicitly rather than inferring them from filenames.

## Derivative tests

1. Analytic scale derivatives and mixed DIS/NRB dependence provide simple controls.
2. For a normalized random direction v in scaled parameter coordinates, compare
   autodiff J*v with centered finite differences over a sequence of step sizes.
   Tighten reference integration enough to identify a stability region. Near
   constraints, use suitable one-sided checks; label actual nondifferentiability.
3. Test parameter-dependent normalization and invariances/cancellations, including
   target/reference energy-shift cancellations and genuinely inactive parameters.
4. Refine integration independently for values and gradients. Forward convergence
   alone is not derivative convergence.
5. For moving boundaries, include analytic integrals with known endpoint terms,
   root motion, Wcut crossings and threshold/topology changes. A derivative of
   a discretized step function is not proof of the physical integral derivative.
6. Compare a derivative on the same implementation with at least one independent
   reference route. Finite differences of the JAX forward pass alone can share
   a modeling error.
7. Check shared parameters across all dependent components and optional branches.
   Unsupported parameters must fail explicitly rather than return zero.

## Accuracy budgets

Choose tolerances in M1 from the observable's scale and the experiment's
sensitivity. Use combined absolute/relative tolerances, since relative error
alone is meaningless at zeros. Report pointwise worst cases and distribution
of errors, not only a mean. Assess the aggregate prediction discrepancy using
the data covariance where available, e.g. delta_mu^T C^-1 delta_mu, and test
whether numerical changes shift fitted parameters or the objective materially.
Do not declare a universal percentage threshold before this study.

Numerical quadrature error, reference approximation error, response-table
discretization and physical model uncertainty are different quantities. Embedded
quadrature estimates are diagnostics, not rigorous bounds or model uncertainty.

## Experimental and fit checks

Use the published data definition. A central-angle point curve is not an
energy-bin/solid-angle average. Integrate in cos(theta) with the proper
acceptance and normalization; split integrations at cuts such as the active
Q2 floor. Respect whether data are radiatively corrected and whether acceptance
has already been unfolded. Do not add a second experimental correction.

Record covariance availability and correlated normalization nuisances. Do not
infer priors from the screenshot's percentages. For the student comparison,
reproduce the existing objective and bounds before changing fitting methodology.

Run synthetic-data closure for identifiable parameter combinations, multiple
starting points, held-out kinematics and a tighter-integration refit. Report
Jacobian singular values/degeneracies and distinguish local Hessian uncertainty
from a profile or posterior result. Include an exposed parameter outside the
original eight in an integration-level test before claiming generality.

## Performance and resumability

Report compilation, steady-state prediction, derivative and full-fit timings
separately, with hardware, precision and accuracy settings. Synchronize backend
work when timing. No speed claim before equivalent-accuracy measurement.
Costly reference grids/fits must emit periodic stdout progress and save
parameter vectors, objective, optimizer state where available, completed chunks
and immutable input/runtime identities. Resume matching checkpoints; preserve
failed partial outputs rather than starting over by default.
