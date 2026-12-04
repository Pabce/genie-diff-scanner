# Examples

## `fit_quickstart.py`: the shortest end-to-end fit

Four GEM21_11a parameters fitted to one carbon spectrum (Sealock et al.,
0.961 GeV, 37.5°) in about 20 seconds. The [README](../README.md#fit-a-tune-to-data-end-to-end)
walks through it.

```bash
python scripts/memguard.py --limit-gb 8 -- python examples/fit_quickstart.py
```

## `fit_c12.py`: fit GENIE parameters to carbon electron-scattering data

This example fits the nine C12 inclusive spectra of arXiv:2009.07228, figures
6–8 (the settings [genie-xsec-scan](https://github.com/Pabce/genie-xsec-scan)'s `reproduce_c12_ee.py` draws), with
GEM21_11a_00_000 in GENIE's event convention. The data are in
[`data/c12_inclusive_electron.csv`](data/c12_inclusive_electron.csv), with
their sources and citations.

```bash
pip install -e '.[examples]'                       # matplotlib
python scripts/memguard.py --limit-gb 12 --timeout 5400 -- python examples/fit_c12.py
```

| Option | Default | |
| --- | --- | --- |
| `--panel-set` | `all` | `fig6`, `fig7`, `fig8` or `all` (as in `reproduce_c12_ee.py`) |
| `--fit` | the four channel scales, `RES-Mv`, `RES-Omega` | comma-separated GENIE parameter names |
| `--omega-min` | 0.02 GeV | points below are drawn but not fitted (nuclear excitations, elastic tail) |
| `--convention` | `event` | `raw` for the plain nuclear-state average |
| `--accuracy` | 1e-2 where it covers a spectrum, else 1e-3 | fold accuracy |
| `--steps` | 8 | most Levenberg–Marquardt steps in one run; run again to continue |
| `--outdir` | `out/fit_c12` | history, predictions, `summary.json` and plots |
| `--plot-only` | | redraw from `--outdir` without any physics |

Every accepted step is written to `history.json`, and running the same command
again continues from the last step. `summary.json` holds the fitted values,
their curvature errors and correlations, χ² overall and per spectrum (at
nominal and after the fit), the effective degrees of freedom, and the timings.

### Expected output

With the defaults, 512 points are fitted and 6 points below 20 MeV are left
out. On an Apple M5 (CPU), the run took:

- 190 s to build the nine spectra;
- 200 s for each evaluation with the six-parameter Jacobian;
- 6–9 minutes for each Levenberg–Marquardt step, including the rejected trials;
- about an hour for eight steps.

Peak memory was 4.6 GB. The spectrum at 3.595 GeV, 16° needs fold accuracy
1e-3, and the others use 1e-2.

| | χ² | ν | χ²/ν |
| --- | --- | --- | --- |
| nominal GEM21_11a_00_000 | 15651.0 | 512 | 30.6 |
| after 8 steps | 6495.0 | 506 | 12.8 |

By the last step χ² changed by less than 2 per step. The fitted values, with
one-sigma errors from the curvature of χ² (not rescaled by χ²/ν):

| Parameter | Nominal | Fit |
| --- | --- | --- |
| `QEL-EM-XSecScale` | 1 | 0.890 ± 0.003 |
| `MEC-EM-XSecScale` | 1 | 1.482 ± 0.013 |
| `RES-EM-XSecScale` | 1 | 1.213 ± 0.016 |
| `DIS-EM-XSecScale` | 1 | 0.666 ± 0.017 |
| `RES-Mv` | 0.84 GeV | 0.774 ± 0.003 GeV |
| `RES-Omega` | 1.05 | 1.25 ± 0.04 |

The largest correlations are between `RES-EM-XSecScale` and `RES-Mv` (−0.84),
and between `DIS-EM-XSecScale` and `RES-Omega` (+0.83). χ²/ν stays well above
1 because the tabulated errors are random errors only. A six-parameter change
also cannot fix the shape of the dip region at 1.5–3.6 GeV.

The plots in [`figures/`](figures/) are from this run.

![Fitted spectra](figures/c12_fit_all_spectra.png)

![Parameters and convergence](figures/c12_fit_all_parameters.png)

In each panel, ν_eff is the number of points minus that spectrum's share of
the fitted parameters (the leverage of the whitened Jacobian). The panels' ν_eff
add up to the joint N − rank. The errors are the tabulated point errors, with
no covariance and no priors.

## `fit_hydrogen.py`: fit the resonance region on a free proton

This example fits GEM21_11a_00_000, the electron version of G21_11a, to
the Hall C E94-110 inclusive e-p cross sections (Liang et al.,
arXiv:nucl-ex/0410027). There are 1273 points in 32 spectra, at E = 1.15 to
5.5 GeV, Q² = 0.3 to 4.6 GeV² and W = 1.1 to 1.96 GeV. The data file comes
from the [Hall C resonance-data archive](https://hallcweb.jlab.org/resdata/database/)
and is not part of the repository. The script checks its SHA-256.

```bash
curl --create-dirs -o out/data/cs_94_sys.dat https://hallcweb.jlab.org/resdata/database/cs_94_sys.dat
python scripts/memguard.py --limit-gb 4 -- python examples/fit_hydrogen.py
```

The fit uses RES and DIS only. Elastic e-p is a delta function at W = M and
has no point density, and every point is at W ≥ 1.1 GeV. The default fit has
five parameters: `RES-EM-XSecScale`, `RES-Mv`, `RES-Omega`,
`DIS-EM-XSecScale`, and `NRB-EM-XSecScale` (which scales DIS below `Wcut`).
`Wcut` is not fitted. RES stops at W = `Wcut`, so at fixed kinematics the
prediction's derivative with respect to it is zero almost everywhere. The
options are `--fit`, `--steps`, `--data`, `--outdir` (default
`out/fit_hydrogen`), `--figures` and `--plot-only`. Runs resume as in
`fit_c12.py`.

### Expected output

A free nucleon needs no nuclear fold. On an Apple M5 (CPU), the whole fit
took 1.6 s:

- 0.2 s to build the model;
- 0.9 s for the first evaluation with the Jacobian, including compilation;
- 0.02 s for each later evaluation;
- 8 Levenberg–Marquardt steps to convergence.

Peak memory was 0.4 GB.

| | χ² | ν | χ²/ν |
| --- | --- | --- | --- |
| nominal GEM21_11a_00_000 | 564699 | 1273 | 444 |
| fit | 41619 | 1268 | 32.8 |

| Parameter | Nominal | Fit |
| --- | --- | --- |
| `RES-EM-XSecScale` | 1 | 0.998 ± 0.008 |
| `RES-Mv` | 0.84 GeV | 0.879 ± 0.001 GeV |
| `RES-Omega` | 1.05 | 2.41 ± 0.01 |
| `DIS-EM-XSecScale` | 1 | 0.911 ± 0.001 |
| `NRB-EM-XSecScale` | 1 | 0.832 ± 0.004 |

The errors are from the curvature of χ², not rescaled by χ²/ν.
`RES-EM-XSecScale` and `RES-Mv` are correlated at −0.94.

At nominal, the tune overshoots the resonance region above Q² ≈ 1 GeV² by up
to a factor of two. The fit corrects this mainly through `RES-Omega`, which
makes the resonance form factors fall faster with Q². What remains comes from
the shape of the model, which these parameters cannot change:

- the step at W = `Wcut` = 1.7 GeV, where RES ends and DIS takes over in full;
- the shape of the second and third resonance regions;
- the lowest-Q² spectra.

![Fitted hydrogen spectra](figures/hydrogen_fit_spectra.png)

![Hydrogen fit: convergence, parameters, correlations](figures/hydrogen_fit_parameters.png)

## `components/`

Earlier, single-model examples: free-nucleon CCQE and elastic scattering, IBD,
and C12 QE, MEC and RES/DIS through the module-level interfaces that predate
`genie_diff_scanner.tunes`. Some need external tensor or PDF files passed on the command
line. They show how the individual models are called; for physics work, use
the tune interface.
