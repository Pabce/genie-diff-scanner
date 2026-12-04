# Differentiable GENIE inclusive cross sections for fitting tunes

genie-diff-scanner re-implements the inclusive cross-section models of the
[GENIE](https://github.com/GENIE-MC/Generator) neutrino event generator in
[JAX](https://github.com/jax-ml/jax), in double precision. It reads a tune's XML
configuration directly and evaluates the tune's total cross sections and
outgoing-lepton spectra. Every continuous parameter in that XML can be set, and
for most of them it also gives exact derivatives
([the parameters](#tunable-parameters)). Fitting tune parameters to data then
takes Jacobians from autodiff instead of finite differences of a generator or a
scanner, and needs no GENIE or ROOT installation at run time.

![C12 fit](examples/figures/c12_fit_all_spectra.png)

*GEM21_11a fitted to the nine carbon spectra of arXiv:2009.07228 with six
parameters, by [`examples/fit_c12.py`](examples/fit_c12.py).*

## What it covers

| Tunes | Nuclear model | QE | MEC | RES | COH |
| --- | --- | --- | --- | --- | --- |
| G18_10a/b/c/d | LocalFGM | Nieves (dipole) | Nieves–Simo–Vacas | Berger–Sehgal | Berger–Sehgal |
| G18_10i/j | LocalFGM | Nieves (z-expansion) | Nieves–Simo–Vacas | Berger–Sehgal | Berger–Sehgal |
| G24_20i/j/k/l, AR23_20i, N24_20i | LocalFGM + correlated tail | Nieves (z-expansion) | SuSAv2 | Berger–Sehgal | Berger–Sehgal |
| G21_11a/b/c/d | LocalFGM | SuSAv2 hybrid | SuSAv2 | Berger–Sehgal | Berger–Sehgal |
| GEM21_11a/b/c/d (electrons) | LocalFGM | SuSAv2 hybrid | SuSAv2 | Berger–Sehgal | – |
| G18_02a/b/c/d | Bodek–Ritchie | Llewellyn-Smith | empirical | Berger–Sehgal | Berger–Sehgal |
| G18_01a/b | Bodek–Ritchie | Llewellyn-Smith | empirical | Rein–Sehgal | Rein–Sehgal |

For each of these tunes, every generator of its list (QE, MEC, RES, DIS,
charm, coherent and diffractive pion, hyperon, neutrino–electron) is
implemented, for neutrinos and antineutrinos, or for electrons in GEM21. Each
is checked on free nucleons, C12, O16, Ar40 and Fe56:

- totals agree with GENIE's splines to 1%;
- lepton spectra agree point by point with [genie-xsec-scan](https://github.com/Pabce/genie-xsec-scan), which calls
  GENIE's own kernels;
- derivatives agree with finite differences.

The grid of checks is in [docs/TUNE_STATUS.md](docs/TUNE_STATUS.md), and the
spectra in [docs/SPECTRA.md](docs/SPECTRA.md). Other tunes (G00, MK19,
GVLE18, GHE19, the dark-matter and HNL tunes) are not yet complete. Many of
their individual models are implemented under `genie_diff_scanner.core`.

What you can compute:

- total cross sections σ(E) per channel and summed, with Jacobians;
- d²σ/dE′dcosθ point spectra and bin integrals, in GENIE's event convention or
  as a plain nuclear-state average;
- predictions at measured electron-scattering points, in nb/(sr GeV);
- flux-averaged neutrino bins on composite targets (CH, H₂O, Ar, ...), with
  derivatives in the flux heights too;
- least-squares fits with bounds and per-spectrum χ²/ν_eff diagnostics.

## Install

```bash
git clone https://github.com/Pabce/genie-diff-scanner.git && cd genie-diff-scanner
curl -LO https://github.com/Pabce/genie-diff-scanner/releases/download/v0.1.0/genie-diff-scanner-data.tar.gz
tar -xzf genie-diff-scanner-data.tar.gz   # GENIE config and data at the pinned commit -> genie-ref/
python3.12 -m venv .venv && . .venv/bin/activate
pip install -e '.[test,examples]'
python scripts/memguard.py --limit-gb 8 -- python scripts/smoke.py
```

Python 3.12 or newer, JAX 0.12 on CPU, at least 8 GB of memory. The data
bundle (130 MB, attached to the
[v0.1.0 release](https://github.com/Pabce/genie-diff-scanner/releases/tag/v0.1.0))
holds the GENIE configuration and data files the models read.
[docs/INSTALL.md](docs/INSTALL.md) covers Ubuntu 22.04 (uv), the expected
smoke-check values and the compilation cache; [docs/LXPLUS.md](docs/LXPLUS.md)
covers CERN lxplus and HTCondor.

## Quick start

### From the command line, as with [genie-xsec-scan](https://github.com/Pabce/genie-xsec-scan)

```bash
genie-diff-scan --tune GEM21_11a_00_000 --probe 11 --target 1000060120 \
  --observable d2 --diff Eprime,costheta_l --fixed E=1.299 --fixed theta_l_deg=37.5 \
  --scan omega:0.1:0.85:76 --xsec-unit nb --components \
  --param RES-Mv=0.9 --jacobian RES-Mv,QEL-EM-XSecScale --output out/c12.csv
```

The options and the CSV are those of `xsec_scan`, plus three new options:
`--param` sets any tune parameter, `--jacobian` adds exact derivative columns,
and `--list-parameters` shows what can be set. Batch INI files work unchanged.
[docs/SCAN.md](docs/SCAN.md) lists the differences and a comparison with the
scanner.

### From Python

```python
import jax
jax.config.update("jax_enable_x64", True)
from genie_diff_scanner.tunes import build_tune
from genie_diff_scanner.observables import lepton

# numu on carbon, every generator of G18_10a's list
model = build_tune("G18_10a_02_11a", 14, 1000060120)
model.total(energies=[1.0, 2.0])                         # GeV^-2 per nucleus
model.jacobian(("QEL-Ma", "RES-Ma"), energies=[1.0, 2.0])

# electron data points: d2sigma/dOmega dE' in nb/(sr GeV), and its Jacobian
points = lepton.Points.from_energy_transfer(E_GeV, theta_deg, omega_GeV)
spectrum = lepton.PointSpectrum("GEM21_11a_00_000", 11, lepton.Target.nucleus(1000060120), points, accuracy=1e-2)
prediction, jacobian = spectrum.value_and_jacobian(("RES-Mv", "MEC-EM-XSecScale"), {"RES-Mv": 0.9}, together=True)
```

[docs/PYTHON_API.md](docs/PYTHON_API.md) describes the tune, observable and
fit interfaces.

### Fit a tune to data, end to end

[`examples/fit_quickstart.py`](examples/fit_quickstart.py) fits four
GEM21_11a parameters to one carbon spectrum (Sealock et al., E = 0.961 GeV,
θ = 37.5°, 60 points):

```python
import csv
import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
from genie_diff_scanner.fit import levenberg_marquardt
from genie_diff_scanner.observables import lepton

# 1. data: d2sigma/dOmega dE' in nb/(sr GeV), with its random error
with open("examples/data/c12_inclusive_electron.csv") as stream:
    rows = [r for r in csv.DictReader(line for line in stream if not line.startswith("#"))
            if r["panel"] == "C12_E0p961_th37p5"]
E, theta, omega, data, error = (np.array([r[k] for r in rows], float)
                                for k in ("E_GeV", "theta_deg", "omega_GeV", "xsec_nb_sr_GeV", "error_nb_sr_GeV"))

# 2. model: the tune's prediction at the same points, in the same units
points = lepton.Points.from_energy_transfer(E, theta, omega)
spectrum = lepton.PointSpectrum("GEM21_11a_00_000", 11, lepton.Target.nucleus(1000060120), points, accuracy=1e-2)

# 3. fit: whitened residuals and their exact Jacobian
names = ("QEL-EM-XSecScale", "MEC-EM-XSecScale", "RES-EM-XSecScale", "RES-Mv")
x0 = [spectrum.parameters[k] for k in names]          # the tune's nominal values

def value(x):
    return (spectrum.value(dict(zip(names, x))).total - data) / error

def value_and_jacobian(x):
    prediction, jacobian = spectrum.value_and_jacobian(names, dict(zip(names, x)), together=True)
    return (prediction.total - data) / error, jacobian.total / error[:, None]

result = levenberg_marquardt(value, value_and_jacobian, x0, names=names,
                             scales=[0.1, 0.1, 0.1, 0.084], lower=[0, 0, 0, 0.5], upper=[3, 3, 3, 1.5])
result.x, result.errors, result.chi2
```

```text
chi2 574.2 at nominal -> 115.7 (projected gradient below tolerance); chi2/nu = 115.7/56 = 2.07
  QEL-EM-XSecScale   1 -> 0.8674 +- 0.0081
  MEC-EM-XSecScale   1 -> 1.4410 +- 0.0281
  RES-EM-XSecScale   1 -> 1.0023 +- 0.0799
  RES-Mv             0.84 -> 0.8383 +- 0.0421
```

It takes 20 seconds and 2 GB. To fit something else, change the data, the
points, the tune or `names`. Any parameter marked *yes* in
[docs/PARAMETERS.md](docs/PARAMETERS.md) can go in `names`.

For the full fit to all nine carbon spectra that [genie-xsec-scan](https://github.com/Pabce/genie-xsec-scan)'s
`reproduce_c12_ee.py` draws (six parameters, about an hour, resumable, with
the plots above), run:

```bash
python scripts/memguard.py --limit-gb 12 --timeout 5400 -- python examples/fit_c12.py
```

[examples/README.md](examples/README.md) gives its options and the expected
result. It also describes
[`examples/fit_hydrogen.py`](examples/fit_hydrogen.py), which fits five
resonance-region parameters to 1273 e-p points from Hall C E94-110 in about
two seconds, since a free proton needs no nuclear fold.

## Tunable parameters

Every continuous parameter in a tune's XML can be set, and most of them can be
fitted. [docs/PARAMETERS.md](docs/PARAMETERS.md) lists them for every
supported tune, with nominal values, which channels read them and whether they
have a derivative. For any tune, probe and target:

```bash
genie-diff-scan --tune G18_10a_02_11a --probe 14 --target 1000060120 --list-parameters
```

The ones most often fitted:

| Process | Neutrino tunes | Electron tunes (GEM21) |
| --- | --- | --- |
| QE | `QEL-Ma`, `QEL-CC-XSecScale`; z-expansion `QEL-Z_A1`…`QEL-Z_A4` (G18_10i/j, G24, AR23) | `QEL-EM-XSecScale` |
| MEC | `MEC-CC-XSecScale` (G18_10, G21, G24, AR23); `EmpiricalMEC-*` (G18_01/02) | `MEC-EM-XSecScale` |
| RES | `RES-Ma`, `RES-Mv`, `RES-Omega`, `RES-CC-XSecScale`; `RES-CA50`, `GVCAL-Cv*` (Berger–Sehgal) | `RES-Mv`, `RES-Omega`, `RES-EM-XSecScale` |
| DIS | `DIS-CC-XSecScale`, Bodek–Yang `BY-*`, `DIS-HMultWgt-*` | `DIS-EM-XSecScale`, `BY-*` |
| COH | `COH-Ma`, `COH-Ro` | – |
| shared | `Wcut`, `CKM-*`, `CabibboAngle` | `Wcut`, `EM-Q2-min` |

Some parameters, among them the KNO multiplicity parameters of the neutrino
DIS models, `Charm-Mass` and `NSV-Q3Max`, can be set but have no derivative.
Asking for their derivative raises an error.

## Conventions

- Parameters are GENIE's XML keys (`QEL-Ma`, `RES-Mv`, `Wcut`, ...), resolved
  with GENIE's own precedence (tune directory, `CommonParam`, algorithm
  defaults). Unset parameters stay at the tune's values.
- Cross sections are per target nucleus (per nucleon for a free nucleon).
  Totals are in GeV⁻² and point densities in GeV⁻³; the observables convert to
  nb or 1e-38 cm².
- A dependence without a derivative, an unsupported configuration or a failed
  quadrature raises an error. It never becomes a zero or a NaN in a fit.
- The *event* convention (default) reproduces the lepton spectrum of GENIE's
  generated events. *raw* is the plain average over nuclear states, which is
  what the scanner computes for RES and DIS
  ([docs/OBSERVABLES.md](docs/OBSERVABLES.md)).

## Documentation

| | |
| --- | --- |
| [INSTALL.md](docs/INSTALL.md), [LXPLUS.md](docs/LXPLUS.md) | installation, clusters |
| [SCAN.md](docs/SCAN.md) | `genie-diff-scan` and migrating from [genie-xsec-scan](https://github.com/Pabce/genie-xsec-scan) |
| [PYTHON_API.md](docs/PYTHON_API.md) | tunes, observables, fits, memory |
| [PARAMETERS.md](docs/PARAMETERS.md) | every parameter of every supported tune |
| [examples/](examples/README.md) | the quick-start fit, the full C12 fit, a hydrogen resonance-region fit and single-model examples |
| [TUNE_STATUS.md](docs/TUNE_STATUS.md) | which tunes and channels pass which checks |
| [VALIDATION.md](docs/VALIDATION.md) | how values, integrals and derivatives are checked |
| [SPECTRA.md](docs/SPECTRA.md), [OBSERVABLES.md](docs/OBSERVABLES.md) | lepton spectra, GENIE's event convention, fit-ready observables |
| [docs/dev/](docs/dev/README.md) | design notes and per-model port reports |

## Repository layout

```text
src/genie_diff_scanner/
  tunes/          whole tunes: XML resolution, one module per generator family
  observables/    lepton.py (electron points), neutrino.py (flux-averaged bins)
  fit.py          Levenberg-Marquardt with bounds, chi2/nu_eff diagnostics
  scan.py         genie-diff-scan
  core/, models/  the individual cross-section models
  numerics/       quadrature, moving boundaries, interpolation
  assets/         readers for GENIE data files, small packaged inputs
examples/         fit_quickstart.py, fit_c12.py, fit_hydrogen.py, data, expected figures; components/ for single models
tests/            pytest; tests/test_tune_*.py check whole tunes
validation/       check scripts and their summary files
scripts/          memguard.py, smoke.py, data bundle, lxplus; development drivers
config/           model manifests used by the single-model interfaces
reference/        C++ programs that produced native GENIE references
```

`audit/`, the native-comparison records of the development, is a separate
repository ([docs/dev/AUDIT_REPOSITORY.md](docs/dev/AUDIT_REPOSITORY.md)). The
library and the tune tests do not need it.

## Tests

```bash
python scripts/memguard.py --limit-gb 8 -- pytest -q tests/test_genie_paths.py tests/test_fit.py tests/test_scan_cli.py
python scripts/memguard.py --limit-gb 8 --timeout 3600 -- pytest -q tests/test_tune_channels.py
```

Run one heavy test file at a time. Some of the older port tests read `audit/`
and fail without it.

## License, data and citations

genie-diff-scanner is distributed under the GNU General Public License v3
([LICENSE](LICENSE)). The models it implements, and the configuration and data
files in the data bundle, are GENIE's, under GENIE's terms
([genie-mc.github.io/copyright.html](https://genie-mc.github.io/copyright.html)),
which include the MCnet guidelines for academic use.

Cite GENIE (C. Andreopoulos et al., Nucl. Instrum.
Meth. A 614, 87 (2010); arXiv:2106.09381) and the papers of the models and the
tune you use. The example data come from the Virginia QES archive (Benhar, Day
and Sick, Rev. Mod. Phys. 80, 189 (2008)). The original measurement of each
spectrum is in [examples/data/c12_inclusive_electron.csv](examples/data/c12_inclusive_electron.csv).
