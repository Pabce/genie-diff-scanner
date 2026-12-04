# Python interface

Everything is double precision: enable JAX's 64-bit mode before building
anything.

```python
import jax
jax.config.update("jax_enable_x64", True)
```

Parameters are named by their GENIE XML keys (`QEL-Ma`, `RES-Mv`, `Wcut`,
`MEC-EM-XSecScale`, ...). A key that the channels of a tune resolve to the same
value is one parameter. Any parameter you do not set stays at the tune's
nominal value. [PARAMETERS.md](PARAMETERS.md) lists every parameter of each
supported tune. For a given probe and target, run
`genie-diff-scan --tune T --probe P --target A --list-parameters`, or read
`model.parameters` and `model.differentiable` below.

## Whole tunes: `genie_diff_scanner.tunes`

```python
from genie_diff_scanner.tunes import build_tune

model = build_tune("G18_10a_02_11a", 14, 1000060120)        # numu on carbon, the tune's Default list
model.channels                                               # {'QEL-CC': Channel, 'MEC-CC': ..., ...}
model.parameters                                             # {'QEL-Ma': ..., ...} nominal values
model.differentiable                                         # names with a defined derivative

E = [0.5, 1.0, 2.0, 5.0]                                     # GeV
model.total(energies=E)                                      # GeV^-2 per nucleus, shape (4,)
model.components({"QEL-Ma": 1.1}, energies=E)                # {channel: (4,)}
model.jacobian(("QEL-Ma", "RES-Ma"), energies=E)             # (4, 2)
model.jvp({"QEL-Ma": 1.0, "RES-Ma": 0.5}, energies=E)        # directional derivative
```

- `build_tune(tune, probe, target, generators=None, accuracy=1e-3, strict=True)`.
  `generators` selects channels, e.g. `("QEL-CC", "RES-CC")` or
  `resolve_tune(tune).generators("EM")`. With `strict=False` a channel the
  library cannot build is listed in `model.unsupported` and left out of the
  total. With `strict=True` it raises `Unsupported`.
- Units: cross sections are in natural units, GeV⁻² per target (per nucleus, or
  per nucleon for a free nucleon). 1 GeV⁻² = 0.3893794 mb, and
  `genie_diff_scanner.models.tensor_em.GEV2_TO_NB` converts to nb.
- A parameter that a channel depends on but defines no derivative for raises an
  error when you differentiate. It is never treated as constant.

### Lepton spectra

```python
model = build_tune("GEM21_11a_00_000", 11, 1000060120)
d2 = model.spectrum(energy=1.299, eprime=[0.9, 1.0], cosine=[0.7934, 0.7934])  # {channel: d2sigma/dE' dcos, GeV^-3}
model.spectrum_jvp({"RES-Mv": 1.0}, energy=1.299, eprime=[0.9, 1.0], cosine=[0.7934, 0.7934])
model.spectrum_bins(energy=1.299, eprime_edges=[0.8, 0.9, 1.0], cosine_edges=[0.75, 0.8])  # integrals, GeV^-2
```

`convention="event"` (default) is the lepton spectrum of GENIE's events, at the
rate of its spline. `convention="raw"` is the plain average over nuclear
states, which differs only for RES and DIS on a nucleus (and Nieves QE bins).
[OBSERVABLES.md](OBSERVABLES.md) explains the difference, and
[SPECTRA.md](SPECTRA.md) says which channel provides a point density and which
provides bins.

## Predictions at data points: `genie_diff_scanner.observables.lepton`

The layer to use for fitting electron-scattering data.

```python
from genie_diff_scanner.observables import lepton

points = lepton.Points.from_energy_transfer(E_GeV, theta_deg, omega_GeV)   # arrays of one length
spectrum = lepton.PointSpectrum("GEM21_11a_00_000", 11, lepton.Target.nucleus(1000060120), points,
                                convention="event", accuracy=1e-2)
prediction = spectrum.value({"RES-Mv": 0.9})       # .total (N,), .channels {name: (N,)}; nb/(sr GeV)
prediction, jacobian = spectrum.value_and_jacobian(("RES-Mv", "QEL-EM-XSecScale"), together=True)
jacobian.total                                     # (N, 2); jacobian.channels per channel
```

- The result is d²σ/dΩdE' in nb/(sr GeV) per unit of the target.
  `Target.nucleus(pdg)` is per nucleus, `Target.per_nucleon(pdg)` per nucleon,
  and `Target(nuclei, per, unit)` covers mixtures.
- Points are grouped by beam energy, and each group is one call per channel.
  The first call compiles; later calls with new parameter values do not.
- `accuracy=1e-2` is the fast fold rule that the fits use. Where a nucleon
  reaches more W panels than that rule holds (RES above about 2 GeV), the
  prediction raises `FloatingPointError` rather than returning NaN, and you
  should use `1e-3` for those points. `examples/fit_c12.py` makes this choice
  per spectrum.
- `together=True` differentiates all requested parameters of a channel in one
  forward pass. It is faster and uses more memory. A parameter that scales a
  whole channel (`QEL-EM-XSecScale`, ...) costs no pass.

## Neutrino bins and fluxes: `genie_diff_scanner.observables.neutrino`

```python
from genie_diff_scanner.observables import neutrino

target = neutrino.composite("CH", per="nucleon")
bins = neutrino.Bins([(0.8, 0.9, [0.2, 0.4, 0.6, 1.0]), (0.9, 1.0, [0.2, 0.5, 1.0, 2.0])], variable="p")
flux = neutrino.Flux.histogram(edges, contents)                        # normalised: a flux-averaged cross section
observable = neutrino.FluxAveragedBins("G18_10a_02_11a", 14, target, bins, flux)
observable.value().total                                               # 1e-38 cm^2 per nucleon per bin
observable.value_and_jacobian(("QEL-Ma", ("flux", 3)))                 # tune parameters and flux heights
observable.quadrature_check()
```

See [OBSERVABLES.md](OBSERVABLES.md) for the target, flux and bin
conventions, and for the MicroBooNE comparison built on them.

## Fitting: `genie_diff_scanner.fit`

```python
from genie_diff_scanner.fit import levenberg_marquardt, fit_quality

names = ("QEL-EM-XSecScale", "RES-Mv")
value = lambda x: (spectrum.value(dict(zip(names, x))).total - data) / error
def value_and_jacobian(x):
    p, j = spectrum.value_and_jacobian(names, dict(zip(names, x)), together=True)
    return (p.total - data) / error, j.total / error[:, None]

result = levenberg_marquardt(value, value_and_jacobian, x0=[1.0, 0.84], names=names, scales=[0.1, 0.084],
                             lower=[0, 0.5], upper=[3, 1.5])
result.x, result.errors, result.chi2, result.converged
fit_quality(result.residuals, result.jacobian, groups=spectrum_label)   # chi2 and effective dof per spectrum
```

`levenberg_marquardt` works with box bounds. It takes its steps in the
coordinates (x - x0)/scales, and a `callback` lets you save every accepted
step. `fit_quality` charges each group of points with its share of the
parameters (nu_eff, from the leverage of the whitened Jacobian), so the
per-spectrum chi2/nu_eff of a joint fit add up correctly.
[examples/fit_c12.py](../examples/fit_c12.py) is a complete fit.

## Memory and speed

- Run heavy jobs through `scripts/memguard.py`
  (`python scripts/memguard.py --limit-gb 8 -- python my_fit.py`). It stops the
  job when memory passes the limit and reports the peak.
- Differentiate one channel and a few parameters at a time.
  `PointSpectrum.value_and_jacobian` already goes channel by channel. Reverse
  mode (`jax.grad`) through a nuclear fold does not fit in memory.
- Keep compiled programs between runs with a persistent cache:
  `export JAX_COMPILATION_CACHE_DIR=$HOME/.cache/genie-diff-scanner-jax` and
  `JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0`.

## Lower-level modules

`genie_diff_scanner.models`, `genie_diff_scanner.core` and the `genie_diff_scanner.observables.*_c12`
modules hold the individual model implementations and the C12 fit paths that
came before the tune interface. They are documented in [dev/](dev/README.md)
and used by the development scripts. New work should go through
`genie_diff_scanner.tunes` and `genie_diff_scanner.observables.lepton`/`neutrino`.
