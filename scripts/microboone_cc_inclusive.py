"""MicroBooNE's inclusive numu CC double-differential cross section on argon (PRL 123, 131801 (2019),
arXiv:1905.09694v3 ancillary files) against a tune through the neutrino observable layer.

The data are in measured (p_mu, cos theta_mu): 42 bins in 9 cosine slices, per argon nucleon, 1e-38 cm^2/GeV, with
the total covariance. A prediction in true kinematics is forward-folded with the published migration matrix S
(S_ij = P(measured in i | generated in j), 42 bins and a true-momentum overflow p > 2.5 GeV): the flux-averaged
bin integrals sigma_j (1e-38 cm^2 per nucleon) give sum_j S_ij sigma_j / (dp dcos)_i in measured bin i, which is
the paper's definition (its eq. 1 divides by an efficiency folded with S). The BNB numu flux is the published
histogram (0.05 GeV bins to 6.8 GeV, normalised). The overflow is integrated as 9 cosine slices x 4 momentum bins
from 2.5 GeV to the flux's end.

usage: memguard ... python -u scripts/microboone_cc_inclusive.py MODE OUT.json [options]
  value     the folded prediction and chi-square at nominal (or --start), per channel, with its cost
  check     plus the energy order doubled and the bin order doubled, compared with the data's errors
  jacobian  the folded Jacobian over --names at nominal (or --start), with the value
No fit: with this covariance the chi-square of G18_10a is lowest at 0.31 x its prediction (Peelle's puzzle, a
19% normalisation mode); see docs/OBSERVABLES.md.
Data files: --data (default data/local/microboone-2019), not distributed with the library.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TUNE = "G18_10a_02_11a"
SOURCE = "arXiv:1905.09694v3 ancillary files (https://arxiv.org/src/1905.09694v3/anc/); PRL 123, 131801 (2019)"
FILES = ("cross_section.txt", "covariance_matrix.txt", "smearing_matrix.txt", "flux.txt")
# Supplemental material Table I: cosine slices and the momentum edges of each (GeV)
LOW, MID, HIGH = [0.0, 0.18, 0.30, 0.45, 0.77, 2.50], [0.0, 0.30, 0.45, 0.77, 2.50], [0.0, 0.30, 0.45, 0.77, 1.28, 2.50]
SLICES = [(-1.0, -0.5, LOW), (-0.5, 0.0, LOW), (0.0, 0.27, LOW), (0.27, 0.45, MID), (0.45, 0.62, MID),
          (0.62, 0.76, MID), (0.76, 0.86, HIGH), (0.86, 0.94, HIGH), (0.94, 1.0, HIGH)]
OVERFLOW_EDGES = [2.5, 3.0, 3.75, 5.0, 6.8]          # true p_mu > 2.5 GeV up to the flux's end, in every slice
PAPER_CHI2 = dict(chi2=103.9, bins=42, generator="GENIE v3.0.6, G18_10a_02_11a")
MAIN = ("QEL-Ma", "RES-Ma", "RES-Mv", "BY-A", "BY-B", "MEC-CC-XSecScale", "Wcut")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(directory):
    d = Path(directory)
    data = np.loadtxt(d / "cross_section.txt")
    covariance = np.loadtxt(d / "covariance_matrix.txt", skiprows=1)
    smearing = np.loadtxt(d / "smearing_matrix.txt", skiprows=1)
    flux = np.loadtxt(d / "flux.txt", delimiter=",", skiprows=1)
    if data.shape != (42,) or covariance.shape != (42, 42) or smearing.shape != (43, 43) or flux.shape[1] != 3:
        raise ValueError("Unexpected shapes in the MicroBooNE files")
    if not np.allclose(covariance, covariance.T, rtol=1e-3, atol=1e-8):
        raise ValueError("The covariance is not symmetric")
    edges = np.concatenate([flux[:, 0], flux[-1:, 1]])
    if not np.allclose(flux[1:, 0], flux[:-1, 1]):
        raise ValueError("The flux bins are not contiguous")
    hashes = {name: sha256(d / name) for name in FILES}
    return dict(data=data, covariance=(covariance + covariance.T) / 2, smearing=smearing, flux_edges=edges,
                flux_counts=flux[:, 2], hashes=hashes)


def _neutrino():
    """The observable layer, imported on first use: the data and folding here need only numpy (the plots)."""
    import jax
    jax.config.update("jax_enable_x64", True)
    from genie_diff_scanner.observables import neutrino
    return neutrino


def bins():
    """The 42 measured-bin shapes as true bins, then the overflow (9 slices x 4 momentum bins)."""
    neutrino = _neutrino()
    return neutrino.Bins(SLICES + [(lo, hi, OVERFLOW_EDGES) for lo, hi, _ in SLICES], "p")


def widths():
    return np.concatenate([np.diff(edges) * (hi - lo) for lo, hi, edges in SLICES])


OVERFLOW = True       # fold the true-momentum overflow (S's 43rd column); --overflow exclude leaves it out


def fold(smearing, true, overflow=None):
    """true: (42 + 36,) or (42 + 36, k) flux-averaged bin integrals -> measured d2sigma/dp dcos (42,) or (42, k).
    The 36 overflow bins (p > 2.5 GeV) are summed into S's overflow column unless ``overflow`` is False."""
    true = np.asarray(true)
    tail = true[42:].sum(axis=0, keepdims=True) * (OVERFLOW if overflow is None else overflow)
    vector = np.concatenate([true[:42], tail], axis=0)
    measured = smearing @ vector
    return measured[:42] / (widths()[:, None] if measured.ndim == 2 else widths())


def chi2(data, covariance, prediction):
    r = prediction - data
    return float(r @ np.linalg.solve(covariance, r))


def observable(loaded, tune=TUNE, *, energy_order, bin_order, panels, threads, bin_threads, accuracy=1e-2, verbose=True):
    neutrino = _neutrino()
    edges, counts = loaded["flux_edges"], loaded["flux_counts"]
    flux = neutrino.Flux.histogram(edges, counts / np.diff(edges))           # per GeV; normalised
    return neutrino.FluxAveragedBins(tune, 14, neutrino.composite("Ar", "nucleon"), bins(), flux, energy_order=energy_order,
                                     bin_order=bin_order, panels=panels, accuracy=accuracy, verbose=verbose,
                                     threads=threads, bin_threads=bin_threads)


def summary_of(loaded, prediction, label):
    folded = fold(loaded["smearing"], prediction.total)
    channels = {k: fold(loaded["smearing"], v).tolist() for k, v in prediction.channels.items()}
    return dict(label=label, folded=folded.tolist(), chi2=chi2(loaded["data"], loaded["covariance"], folded),
                true=prediction.total.tolist(), channels_folded=channels,
                overflow=float(np.sum(prediction.total[42:])), true_total=float(np.sum(prediction.total)))


def seconds(obs):
    return {f"{pdg}:{name}": round(s, 1) for (pdg, name), s in obs.seconds.items()}


def peak_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30


def save(path, result):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(result, indent=1))
    tmp.replace(path)


def header(a, loaded, obs):
    return dict(source=SOURCE, files=loaded["hashes"], tune=a.tune, probe=14, target="Ar40 per nucleon (A = 40)",
                convention="event", accuracy=a.accuracy, generators=list(obs.channels), energy_order=a.energy_order,
                bin_order=a.bin_order, panels=a.panels, breaks=obs.breaks.tolist(), energy_nodes=len(obs._nodes(a.energy_order)[0]),
                threads=a.threads, bin_threads=a.bin_threads, units="1e-38 cm^2/GeV per nucleon (d2sigma/dp dcos)",
                folding="sum_j S_ij sigma_j / (dp dcos)_i; overflow = sum of the 36 overflow bins", overflow=a.overflow,
                paper=PAPER_CHI2,
                data=loaded["data"].tolist(), errors=np.sqrt(np.diag(loaded["covariance"])).tolist(),
                parameters={k: float(v) for k, v in obs.parameters.items() if isinstance(v, (int, float))})


def run_value(a, loaded, obs, result):
    started = time.perf_counter()
    nominal = obs.value(a.start)
    result["value"] = summary_of(loaded, nominal, "nominal" if not a.start else "start")
    result["value"].update(seconds=time.perf_counter() - started, channel_seconds=seconds(obs),
                           chi2_without_overflow=chi2(loaded["data"], loaded["covariance"], fold(loaded["smearing"], nominal.total, False)))
    print(f"value {result['value']['seconds']:.0f} s, chi2 {result['value']['chi2']:.1f}/42 (paper {PAPER_CHI2['chi2']})", flush=True)
    save(a.out, result)
    return nominal


def run_check(a, loaded, obs, result, nominal):
    base = fold(loaded["smearing"], nominal.total)
    errors = np.sqrt(np.diag(loaded["covariance"]))
    for label, kwargs in (("energy", dict(energy_order=2 * a.energy_order)), ("bins", dict(bin_order=2 * a.bin_order))):
        started = time.perf_counter()
        finer = obs.value(a.start, **kwargs)
        folded = fold(loaded["smearing"], finer.total)
        change = folded - base
        result[f"{label}_doubled"] = dict(
            folded=folded.tolist(), true=finer.total.tolist(), chi2=chi2(loaded["data"], loaded["covariance"], folded),
            chi2_without_overflow=chi2(loaded["data"], loaded["covariance"], fold(loaded["smearing"], finer.total, False)),
            largest_change_over_error=float(np.max(np.abs(change) / errors)),
            largest_change_over_largest_bin=float(np.max(np.abs(change)) / np.max(np.abs(base))),
            channels={k: float(np.max(np.abs(fold(loaded["smearing"], finer.channels[k]) - fold(loaded["smearing"], nominal.channels[k])))
                               / np.max(np.abs(base))) for k in finer.channels},
            true_largest_change_over_largest_bin=float(np.max(np.abs(finer.total - nominal.total)) / np.max(np.abs(nominal.total))),
            seconds=time.perf_counter() - started, channel_seconds=seconds(obs))
        r = result[f"{label}_doubled"]
        print(f"{label} doubled: {r['largest_change_over_error']:.3g} of an error, {r['largest_change_over_largest_bin']:.3g} of "
              f"the largest bin, chi2 {r['chi2']:.1f}, {r['seconds']:.0f} s", flush=True)
        save(a.out, result)


def run_jacobian(a, loaded, obs, result, names):
    started = time.perf_counter()
    value, jac = obs.value_and_jacobian(names, a.start)
    folded = fold(loaded["smearing"], jac.total)
    result["value"] = summary_of(loaded, value, "nominal" if not a.start else "start")
    result["value"]["chi2_without_overflow"] = chi2(loaded["data"], loaded["covariance"], fold(loaded["smearing"], value.total, False))
    result["jacobian"] = dict(names=list(names), folded=folded.tolist(), true=jac.total.tolist(), seconds=time.perf_counter() - started,
                              channel_seconds=seconds(obs), value=summary_of(loaded, value, "jacobian point"),
                              channels={k: fold(loaded["smearing"], v).tolist() for k, v in jac.channels.items()})
    L = np.linalg.cholesky(loaded["covariance"])
    whitened = np.linalg.solve(L, folded)
    result["jacobian"]["whitened_column_norms"] = dict(zip(names, np.linalg.norm(whitened, axis=0).tolist()))
    print(f"jacobian over {names}: {result['jacobian']['seconds']:.0f} s; whitened column norms "
          f"{result['jacobian']['whitened_column_norms']}", flush=True)
    save(a.out, result)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("mode", choices=("value", "check", "jacobian"))
    p.add_argument("--tune", default=TUNE)
    p.add_argument("out")
    p.add_argument("--data", default=str(ROOT / "data/local/microboone-2019"))
    p.add_argument("--energy-order", type=int, default=3)
    p.add_argument("--bin-order", type=int, default=2)
    p.add_argument("--panels", type=lambda s: [float(x) for x in s.split(",")], default=None)
    p.add_argument("--accuracy", type=float, default=1e-2)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--bin-threads", type=int, default=12)
    p.add_argument("--names", type=lambda s: tuple(s.split(",")), default=MAIN)
    p.add_argument("--start", type=json.loads, default=None, help='JSON {"name": value} for the start point')
    p.add_argument("--overflow", choices=("include", "exclude"), default="include",
                   help="fold the true p > 2.5 GeV overflow with S's 43rd column (the paper's definition) or leave it out")
    a = p.parse_args()
    global OVERFLOW
    OVERFLOW = a.overflow == "include"
    loaded = load(a.data)
    started = time.perf_counter()
    obs = observable(loaded, a.tune, energy_order=a.energy_order, bin_order=a.bin_order, panels=a.panels, threads=a.threads,
                     bin_threads=a.bin_threads, accuracy=a.accuracy)
    out = Path(a.out)
    result = {}
    result.update(header(a, loaded, obs), build_seconds=time.perf_counter() - started, mode=a.mode)
    names = tuple(k for k in a.names if k in obs.parameters and k in obs.differentiable)
    if a.mode == "jacobian":
        run_jacobian(a, loaded, obs, result, names)
    else:
        nominal = run_value(a, loaded, obs, result)
        if a.mode == "check":
            run_check(a, loaded, obs, result, nominal)
    result["peak_gb"] = peak_gb()
    save(out, result)
    print(f"peak {result['peak_gb']:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
