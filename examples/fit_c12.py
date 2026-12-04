#!/usr/bin/env python3
"""Fit GENIE parameters to the carbon inclusive electron-scattering spectra of arXiv:2009.07228 (figures 6-8).

The same nine C12 settings as genie-xsec-scan's reproduce_c12_ee.py, now with the data and a fit:

    python examples/fit_c12.py                                # all nine spectra, the default parameters
    python examples/fit_c12.py --panel-set fig7 --steps 10
    python examples/fit_c12.py --fit QEL-EM-XSecScale,MEC-EM-XSecScale,RFG-NucRemovalE@Pdg=1000060120
    python examples/fit_c12.py --plot-only                    # redraw from the saved results

The prediction is d2sigma/dOmega dE' of the tune (GEM21_11a_00_000 by default) at every data point, in GENIE's
event convention, with its Jacobian from forward-mode autodiff. chi2 uses the tabulated point errors (no
covariance is published) and no priors. Every accepted step is saved in --outdir; running the same command again
continues from the last one. Needs matplotlib for the plots (pip install -e '.[examples]').
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "c12_inclusive_electron.csv"
C12, ELECTRON = 1000060120, 11
PANEL_SETS = {"fig6": ("fig6",), "fig7": ("fig7",), "fig8": ("fig8",), "all": ("fig6", "fig7", "fig8")}
# The default fit: the overall scale of each channel and the two RES form-factor parameters. Each entry:
# (start, scale of a meaningful step, lower bound, upper bound).
DEFAULT_FIT = {
    "QEL-EM-XSecScale": (1.0, 0.1, 0.0, 3.0),
    "MEC-EM-XSecScale": (1.0, 0.1, 0.0, 3.0),
    "RES-EM-XSecScale": (1.0, 0.1, 0.0, 3.0),
    "DIS-EM-XSecScale": (1.0, 0.1, 0.0, 3.0),
    "RES-Mv": (0.84, 0.084, 0.5, 1.5),
    "RES-Omega": (1.05, 0.105, 0.5, 2.0),
}
CHANNELS = {"QEL-EM": ("QE", "#2c7bb6"), "MEC-EM": ("MEC", "#a76cb1"), "RES-EM": ("RES", "#df8b20"), "DIS-EM": ("DIS", "#439c6d")}


def load_data(panel_set, omega_min):
    """The points of the chosen figures; ``used`` marks those at omega >= omega_min, which enter the fit."""
    with DATA.open() as stream:
        rows = [r for r in csv.DictReader(line for line in stream if not line.startswith("#"))
                if r["figure"] in PANEL_SETS[panel_set]]
    data = {key: np.array([r[key] for r in rows], float) for key in ("E_GeV", "theta_deg", "omega_GeV", "xsec_nb_sr_GeV", "error_nb_sr_GeV")}
    data["panel"] = np.array([r["panel"] for r in rows])
    data["citation"] = np.array([r["citation"] for r in rows])
    data["used"] = data["omega_GeV"] >= omega_min
    return data


def subset(data):
    return {key: value[data["used"]] for key, value in data.items()}


class Spectra:
    """One PointSpectrum per spectrum, each at the coarsest fold accuracy of ``accuracies`` that covers it, with
    the interface of a single PointSpectrum (value, value_and_jacobian, parameters, differentiable)."""

    def __init__(self, tune, data, convention, accuracies):
        import jax
        jax.config.update("jax_enable_x64", True)
        from genie_diff_scanner.observables import lepton
        self.parts, self.accuracy = [], {}
        for panel in dict.fromkeys(data["panel"]):
            index = np.flatnonzero(data["panel"] == panel)
            points = lepton.Points.from_energy_transfer(data["E_GeV"][index], data["theta_deg"][index], data["omega_GeV"][index])
            for accuracy in accuracies:
                spectrum = lepton.PointSpectrum(tune, ELECTRON, lepton.Target.nucleus(C12), points,
                                                convention=convention, accuracy=accuracy)
                try:
                    spectrum.value()
                except FloatingPointError as error:
                    if accuracy == accuracies[-1]:
                        raise
                    print(f"  {panel}: accuracy {accuracy:g} does not cover it ({str(error).split('.')[0]}); "
                          f"trying the next", flush=True)
                    continue
                self.parts.append((index, spectrum))
                self.accuracy[panel] = accuracy
                break
        self.size = len(data["panel"])
        self.parameters = self.parts[0][1].parameters
        self.differentiable = self.parts[0][1].differentiable

    def value(self, parameters=None):
        total, channels = np.zeros(self.size), {}
        for index, spectrum in self.parts:
            part = spectrum.value(parameters)
            total[index] = part.total
            for name, values in part.channels.items():
                channels.setdefault(name, np.zeros(self.size))[index] = values
        return _Prediction(total, channels)

    def value_and_jacobian(self, names, parameters=None, together=True):
        total, channels, jacobian = np.zeros(self.size), {}, np.zeros((self.size, len(names)))
        for index, spectrum in self.parts:
            part, derivative = spectrum.value_and_jacobian(names, parameters, together=together)
            total[index], jacobian[index] = part.total, derivative.total
            for name, values in part.channels.items():
                channels.setdefault(name, np.zeros(self.size))[index] = values
        return _Prediction(total, channels), _Jacobian(names, jacobian)


class _Prediction:
    def __init__(self, total, channels):
        self.total, self.channels = total, channels


class _Jacobian:
    def __init__(self, names, total):
        self.names, self.total = names, total


def build(args, data):
    accuracies = (args.accuracy,) if args.accuracy else (1e-2, 1e-3)
    return Spectra(args.tune, data, args.convention, accuracies)


def fit_settings(args, spectrum):
    names = tuple(args.fit.split(",")) if args.fit else tuple(DEFAULT_FIT)
    start, scale, low, high = [], [], [], []
    for name in names:
        if name not in spectrum.parameters:
            raise SystemExit(f"{name} is not a parameter of {args.tune} on C12; see genie-diff-scan --list-parameters")
        if name not in spectrum.differentiable:
            raise SystemExit(f"{name} has no declared derivative")
        nominal = spectrum.parameters[name]
        s0, sc, lo, hi = DEFAULT_FIT.get(name, (nominal, 0.1 * abs(nominal) or 0.1, -np.inf, np.inf))
        start.append(nominal), scale.append(sc), low.append(lo), high.append(hi)
    return names, *(np.array(v, float) for v in (start, scale, low, high))


def run_fit(args):
    from genie_diff_scanner.fit import fit_quality, levenberg_marquardt

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    everything = load_data(args.panel_set, args.omega_min)
    data = subset(everything)
    y, sigma = data["xsec_nb_sr_GeV"], data["error_nb_sr_GeV"]
    print(f"{len(y)} points in {len(set(data['panel']))} spectra ({int((~everything['used']).sum())} below "
          f"omega = {args.omega_min} GeV left out); building {args.tune} on C12 ...", flush=True)
    started = time.perf_counter()
    spectrum = build(args, data)
    built = time.perf_counter() - started
    names, nominal, scales, lower, upper = fit_settings(args, spectrum)
    print(f"built in {built:.1f} s; fitting {', '.join(names)}", flush=True)

    history_file = out / "history.json"
    history = json.loads(history_file.read_text()) if history_file.exists() else []
    if history and history[0]["names"] != list(names):
        raise SystemExit(f"{out} holds a fit of other parameters; choose another --outdir")
    x0 = np.array(history[-1]["x"]) if history else nominal.copy()
    if history:
        print(f"continuing from step {history[-1]['step']} (chi2 {history[-1]['chi2']:.2f})", flush=True)

    calls = {"value": [], "value_and_jacobian": []}

    def parameters(x):
        return dict(zip(names, map(float, x)))

    def value(x):
        t = time.perf_counter()
        prediction = spectrum.value(parameters(x))
        calls["value"].append(time.perf_counter() - t)
        return (prediction.total - y) / sigma

    def value_and_jacobian(x):
        t = time.perf_counter()
        prediction, jacobian = spectrum.value_and_jacobian(names, parameters(x), together=True)
        calls["value_and_jacobian"].append(time.perf_counter() - t)
        return (prediction.total - y) / sigma, jacobian.total / sigma[:, None]

    def log(message):
        print(f"[{time.perf_counter() - started:7.1f} s] {message}", flush=True)

    offset = history[-1]["step"] if history else 0

    def save(step):
        if history and step["step"] == 0:
            return                                    # the start of a continued fit is the last saved step
        history.append(dict(names=list(names), step=offset + step["step"], chi2=step["chi2"], x=step["x"]))
        history_file.write_text(json.dumps(history, indent=1) + "\n")

    result = levenberg_marquardt(value, value_and_jacobian, x0, names=names, scales=scales, lower=lower, upper=upper,
                                 max_steps=args.steps, damping=1.0, log=log, callback=save)

    # predictions at the start (nominal) and at the fit, with their channels, for the plots
    start = spectrum.value(parameters(nominal))
    best = spectrum.value(parameters(result.x))
    np.savez(out / "predictions.npz", nominal_total=start.total, fit_total=best.total,
             **{f"nominal_{k}": v for k, v in start.channels.items()}, **{f"fit_{k}": v for k, v in best.channels.items()})
    quality_fit = fit_quality(result.residuals, result.jacobian, data["panel"], at_bound=result.at_bound)
    quality_nominal = fit_quality((start.total - y) / sigma, np.zeros((len(y), 0)), data["panel"])
    summary = dict(
        tune=args.tune, target=C12, convention=args.convention, accuracy=spectrum.accuracy, panel_set=args.panel_set,
        omega_min_GeV=args.omega_min, points=int(len(y)), points_left_out=int((~everything["used"]).sum()), parameters={n: dict(nominal=float(a), fit=float(b), error=float(e), at_bound=bool(k))
                                        for n, a, b, e, k in zip(names, nominal, result.x, result.errors, result.at_bound)},
        correlation=_correlation(result.covariance).tolist(),
        chi2=dict(nominal=quality_nominal, fit=quality_fit), converged=bool(result.converged), stop=result.message,
        steps=history[-1]["step"] if history else 0,
        seconds=dict(build=built, median_value=_median(calls["value"]), median_value_and_jacobian=_median(calls["value_and_jacobian"]),
                     total=time.perf_counter() - started),
        errors_note="one sigma from the curvature of chi2, not rescaled by chi2/nu; tabulated point errors, no priors",
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"chi2 {quality_nominal['total']['chi2']:.1f} -> {result.chi2:.1f} ({result.message}); results in {out}", flush=True)
    return everything, summary


def _median(values):
    return float(np.median(values)) if values else None


def _correlation(covariance):
    d = np.sqrt(np.clip(np.diag(covariance), 0, None))
    with np.errstate(invalid="ignore", divide="ignore"):
        c = covariance / np.outer(d, d)
    return np.nan_to_num(c)


# ---------------------------------------------------------------- plots

def plot(args, data, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(args.outdir)
    saved = np.load(out / "predictions.npz")
    figures = Path(args.figures or out)
    figures.mkdir(parents=True, exist_ok=True)
    panels = list(dict.fromkeys(data["panel"]))
    ncol = 3
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 3.5 * nrow + 1.2), layout="constrained", squeeze=False)
    to_ub = 1e-3
    used = subset(data)
    for ax, panel in zip(axes.flat, panels):
        every = data["panel"] == panel
        for keep, style in ((data["used"], dict(mfc="#222222", label="data")),
                            (~data["used"], dict(mfc="white", label=f"not fitted (ω < {summary['omega_min_GeV'] * 1e3:g} MeV)"))):
            k = every & keep
            ax.errorbar(data["omega_GeV"][k], data["xsec_nb_sr_GeV"][k] * to_ub, yerr=data["error_nb_sr_GeV"][k] * to_ub,
                        fmt="o", ms=2.8, lw=.8, color="#222222", zorder=4, **style)
        m = used["panel"] == panel
        x = used["omega_GeV"][m]
        order = np.argsort(x)
        e, theta = used["E_GeV"][m][0], used["theta_deg"][m][0]
        ax.plot(x[order], saved["nominal_total"][m][order] * to_ub, "--", color="#888888", lw=1.3, label=f"{args.tune} nominal")
        for key, (label, color) in CHANNELS.items():
            if f"fit_{key}" in saved:
                ax.plot(x[order], saved[f"fit_{key}"][m][order] * to_ub, color=color, lw=1, label=f"fit: {label}")
        ax.plot(x[order], saved["fit_total"][m][order] * to_ub, color="#172c44", lw=2, label="fit: total")
        ax.set_title(f"C12, E = {e:g} GeV, θ = {theta:g}°  ({used['citation'][m][0]})", fontsize=9)
        ax.set_xlabel("ω [GeV]")
        ax.set_ylabel("d²σ/dΩdE' [μb/(sr GeV)]")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
        ax.grid(alpha=.15)
        q, q0 = summary["chi2"]["fit"]["groups"][panel], summary["chi2"]["nominal"]["groups"][panel]
        ratio = f"{q['chi2_per_nu']:.2f}" if q["chi2_per_nu"] is not None else "undefined"
        ax.text(.97, .96, f"fit: χ²/ν_eff = {q['chi2']:.1f}/{q['nu_eff']:.1f} = {ratio}\n"
                          f"nominal: χ²/N = {q0['chi2']:.1f}/{q0['points']} = {q0['chi2'] / q0['points']:.2f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
                bbox=dict(boxstyle="round,pad=.3", facecolor="white", edgecolor="#aaaaaa", alpha=.95))
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    g, g0 = summary["chi2"]["fit"]["total"], summary["chi2"]["nominal"]["total"]
    handles = {label: handle for ax in axes.flat for handle, label in zip(*ax.get_legend_handles_labels())}
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncol=8, fontsize=8)
    fig.suptitle(f"{args.tune} on C12, {summary['convention']} convention: joint χ²/ν = {g['chi2']:.1f}/{g['nu_eff']:.0f} "
                 f"= {g['chi2'] / g['nu_eff']:.2f} after the fit, χ² = {g0['chi2']:.1f} at nominal ({g0['points']} points, "
                 f"{len(summary['parameters'])} parameters)\n"
                 "ν_eff of a panel: its points minus its share of the parameters (local-linear leverage of the whitened Jacobian); "
                 "tabulated point errors, no covariance, no priors", fontsize=9)
    path = figures / f"c12_fit_{summary["panel_set"]}_spectra.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)

    history = json.loads((out / "history.json").read_text())
    names = list(summary["parameters"])
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    left.plot([h["step"] for h in history], [h["chi2"] for h in history], "o-", color="#172c44")
    left.set(xlabel="accepted step", ylabel="χ²", yscale="log", title="Levenberg-Marquardt")
    left.grid(alpha=.2)
    p = summary["parameters"]
    yy = np.arange(len(names))[::-1]
    shift = np.array([(p[n]["fit"] - p[n]["nominal"]) / p[n]["nominal"] for n in names])
    err = np.array([p[n]["error"] / p[n]["nominal"] for n in names])
    right.errorbar(shift, yy, xerr=err, fmt="o", color="#172c44", capsize=3)
    right.axvline(0, color="#888888", lw=1)
    right.set_yticks(yy, [f"{n} = {p[n]['fit']:.4g} ± {p[n]['error']:.2g}" + (" (bound)" if p[n]["at_bound"] else "") for n in names],
                     fontsize=8)
    right.set(xlabel="(fit - nominal) / nominal", title="parameters, one-sigma curvature errors")
    right.grid(alpha=.2)
    path2 = figures / f"c12_fit_{summary["panel_set"]}_parameters.png"
    fig.savefig(path2, dpi=130)
    plt.close(fig)
    print(f"plots: {path}, {path2}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--panel-set", choices=sorted(PANEL_SETS), default="all", help="which figure's spectra (default all nine)")
    p.add_argument("--tune", default="GEM21_11a_00_000")
    p.add_argument("--fit", help="comma-separated parameters to fit (default: " + ",".join(DEFAULT_FIT) + ")")
    p.add_argument("--convention", choices=["event", "raw"], default="event")
    p.add_argument("--accuracy", type=float,
                   help="fold accuracy for every spectrum (default: 1e-2 where that rule covers the spectrum, else 1e-3)")
    p.add_argument("--steps", type=int, default=8, help="most accepted steps in this run (each takes 6 to 9 minutes for all nine spectra)")
    p.add_argument("--omega-min", type=float, default=0.02,
                   help="leave out points below this energy transfer in GeV (default 0.02: nuclear excitations and the "
                        "elastic radiative tail, which the inclusive models do not describe)")
    p.add_argument("--outdir", default="out/fit_c12")
    p.add_argument("--figures", help="where to put the plots (default --outdir)")
    p.add_argument("--plot-only", action="store_true", help="redraw the plots from --outdir")
    args = p.parse_args(argv)
    if args.plot_only:
        summary = json.loads((Path(args.outdir) / "summary.json").read_text())
        data = load_data(summary["panel_set"], summary["omega_min_GeV"])
    else:
        data, summary = run_fit(args)
    plot(args, data, summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
