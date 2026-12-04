#!/usr/bin/env python3
"""Fit GEM21_11a_00_000 (G21's electron tune) to the Hall C E94-110 inclusive e-p data in the resonance region.

    python scripts/memguard.py --limit-gb 4 -- python examples/fit_hydrogen.py
    python examples/fit_hydrogen.py --fit RES-EM-XSecScale,RES-Mv --outdir out/fit_hydrogen_2
    python examples/fit_hydrogen.py --plot-only

The data (1273 points in 32 spectra, E = 1.15-5.5 GeV, Q2 = 0.3-4.6 GeV2, W = 1.1-1.96 GeV; Liang et al.,
arXiv:nucl-ex/0410027) are a file of the Hall C resonance-data archive, which the script checks against its SHA-256:

    curl --create-dirs -o out/data/cs_94_sys.dat https://hallcweb.jlab.org/resdata/database/cs_94_sys.dat

Columns: E, E', theta, Q2, W2, nu, epsilon, flux, x, sigma, dsigma, with sigma = d2sigma/dOmega dE' in
nb/(sr GeV) per proton, radiatively corrected. chi2 uses the tabulated point errors as independent (no covariance
or normalisation uncertainty is given) and no priors. Every accepted step is saved in --outdir; running the same
command again continues from the last one. Needs matplotlib for the plots (pip install -e '.[examples]').
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
URL = "https://hallcweb.jlab.org/resdata/database/cs_94_sys.dat"
SHA256 = "c9185e5ccbb34cc8b4bc32fa60c8f618f4495991a1c1f3a4c01c806b11fd53ed"
PROTON, ELECTRON = 1000010010, 11
# The default fit: the RES and DIS scales, the scale of the non-resonant background below Wcut, and the two RES
# form-factor parameters. Wcut is not fitted: RES stops at W = Wcut, so at fixed kinematics its derivative is zero
# almost everywhere. Each entry: (scale of a meaningful step, lower bound, upper bound); the start is the nominal.
DEFAULT_FIT = {
    "RES-EM-XSecScale": (0.1, 0.0, 3.0),
    "RES-Mv": (0.084, 0.5, 1.5),
    "RES-Omega": (0.105, 0.3, 3.0),
    "DIS-EM-XSecScale": (0.1, 0.0, 3.0),
    "NRB-EM-XSecScale": (0.1, 0.0, 5.0),
}
CHANNELS = {"RES-EM": ("RES", "#df8b20"), "DIS-EM": ("DIS", "#439c6d")}


def data_file(path):
    """The data file, checked against its SHA-256."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path} is missing; download it with\n\n    curl --create-dirs -o {path} {URL}\n\n"
                         "or pass --data FILE")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"{path} has SHA-256 {digest}, not {SHA256}")
    return path


def load(path):
    d = np.loadtxt(data_file(path))
    data = dict(E=d[:, 0], Eprime=d[:, 1], theta=d[:, 2], Q2=d[:, 3], W=np.sqrt(d[:, 4]), omega=d[:, 5],
                sigma=d[:, 9], error=d[:, 10])
    data["panel"] = np.array([f"E{e:.3f}_th{t:.2f}" for e, t in zip(data["E"], data["theta"])])
    return data


def run(args):
    import jax
    jax.config.update("jax_enable_x64", True)
    from genie_diff_scanner.fit import fit_quality, levenberg_marquardt
    from genie_diff_scanner.observables import lepton

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    data = load(args.data)
    y, sigma = data["sigma"], data["error"]
    started = time.perf_counter()
    points = lepton.Points.from_energy_transfer(data["E"], data["theta"], data["omega"])
    # elastic e-p is a delta function at W = M (no point density); every point here has W >= 1.1 GeV
    spectrum = lepton.PointSpectrum(args.tune, ELECTRON, lepton.Target.nucleus(PROTON), points,
                                    generators=("RES-EM", "DIS-EM"))
    names = tuple(args.fit.split(",")) if args.fit else tuple(DEFAULT_FIT)
    for name in names:
        if name not in spectrum.differentiable:
            raise SystemExit(f"{name} is not a differentiable parameter of {args.tune} on hydrogen; "
                             f"see genie-diff-scan --tune {args.tune} --probe 11 --target {PROTON} --list-parameters")
    nominal = np.array([spectrum.parameters[k] for k in names], float)
    scales, lower, upper = (np.array(v, float) for v in zip(*(
        DEFAULT_FIT.get(k, (0.1 * abs(v) or 0.1, -np.inf, np.inf)) for k, v in zip(names, nominal))))
    built = time.perf_counter() - started
    print(f"{len(y)} points, {len(set(data['panel']))} spectra; {args.tune} on p built in {built:.1f} s; "
          f"fitting {', '.join(names)}", flush=True)

    history_file = out / "history.json"
    history = json.loads(history_file.read_text()) if history_file.exists() else []
    if history and history[0]["names"] != list(names):
        raise SystemExit(f"{out} holds a fit of other parameters; choose another --outdir")
    x0 = np.array(history[-1]["x"]) if history else nominal.copy()
    offset = history[-1]["step"] if history else 0
    calls = {"value": [], "value_and_jacobian": []}

    def parameters(x):
        return dict(zip(names, map(float, x)))

    def value(x):
        t = time.perf_counter()
        r = (spectrum.value(parameters(x)).total - y) / sigma
        calls["value"].append(time.perf_counter() - t)
        return r

    def value_and_jacobian(x):
        t = time.perf_counter()
        p, j = spectrum.value_and_jacobian(names, parameters(x), together=True)
        calls["value_and_jacobian"].append(time.perf_counter() - t)
        return (p.total - y) / sigma, j.total / sigma[:, None]

    def log(message):
        print(f"[{time.perf_counter() - started:7.1f} s] {message}", flush=True)

    def save(step):
        if history and step["step"] == 0:
            return
        history.append(dict(names=list(names), step=offset + step["step"], chi2=step["chi2"], x=step["x"],
                            seconds=time.perf_counter() - started))
        history_file.write_text(json.dumps(history, indent=1) + "\n")

    fit_started = time.perf_counter()
    result = levenberg_marquardt(value, value_and_jacobian, x0, names=names, scales=scales, lower=lower, upper=upper,
                                 max_steps=args.steps, damping=1.0, log=log, callback=save)
    fit_seconds = time.perf_counter() - fit_started
    start, best = spectrum.value(parameters(nominal)), spectrum.value(parameters(result.x))
    np.savez(out / "predictions.npz", nominal_total=start.total, fit_total=best.total,
             **{f"nominal_{k}": v for k, v in start.channels.items()}, **{f"fit_{k}": v for k, v in best.channels.items()})
    d = np.sqrt(np.clip(np.diag(result.covariance), 0, None))
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.nan_to_num(result.covariance / np.outer(d, d))
    summary = dict(
        tune=args.tune, target=PROTON, data=URL, data_sha256=SHA256, points=int(len(y)),
        parameters={n: dict(nominal=float(a), fit=float(b), error=float(e), at_bound=bool(k))
                    for n, a, b, e, k in zip(names, nominal, result.x, result.errors, result.at_bound)},
        correlation=corr.tolist(),
        chi2=dict(nominal=fit_quality((start.total - y) / sigma, np.zeros((len(y), 0)), data["panel"]),
                  fit=fit_quality(result.residuals, result.jacobian, data["panel"], at_bound=result.at_bound)),
        converged=bool(result.converged), stop=result.message, steps=history[-1]["step"] if history else 0,
        seconds=dict(build=built, fit=fit_seconds, total=time.perf_counter() - started,
                     value_calls=len(calls["value"]), value_and_jacobian_calls=len(calls["value_and_jacobian"]),
                     median_value=float(np.median(calls["value"])) if calls["value"] else None,
                     first_value_and_jacobian=calls["value_and_jacobian"][0] if calls["value_and_jacobian"] else None,
                     median_value_and_jacobian=float(np.median(calls["value_and_jacobian"])) if calls["value_and_jacobian"] else None),
        errors_note="one sigma from the curvature of chi2, not rescaled by chi2/nu; tabulated point errors, no priors",
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"chi2 {summary['chi2']['nominal']['total']['chi2']:.1f} -> {result.chi2:.1f} ({result.message}) "
          f"in {fit_seconds:.1f} s of fitting; total {summary['seconds']['total']:.1f} s", flush=True)
    return data, summary


def plot(args, data, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(args.outdir)
    saved = np.load(out / "predictions.npz")
    figures = Path(args.figures or out)
    figures.mkdir(parents=True, exist_ok=True)
    panels = sorted(dict.fromkeys(data["panel"]), key=lambda p: (float(p[1:6]), float(p.split("_th")[1])))
    ncol = 6
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, 2.7 * nrow + 1.3), layout="constrained", squeeze=False)
    to_ub = 1e-3
    for ax, panel in zip(axes.flat, panels):
        m = data["panel"] == panel
        o = np.argsort(data["W"][m])
        W = data["W"][m][o]
        ax.errorbar(W, data["sigma"][m][o] * to_ub, yerr=data["error"][m][o] * to_ub, fmt="o", ms=2, lw=.7,
                    color="#222222", zorder=4, label="E94-110 data")
        ax.plot(W, saved["nominal_total"][m][o] * to_ub, "--", color="#888888", lw=1.2, label=f"{summary['tune']} nominal")
        for key, (label, color) in CHANNELS.items():
            if f"fit_{key}" in saved and np.any(saved[f"fit_{key}"][m]):
                ax.plot(W, saved[f"fit_{key}"][m][o] * to_ub, color=color, lw=.9, label=f"fit: {label}")
        ax.plot(W, saved["fit_total"][m][o] * to_ub, color="#172c44", lw=1.6, label="fit: total")
        q2 = np.median(data["Q2"][m])
        ax.set_title(f"E = {data['E'][m][0]:g} GeV, θ = {data['theta'][m][0]:g}°, Q² ≈ {q2:.2f}", fontsize=8)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.35)
        ax.tick_params(labelsize=7)
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax.grid(alpha=.15)
        q, q0 = summary["chi2"]["fit"]["groups"][panel], summary["chi2"]["nominal"]["groups"][panel]
        ratio = f"{q['chi2_per_nu']:.2f}" if q["chi2_per_nu"] is not None else "undefined"
        ax.text(.97, .96, f"fit: χ²/ν_eff = {q['chi2']:.0f}/{q['nu_eff']:.1f} = {ratio}\n"
                          f"nominal: χ²/N = {q0['chi2']:.0f}/{q0['points']} = {q0['chi2'] / q0['points']:.1f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=6.3,
                bbox=dict(boxstyle="round,pad=.25", facecolor="white", edgecolor="#aaaaaa", alpha=.95))
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("W [GeV]", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("d²σ/dΩdE' [μb/(sr GeV)]", fontsize=8)
    g, g0 = summary["chi2"]["fit"]["total"], summary["chi2"]["nominal"]["total"]
    handles = {label: h for ax in axes.flat for h, label in zip(*ax.get_legend_handles_labels())}
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncol=6, fontsize=8)
    fig.suptitle(f"{summary['tune']} on hydrogen vs Hall C E94-110 ({g0['points']} points, {len(summary['parameters'])} "
                 f"parameters): joint χ²/ν = {g['chi2']:.0f}/{g['nu_eff']:.0f} = {g['chi2'] / g['nu_eff']:.2f} after the fit, "
                 f"χ² = {g0['chi2']:.0f} at nominal\n"
                 "ν_eff of a panel: its points minus its share of the parameters (local-linear leverage of the whitened "
                 "Jacobian); tabulated point errors, no covariance, no priors", fontsize=9)
    path = figures / "hydrogen_fit_spectra.png"
    fig.savefig(path, dpi=100)
    plt.close(fig)

    history = json.loads((out / "history.json").read_text())
    names = list(summary["parameters"])
    p = summary["parameters"]
    fig, (left, mid, right) = plt.subplots(1, 3, figsize=(16, 4.2), layout="constrained",
                                           gridspec_kw=dict(width_ratios=[1, 1.3, 1]))
    left.plot([h["seconds"] for h in history], [h["chi2"] for h in history], "o-", color="#172c44")
    for h in history:
        left.annotate(str(h["step"]), (h["seconds"], h["chi2"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    left.set(xlabel="wall-clock time since start [s]", ylabel="χ²", yscale="log",
             title=f"Levenberg–Marquardt, {summary['steps']} steps in {summary['seconds']['fit']:.1f} s")
    left.grid(alpha=.2)
    yy = np.arange(len(names))[::-1]
    shift = np.array([(p[n]["fit"] - p[n]["nominal"]) / p[n]["nominal"] for n in names])
    err = np.array([p[n]["error"] / p[n]["nominal"] for n in names])
    mid.errorbar(shift, yy, xerr=err, fmt="o", color="#172c44", capsize=3)
    mid.axvline(0, color="#888888", lw=1)
    mid.set_yticks(yy, [f"{n}: {p[n]['nominal']:.4g} → {p[n]['fit']:.4g} ± {p[n]['error']:.2g}"
                        + (" (bound)" if p[n]["at_bound"] else "") for n in names], fontsize=8)
    mid.set(xlabel="(fit − nominal) / nominal", title="parameters, one-sigma curvature errors")
    mid.grid(alpha=.2)
    c = np.array(summary["correlation"])
    im = right.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
    short = [n.replace("-XSecScale", " scale") for n in names]
    right.set_xticks(range(len(names)), short, rotation=40, ha="right", fontsize=8)
    right.set_yticks(range(len(names)), short, fontsize=8)
    for i in range(len(names)):
        for j in range(len(names)):
            right.text(j, i, f"{c[i, j]:+.2f}", ha="center", va="center", fontsize=7)
    right.set_title("correlations")
    fig.colorbar(im, ax=right, shrink=.8)
    path2 = figures / "hydrogen_fit_parameters.png"
    fig.savefig(path2, dpi=120)
    plt.close(fig)
    print(f"plots: {path}, {path2}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--tune", default="GEM21_11a_00_000")
    p.add_argument("--fit", help="comma-separated parameters to fit (default: " + ",".join(DEFAULT_FIT) + ")")
    p.add_argument("--steps", type=int, default=20, help="most accepted Levenberg-Marquardt steps in this run")
    p.add_argument("--data", default=str(ROOT / "out" / "data" / "cs_94_sys.dat"),
                   help="the data file (default out/data/cs_94_sys.dat)")
    p.add_argument("--outdir", default="out/fit_hydrogen")
    p.add_argument("--figures", help="where to put the plots (default --outdir)")
    p.add_argument("--plot-only", action="store_true", help="redraw the plots from --outdir")
    args = p.parse_args(argv)
    if args.plot_only:
        data, summary = load(args.data), json.loads((Path(args.outdir) / "summary.json").read_text())
    else:
        data, summary = run(args)
    plot(args, data, summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
