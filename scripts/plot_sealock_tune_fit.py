#!/usr/bin/env python3
"""Plots of the Sealock fits made by scripts/sealock_tune_fit.py, against the early prepared fit and the 36-control
reference. Reads saved files only: no physics, needs numpy and matplotlib.

    uv run --offline --no-project --with matplotlib==3.11.2 python scripts/plot_sealock_tune_fit.py

Every data panel carries chi2, the effective dof and their ratio. The effective dof of a panel is its number of
points minus the leverage of the whitened Jacobian there (scripts/fit_quality.py): a local-linear allocation of the
shared parameters at the saved parameter values, with diagonal random errors, no priors, active bounds held fixed.
It is a diagnostic, not a p-value, and none of the fits claims convergence.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
COLORS = dict(zip(("QE", "MEC", "RES", "DIS"), ("#2c7bb6", "#a76cb1", "#df8b20", "#439c6d")))
NOTE = (r"$\nu_{\rm eff}$: points minus whitened-Jacobian leverage (local-linear, shared parameters allocated across panels); "
        "random errors only, no priors; whether a fit met its stopping rule is in its title")


# The 35-control fits (PDF-Q2min released, steps kept inside smooth Wcut intervals): directory -> (label, the 34-control
# fit it continues, the fit drawn beside it)
FINISH = {"B35-nominal": ("raw, from nominal", "B-raw", None), "B35-reference": ("raw, from the reference endpoint", "B-from-reference", None),
          "C35-nominal": ("event, from nominal", "C-event", "B35-nominal"), "C35-reference": ("event, from the reference endpoint", "C-from-reference", "B35-reference")}


def load(path):
    return json.loads(Path(path).read_text())


def box(ax, lines):
    ax.text(.98, .97, "\n".join(lines), transform=ax.transAxes, ha="right", va="top", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=.35", facecolor="white", edgecolor="#aaaaaa", alpha=.95))


def quality_lines(label, quality, energy):
    q = quality["spectra"][str(float(energy))]
    ratio = q["chi2_per_effective_dof"]
    return [f"{label}: " + (rf"$\chi^2/\nu_{{\rm eff}}={q['chi2']:.1f}/{q['effective_dof']:.2f}={ratio:.3f}$" if ratio is not None
                            else rf"$\chi^2={q['chi2']:.1f}$, $\nu_{{\rm eff}}$ undefined")]


def joint(label, quality):
    g = quality["global"]
    conditional = " (active bounds fixed)" if quality.get("checked_active_bounds") or quality.get("checked_active_constraints") else ""
    return rf"{label}: joint $\chi^2/\nu={g['chi2']:.1f}/{g['effective_dof']:.0f}={g['chi2_per_effective_dof']:.3f}${conditional}"


def spectra(path, data, title, fit, fit_label, quality, start, start_label, other=None, other_label=None, other_quality=None):
    """Four panels: data, the start, the fit with its components, and another fit's total."""
    energy, omega, measured, error = data[:, 0], data[:, 2], data[:, 3], data[:, 4]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.4), layout="constrained")
    for ax, e in zip(axes.flat, np.unique(energy)):
        mask = energy == e
        x = omega[mask]
        ax.errorbar(x, measured[mask] / 1000, yerr=error[mask] / 1000, fmt=".", ms=3, color="#333333", lw=.7, label="Sealock, random errors")
        ax.plot(x, start[mask].sum(axis=1) / 1000, "--", color="#777777", lw=1.3, label=start_label)
        if other is not None:
            ax.plot(x, other[mask].sum(axis=1) / 1000, ":", color="#e0452f", lw=1.6, label=other_label, zorder=5)
        ax.plot(x, fit[mask].sum(axis=1) / 1000, color="#172c44", lw=2, label=fit_label)
        for j, (name, color) in enumerate(COLORS.items()):
            ax.plot(x, fit[mask, j] / 1000, lw=1, color=color, label=name)
        ax.set(xlabel=r"$\omega$ [GeV]", ylabel=r"$d^2\sigma/d\Omega\,dE'$ [$\mu$b/(sr GeV)]", title=rf"E = {e:.3f} GeV, $\theta$ = 37.5°")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.22)
        ax.grid(alpha=.15)
        lines = quality_lines(fit_label, quality, e)
        if other_quality is not None:
            lines += quality_lines(other_label, other_quality, e)
        box(ax, lines)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=4, fontsize=8)
    head = [title, joint(fit_label, quality)]
    if other_quality is not None:
        head.append(joint(other_label, other_quality))
    fig.suptitle("\n".join(head + [NOTE]), fontsize=9.5)
    fig.savefig(path.with_suffix(".png"), dpi=170)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fits", type=Path, default=ROOT / "out/sealock/fit")
    ap.add_argument("--data", type=Path, default=ROOT / "out/student-presentation-2026-10-28/sealock-points.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "output/sealock-fit")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    data = np.loadtxt(a.data, delimiter=",", skiprows=1, usecols=(0, 1, 2, 3, 4))
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "savefig.facecolor": "white"})
    early_record = load(ROOT / "audit/fit-c12-2026-10-30/history.json")
    early_today = load(a.fits / "early-benchmark/history.json")
    early = load(a.fits / "early-endpoint.json")
    early_arrays = np.load(a.fits / "early-endpoint.npz")
    reference = ROOT / "audit/long-gauss-newton-2026-10-30/safe"
    reference_quality = load(reference / "fit/fit-quality.json")
    reference_history = load(reference / "plot-input/history.json")
    reference_final = np.load(reference / "fit/predictions.npz")["final"]
    runs = {}
    for key in ("A-tune-raw", "B-raw", "C-event", "B-from-reference", "C-from-reference") + tuple(FINISH):
        folder = a.fits / key
        if (folder / "summary.json").exists():
            arrays = np.load(folder / "predictions.npz")
            runs[key] = dict(history=load(folder / "history.json"), summary=load(folder / "summary.json"), quality=load(folder / "fit-quality.json"),
                             initial=arrays["initial"], final=arrays["final"])

    if "A-tune-raw" in runs:
        r = runs["A-tune-raw"]
        spectra(a.out / "A-four-spectra", data, f"GEM21_11a on C12, the early fit's 8 controls, raw convention, {r['summary']['steps']} descent steps each",
                r["final"], "tune interface", r["quality"], r["initial"], "nominal (tune interface)", early_arrays["step_50_recorded"],
                "early prepared fit (coarse plan)", dict(spectra=early["fit_quality_at_the_recorded_endpoint_coarse_plan"]["spectra"],
                                                         **{"global": early["fit_quality_at_the_recorded_endpoint_coarse_plan"]["global"]}))
    if "B-raw" in runs:
        r = runs["B-raw"]
        spectra(a.out / "B-four-spectra", data, f"GEM21_11a on C12, {len(r['summary']['controls'])} controls, raw convention, "
                f"{r['summary']['steps']} Gauss-Newton steps", r["final"], "tune interface, raw", r["quality"], r["initial"], "nominal (raw)",
                reference_final, "36-control reference", reference_quality)
    if "C-event" in runs:
        r = runs["C-event"]
        b = runs.get("B-raw")
        spectra(a.out / "C-four-spectra", data, f"GEM21_11a on C12, {len(r['summary']['controls'])} controls, event convention, "
                f"{r['summary']['steps']} Gauss-Newton steps", r["final"], "tune interface, event", r["quality"], r["initial"], "nominal (event)",
                None if b is None else b["final"], "tune interface, raw", None if b is None else b["quality"])

    if "B-from-reference" in runs:
        r = runs["B-from-reference"]
        spectra(a.out / "B-from-reference-four-spectra", data, f"GEM21_11a on C12, {len(r['summary']['controls'])} controls, raw convention, "
                f"{r['summary']['steps']} Gauss-Newton steps from the 36-control reference's endpoint (its PDF-Q2min held)", r["final"],
                "tune interface, raw", r["quality"], r["initial"], "reference endpoint through the tune interface", reference_final,
                "36-control reference", reference_quality)
    if "C-from-reference" in runs:
        r = runs["C-from-reference"]
        b = runs.get("B-from-reference")
        spectra(a.out / "C-from-reference-four-spectra", data, f"GEM21_11a on C12, {len(r['summary']['controls'])} controls, event convention, "
                f"{r['summary']['steps']} Gauss-Newton steps from the 36-control reference's endpoint (its PDF-Q2min held)", r["final"],
                "tune interface, event", r["quality"], r["initial"], "reference endpoint, event convention", None if b is None else b["final"],
                "tune interface, raw", None if b is None else b["quality"])

    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.9), layout="constrained")
    left.plot([h["step"] for h in early_record], [h["chi2_per_point"] for h in early_record], color="#b0452f", lw=2.2, label="early prepared fit, recorded 2026-10-30")
    left.plot([h["step"] for h in early_today], [h["chi2_per_point"] for h in early_today], "o", ms=3.2, mfc="none", color="#555555",
              label=f"rerun today (identical; ended at step {early_today[-1]['step']})")
    lines = [rf"early: $\chi^2/N$ {early_record[0]['chi2_per_point']:.4f} $\to$ {early_record[-1]['chi2_per_point']:.4f}"]
    if "A-tune-raw" in runs:
        h = runs["A-tune-raw"]["history"]
        left.plot([x["step"] for x in h], [x["chi2_per_point"] for x in h], color="#176b8c", lw=1.4, ls="--", label="tune interface, raw")
        lines += [rf"tune interface: $\chi^2/N$ {h[0]['chi2_per_point']:.4f} $\to$ {h[-1]['chi2_per_point']:.4f}",
                  joint("tune interface", runs["A-tune-raw"]["quality"])]
    left.set(xlabel="Accepted descent step", ylabel=r"$\chi^2/N$ (N = 250, random errors)", title="A. The early fit's 8 controls, same descent")
    left.grid(alpha=.2)
    left.legend(loc="center right", fontsize=8)
    left.text(.97, .95, "\n".join(lines), transform=left.transAxes, ha="right", va="top", fontsize=8,
              bbox=dict(boxstyle="round,pad=.35", facecolor="white", edgecolor="#aaaaaa"))
    right.plot([h["step"] for h in reference_history], [250 * h["chi2_per_point"] for h in reference_history], color="#b0452f", lw=1.6,
               label="36-control reference (selected path)")
    lines = [joint("reference", reference_quality)]
    for key, label, color in (("B-raw", "tune interface, raw", "#176b8c"), ("C-event", "tune interface, event", "#439c6d")):
        if key in runs:
            h = runs[key]["history"]
            right.plot([x["step"] for x in h], [x["chi2"] for x in h], color=color, lw=2, marker=".", ms=4, label=f"{label}, {len(runs[key]['summary']['controls'])} controls")
            lines.append(joint(label, runs[key]["quality"]))
    last = reference_history[-1]["step"]
    for key, label, color in (("B-from-reference", "raw, from the reference endpoint (100 + step)", "#176b8c"),
                              ("C-from-reference", "event, from the reference endpoint (100 + step)", "#439c6d")):
        if key in runs:
            h = runs[key]["history"]
            right.plot([last + x["step"] for x in h], [x["chi2"] for x in h], color=color, lw=1.2, ls="--", marker="x", ms=3.5, label=label)
            lines.append(joint(label, runs[key]["quality"]))
    right.set(xlabel="Accepted step", ylabel=r"$\chi^2$ (N = 250, random errors)", yscale="log", title="B, C. Full fits, Gauss-Newton with trust region")
    right.set_ylim(right.get_ylim()[0], right.get_ylim()[1] * 4.5)
    right.grid(alpha=.2, which="both")
    right.legend(loc="center", bbox_to_anchor=(.6, .42), fontsize=8)
    right.text(.97, .95, "\n".join(lines), transform=right.transAxes, ha="right", va="top", fontsize=8,
               bbox=dict(boxstyle="round,pad=.35", facecolor="white", edgecolor="#aaaaaa"))
    fig.suptitle(NOTE, fontsize=9)
    fig.savefig(a.out / "chi2-histories.png", dpi=170)
    fig.savefig(a.out / "chi2-histories.pdf")
    plt.close(fig)
    # the 35-control fits
    stops = {}
    for key, (label, earlier, beside) in FINISH.items():
        if key not in runs:
            continue
        r = runs[key]
        s = r["summary"]
        stops[key] = "stopping rule met" if s["convergence_claim"] else f"stopped: {s['stop_reason']}"
        other = (reference_final, "36-control reference", reference_quality) if beside is None or beside not in runs else \
            (runs[beside]["final"], FINISH[beside][0], runs[beside]["quality"])
        held = s.get("active_wcut_interval")
        note = "" if not held else f"; Wcut held at the {held['end']} end of its smooth interval"
        spectra(a.out / f"finish-{key}-four-spectra", data, f"GEM21_11a on C12, {len(s['controls'])} controls, {label}: "
                f"{len(runs[earlier]['history']) - 1} + {s['steps']} Gauss-Newton steps ({stops[key]}){note}", r["final"], label, r["quality"],
                r["initial"], f"start ({FINISH[key][1]} endpoint)", *other)
    if stops:
        fig, ax = plt.subplots(figsize=(10.5, 5.6), layout="constrained")
        ax.plot([h["step"] for h in reference_history], [250 * h["chi2_per_point"] for h in reference_history], color="#b0452f", lw=1.4,
                label="36-control reference (selected path)")
        lines = [joint("reference", reference_quality)]
        for (key, (label, earlier, _)), color in zip(FINISH.items(), ("#176b8c", "#5aa9c9", "#2e7d4f", "#7cc49a")):
            if key not in runs:
                continue
            first, second = runs[earlier]["history"], runs[key]["history"]
            offset = 100 if "reference" in key else 0
            ax.plot([offset + x["step"] for x in first], [x["chi2"] for x in first], color=color, lw=1, ls=":")
            ax.plot([offset + first[-1]["step"] + x["step"] for x in second], [x["chi2"] for x in second], color=color, lw=1.8, marker=".", ms=3,
                    label=f"{label}: {second[-1]['chi2']:.2f} ({stops[key]})")
            lines.append(joint(label, runs[key]["quality"]))
        ax.set(xlabel="Accepted step (fits from the reference endpoint drawn from its step 100)", ylabel=r"$\chi^2$ (N = 250, random errors)",
               ylim=(20 * np.floor(min(runs[k]["history"][-1]["chi2"] for k in FINISH if k in runs) / 20) - 20, 700),
               title="35 controls: dotted, the 34-control steps each fit continues; solid, PDF-Q2min released and steps inside smooth Wcut intervals")
        ax.title.set_fontsize(9)
        ax.grid(alpha=.2)
        ax.legend(loc="upper right", fontsize=8)
        ax.text(.99, .70, "\n".join(lines), transform=ax.transAxes, ha="right", va="top", fontsize=8,
                bbox=dict(boxstyle="round,pad=.35", facecolor="white", edgecolor="#aaaaaa"))
        fig.suptitle(NOTE.replace("); ", ");\n", 1), fontsize=9)
        fig.savefig(a.out / "finish-chi2-histories.png", dpi=170)
        fig.savefig(a.out / "finish-chi2-histories.pdf")
        plt.close(fig)
    print("Wrote", sorted(p.name for p in a.out.iterdir()))


if __name__ == "__main__":
    main()
