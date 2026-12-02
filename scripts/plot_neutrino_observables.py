#!/usr/bin/env python3
"""Plots of the neutrino observable against GENIE's event sample (out/neutrino-observables/genie/compare.py).
Reads saved files only.

    uv run --offline --no-project --with matplotlib==3.11.2 --with numpy python scripts/plot_neutrino_observables.py \
        LIBRARY.json COMPARE.json OUT_STEM

One panel per cosine slice: d2sigma/dp dcos per nucleon (the bin integral over the bin's width), GENIE's sample with
its Poisson errors and the library, total and channel groups. Nothing is fitted: each panel's box gives chi2 over
the bins with at least 10 events, chi2/N with N those bins (no parameter is adjusted, so the dof are N); the
sample's statistical errors only, the library's quadrature error not included.
"""
import json
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"QE": "#2c7bb6", "MEC": "#a76cb1", "RES": "#df8b20", "DIS": "#439c6d", "COH": "#888888"}


def main():
    library, compare, stem = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3]
    slices = library["bins"]["slices"]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2), layout="constrained")
    start = 0
    for ax, (lo, hi, edges) in zip(axes.flat, slices):
        edges = np.asarray(edges)
        n = len(edges) - 1
        width = np.diff(edges) * (hi - lo)
        centre = (edges[:-1] + edges[1:]) / 2
        part = slice(start, start + n)
        start += n

        def series(row):
            return (np.asarray(row["library"])[part] / width, np.asarray(row["genie"])[part] / width,
                    np.asarray(row["error"])[part] / width)

        total = compare["total"]
        lib, gen, err = series(total)
        ax.stairs(lib, edges, color="black", lw=1.6, label="library, total")
        ax.errorbar(centre, gen, err, fmt="o", color="black", ms=3.5, lw=1, label="GENIE sample, total")
        for group, color in COLORS.items():
            row = compare["groups"].get(group)
            if row is None or row["events"] == 0:
                continue
            lib_g, gen_g, err_g = series(row)
            ax.stairs(lib_g, edges, color=color, lw=1.2, label=f"library {group}")
            ax.errorbar(centre, gen_g, err_g, fmt="s", mfc="none", color=color, ms=3.2, lw=.8)
        counts = np.asarray(total["genie"])[part] / max(compare["mean_sigma_cc_per_nucleon_e38"] / compare["n_events"], 1e-300)
        used = counts >= 10
        pull = (np.asarray(total["library"])[part] - np.asarray(total["genie"])[part]) / np.asarray(total["error"])[part]
        chi2 = float(np.sum(pull[used] ** 2))
        ax.text(.98, .97, rf"total: $\chi^2/N={chi2:.1f}/{int(used.sum())}={chi2 / max(used.sum(), 1):.2f}$" + "\n(nothing fitted: dof = N)",
                transform=ax.transAxes, ha="right", va="top", fontsize=7.6,
                bbox=dict(boxstyle="round,pad=.35", facecolor="white", edgecolor="#aaaaaa", alpha=.95))
        ax.set_title(rf"${lo:g} \leq \cos\theta_\mu < {hi:g}$", fontsize=10)
        ax.set_xlabel(r"$p_\mu$ (GeV)")
        ax.set_ylabel(r"$d^2\sigma/dp_\mu\,d\cos\theta_\mu$ ($10^{-38}$ cm$^2$/GeV/nucleon)")
        ax.set_ylim(bottom=0)
    axes.flat[0].legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, 0.82))
    t = compare["total"]
    groups = "; ".join(f"{g} {r['chi2']:.0f}/{r['bins']}" for g, r in compare["groups"].items() if r["bins"])
    fig.suptitle(rf"G18_10a_02_11a, $\nu_\mu$ CC on CH, analytic flux 0.1-5 GeV: library ({library['convention']} convention, "
                 rf"{library['energy_nodes']} energy nodes, {library['bin_order']}$^2$ points per bin, coherent and diffractive pions $16^2$) "
                 rf"against {compare['n_events']:,} GENIE events"
                 "\n" + rf"all bins: $\chi^2/N={t['chi2']:.1f}/{t['bins']}={t['chi2'] / max(t['bins'], 1):.2f}$; by channel: {groups}; "
                 "sample errors only", fontsize=9.5)
    for suffix in ("png", "pdf"):
        fig.savefig(f"{stem}.{suffix}", dpi=150)
    print("wrote", stem)


if __name__ == "__main__":
    main()
