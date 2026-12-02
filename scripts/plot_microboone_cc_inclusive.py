"""Plot MicroBooNE's inclusive numu CC data (PRL 123, 131801) against tunes, one panel per cosine slice, from the
JSON of scripts/microboone_cc_inclusive.py.

usage: python scripts/plot_microboone_cc_inclusive.py G18.json JACOBIAN.json OUT.pdf [OTHER.json ...]
Page 1: data against G18_10a_02_11a folded with and without the true-momentum overflow, and any other tune's run
with it. No parameter is fitted, so each panel's box is chi-square with diagonal errors over its N points; the title
gives each curve's chi-square with the full covariance over the 42 bins. Page 2: the folded relative sensitivity
d ln(prediction) / d ln(parameter) of G18_10a in each bin (overflow folded), no data.
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import microboone_cc_inclusive as m  # noqa: E402

NOTE = (r"No fitted parameters. Panel boxes: $\chi^2$ with diagonal errors over the panel's N points (off-diagonal "
        r"correlations ignored). Title: $\chi^2$ with the full covariance over all 42 bins. Predictions are flux-averaged "
        r"in true $(p_\mu, \cos\theta_\mu)$ and forward-folded with the published migration matrix.")
SENSITIVE = ("QEL-Ma", "RES-Ma", "RES-Mv", "MEC-CC-XSecScale", "Wcut", "BY-B")
# G18_10a_02_11a values (genie-dev config G18_10a_02_11a, BYStrucFunc.xml, BergerSehgalRESPXSec2014.xml), for a
# Jacobian file written before the script recorded them
NOMINAL = {"QEL-Ma": 0.961242, "RES-Ma": 1.065047, "RES-Mv": 0.840, "BY-A": 0.538, "BY-B": 0.305,
           "MEC-CC-XSecScale": 1.0, "Wcut": 1.927862}


def slices_of(values):
    out, index = [], 0
    for lo, hi, edges in m.SLICES:
        n = len(edges) - 1
        out.append((lo, hi, np.asarray(edges), np.asarray(values)[index:index + n]))
        index += n
    return out


def main():
    g18, jac = (json.load(open(p)) for p in sys.argv[1:3])
    out, others = sys.argv[3], [json.load(open(p)) for p in sys.argv[4:]]
    loaded = m.load(m.ROOT / "data/local/microboone-2019")
    data, C, S = loaded["data"], loaded["covariance"], loaded["smearing"]
    errors = np.sqrt(np.diag(C))
    curves = [("G18_10a_02_11a", m.fold(S, g18["value"]["true"], True), dict(color="tab:blue", lw=1.6)),
              ("G18_10a_02_11a, overflow not folded", m.fold(S, g18["value"]["true"], False),
               dict(color="tab:blue", lw=1.2, ls="--"))]
    curves += [(o["tune"], m.fold(S, o["value"]["true"], True), dict(color=c, lw=1.6))
               for o, c in zip(others, ("tab:red", "tab:green", "tab:purple"))]
    with PdfPages(out) as pdf:
        fig, axes = plt.subplots(3, 3, figsize=(12.5, 10.5), constrained_layout=True)
        for k, ax in enumerate(axes.ravel()):
            lo, hi, edges, d = slices_of(data)[k]
            e = slices_of(errors)[k][3]
            centers = (edges[:-1] + edges[1:]) / 2
            ax.errorbar(centers, d, yerr=e, xerr=np.diff(edges) / 2, fmt="o", color="k", ms=3, lw=1, label="MicroBooNE 2019")
            lines = []
            for label, values, style in curves:
                f = slices_of(values)[k][3]
                ax.stairs(f, edges, label=label, **style)
                c = float(np.sum(((f - d) / e) ** 2))
                short = label.split(",")[0].rsplit("_", 2)[0] + (", no overflow" if "not" in label else "")
                lines.append(f"{short}: {c:.1f}/{len(d)} = {c / len(d):.2f}")
            ax.text(0.97, 0.96, r"$\chi^2_{\rm diag}/N$" + "\n" + "\n".join(lines), transform=ax.transAxes, ha="right",
                    va="top", fontsize=7, bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9))
            ax.set_title(f"{lo:g} $\\leq \\cos\\theta_\\mu <$ {hi:g}", fontsize=10)
            ax.set_xlim(0, 2.5)
            ax.set_xlabel(r"$p_\mu$ (GeV)")
            ax.set_ylabel(r"$d^2\sigma/dp_\mu\,d\cos\theta_\mu$ ($10^{-38}$ cm$^2$/GeV/nucleon)", fontsize=7.5)
        axes[0, 0].legend(fontsize=7, loc="center right")
        title = "; ".join(f"{label}: $\\chi^2$ = {m.chi2(data, C, values):.1f}/42 = {m.chi2(data, C, values) / 42:.2f}"
                          for label, values, _ in curves)
        fig.suptitle("MicroBooNE numu CC inclusive on Ar, full covariance: " + title + "\n(paper: GENIE v3.0.6 "
                     "G18_10a_02_11a, 103.9/42)", fontsize=9.5)
        fig.text(0.5, -0.03, NOTE, ha="center", fontsize=7.5, wrap=True)
        pdf.savefig(fig, bbox_inches="tight")
        fig.savefig(out.rsplit(".", 1)[0] + ".png", dpi=130, bbox_inches="tight")
        plt.close(fig)

        names = jac["jacobian"]["names"]
        folded = m.fold(S, np.asarray(jac["jacobian"]["true"]), True)
        base = m.fold(S, np.asarray(jac["value"]["true"]), True)
        nominal = jac.get("parameters") or NOMINAL
        fig, axes = plt.subplots(3, 3, figsize=(12.5, 10), constrained_layout=True)
        for k, ax in enumerate(axes.ravel()):
            lo, hi, edges, f = slices_of(base)[k]
            for name in SENSITIVE:
                j = slices_of(folded[:, names.index(name)])[k][3]
                ax.stairs(np.where(np.abs(f) > 0, j * nominal[name] / np.where(f == 0, 1, f), 0), edges, label=name)
            ax.axhline(0, color="0.6", lw=0.8)
            ax.set_title(f"{lo:g} $\\leq \\cos\\theta_\\mu <$ {hi:g}", fontsize=10)
            ax.set_xlim(0, 2.5)
            ax.set_xlabel(r"measured $p_\mu$ (GeV)")
            ax.set_ylabel(r"$\partial \ln \sigma_i / \partial \ln \theta$", fontsize=9)
        axes[0, 0].legend(fontsize=7)
        fig.suptitle("G18_10a_02_11a folded relative sensitivities at nominal (autodiff, overflow folded); "
                     "MEC-CC-XSecScale gives the MEC share of each bin", fontsize=10)
        pdf.savefig(fig, bbox_inches="tight")
        fig.savefig(out.rsplit(".", 1)[0] + "-sensitivity.png", dpi=130, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
