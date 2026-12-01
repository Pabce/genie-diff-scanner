"""Build the tune-by-channel grid of docs/TUNE_STATUS.md from the validation summaries.

    python validation/status_grid.py            # print every tune's table
    python validation/status_grid.py --write    # replace the marked blocks in docs/TUNE_STATUS.md

Each cell is pass, fail or a reason, from:
  1. validation/<tune>/jittered_*.json   GENIE's response to moved parameters (check 1, integrated form)
  2. the quadrature-convergence tests listed in CONVERGED below (check 2)
  3. validation/<tune>/derivative_summary.json   autodiff against finite differences (check 3)
  4. validation/<tune>/matrix_summary.json   the standard matrix against GENIE's splines (check 4)
A channel whose algorithm and module are those of G18_10a and that the tune's
own files do not cover is marked "as G18_10a" for checks 1 to 3.
"""
import argparse
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STATUS = REPO / "docs/TUNE_STATUS.md"
TUNES = {   # tune dir: (title, generators changed from G18_10a)
    "g18_10a": ("G18_10a_02_11a", None),
    "g18_10i": ("G18_10i_00_000", ("QEL-CC",)),
    "g24_20i": ("AR23_20i_00_000 = G24_20i_00_000", ("QEL-CC", "MEC-CC")),
    "g21_11a": ("G21_11a_00_000", ("QEL-CC", "MEC-CC")),
    "g18_02a": ("G18_02a_00_000", ("QEL-CC", "QEL-NC", "MEC-CC", "MEC-NC")),
    "g18_01a": ("G18_01a_00_000", ("QEL-CC", "QEL-NC", "MEC-CC", "MEC-NC", "RES-CC", "RES-NC", "COH-CC-PION", "COH-NC-PION")),
    "gem21_11a": ("GEM21_11a_00_000", ("QEL-EM", "MEC-EM", "RES-EM", "DIS-EM")),
}
# check 2: generators whose default rule is tested against a finer one (tests/test_tune_*.py)
CONVERGED = {
    "g18_10a": {"QEL-CC", "QEL-NC", "MEC-CC", "MEC-NC", "RES-CC", "RES-NC", "DIS-CC", "DIS-NC", "DIS-CC-CHARM",
                "COH-CC-PION", "COH-NC-PION", "QEL-CC-CHARM", "QEL-CC-LAMBDA", "DFR-CC", "DFR-NC"},
    "g18_10i": {"QEL-CC"},
    "g24_20i": {"QEL-CC"},
    "g21_11a": {"QEL-CC", "MEC-CC"},
    "g18_02a": {"QEL-CC", "QEL-NC", "MEC-CC", "MEC-NC"},
    "g18_01a": {"RES-CC", "RES-NC", "COH-CC-PION", "COH-NC-PION"},
    "gem21_11a": {"QEL-EM", "MEC-EM", "RES-EM", "DIS-EM"},
}
CLOSED_FORM = {"NUE-EL", "IMD", "IMD-ANH"}
# changed from G18_10a but the same module and configuration as a channel checked in another tune
SHARED = {("g24_20i", "MEC-CC"): "g21_11a",
          ("g18_01a", "QEL-CC"): "g18_02a", ("g18_01a", "QEL-NC"): "g18_02a",
          ("g18_01a", "MEC-CC"): "g18_02a", ("g18_01a", "MEC-NC"): "g18_02a"}
# A tune's channel identical (algorithm, every parameter, resonance list) to a validated
# tune's channel takes all four cells from it; tests/test_tune_<tune>.py asserts the identity.
IDENTICAL = {"g18_10i": {"QEL-NC": "g21_11a", "MEC-NC": "g21_11a", "RES-CC": "g18_02a", "RES-NC": "g18_02a",
                         "DIS-CC": "g18_02a", "DIS-NC": "g18_02a", "MEC-CC": "g18_10a", "COH-CC-PION": "g18_10a",
                         "COH-NC-PION": "g18_10a", "DIS-CC-CHARM": "g18_10a", "QEL-CC-CHARM": "g18_10a",
                         "QEL-CC-LAMBDA": "g18_02a", "NUE-EL": "g18_10a", "IMD": "g18_10a", "IMD-ANH": "g18_10a",
                         "DFR-CC": "g18_10a", "DFR-NC": "g18_10a"}}
# A reference made by an older GENIE that differs by a known normalisation: the
# port is compared after applying it. GENIE before commit 18473c80c ("adding DIS
# parameter for each mode") scaled NC DIS by the single DIS scale, 1.032.
VERSION_SCALE = {("g21_11a", "DIS-NC"): 1.032, ("g18_01a", "DIS-NC"): 1.032}
# check 1: channels with no XML parameter GENIE reads, so nothing to move
NOTHING_TO_MOVE = {"IMD": "no XML parameters", "IMD-ANH": "no XML parameters"}
# G18_10a channels first compared at moved parameters by validation/g18_10a/jittered_check.py
G18_10A_FIRST = REPO / "validation/g18_10a/jittered_summary.json"


def load(path):
    return json.loads(path.read_text()) if path.is_file() else None


def _rescaled(row, factor):
    """Re-judge a deterministic row with the port multiplied by factor."""
    import numpy as np
    port, ref = np.asarray(row["port"]) * factor, np.asarray(row["reference"])
    peak = np.max(np.abs(ref))
    big = np.abs(ref) >= 1e-2 * peak
    rel = np.abs(np.where(big, port / np.where(big, ref, 1.0) - 1, 0.0)).max()
    absolute = np.abs(np.where(big, 0.0, (port - ref) / peak)).max()
    worst = max(rel, absolute)
    return dict(row, worst=float(worst), state="pass" if worst <= 1e-2 else "fail", rescaled=factor)


def check4(tune_dir):
    import numpy as np
    doc = load(REPO / "validation" / tune_dir / "matrix_summary.json")
    if doc is None:
        return {}, None
    out = {}
    totals = []
    for case, entry in doc["cases"].items():
        port_total = ref_total = 0.0
        for generator, row in entry["channels"].items():
            factor = VERSION_SCALE.get((tune_dir, generator))
            if factor and "port" in row:
                row = _rescaled(row, factor)
            if "port" in row and not entry.get("subset"):
                port_total = port_total + np.asarray(row["port"]) * row.get("rescaled", 1.0)
                ref_total = ref_total + np.asarray(row["reference"])
            cell = out.setdefault(generator, dict(cases=0, fail=0, worst=0.0, noisy=False, rescaled=None))
            if "state" not in row or row["state"] == "no reference":
                continue
            cell["rescaled"] = row.get("rescaled")
            cell["cases"] += 1
            cell["fail"] += row["state"] == "fail"
            if row.get("noisy"):
                cell["noisy"] = True
                value = max(abs(row.get("weighted_below_cutoff", row.get("mean_below_cutoff")) or 0.0),
                            row.get("worst_above_cutoff") or 0.0)
            else:
                value = row["worst"]
            cell["worst"] = max(cell["worst"], value)
        if not np.isscalar(ref_total):
            peak = np.max(np.abs(ref_total))
            big = np.abs(ref_total) >= 1e-2 * peak
            rel = np.abs(np.where(big, port_total / np.where(big, ref_total, 1.0) - 1, 0.0)).max()
            totals.append(max(rel, np.abs(np.where(big, 0.0, (port_total - ref_total) / peak)).max()))
    if any(entry.get("subset") for entry in doc["cases"].values()):
        return out, "subset"
    total = dict(cases=len(totals), fail=sum(v > 1e-2 for v in totals), worst=float(max(totals)))
    return out, total


def check1(tune_dir):
    out = {}
    for path in sorted((REPO / "validation" / tune_dir).glob("jittered_*.json")):
        doc = load(path)
        for key, entry in doc.get("results", {}).items():
            generator = key.split("|")[0]
            cell = out.setdefault(generator, dict(fail=0, worst=0.0, response=0.0, noisy=False))
            cell["fail"] += entry["state"] == "fail"
            if "mean" in entry:
                cell["noisy"] = True
                cell["worst"] = max(cell["worst"], abs(entry["mean"]))
            else:
                cell["worst"] = max(cell["worst"], entry["worst"])
            cell["response"] = max(cell["response"], entry["largest_response"])
    if tune_dir == "g18_10a":
        first = load(G18_10A_FIRST)
        for key, worst in (first or {}).get("worst_deviation", {}).items():
            if key.startswith("ignored"):
                continue
            generator = key.split("|")[0]
            if generator in out:
                continue
            responses = [abs(r["native_response"] - 1) for r in first["rows"] if r["generator"] == generator]
            cell = out.setdefault(generator, dict(fail=0, worst=0.0, response=0.0, noisy=generator == "QEL-CC"))
            cell["worst"] = max(cell["worst"], worst)
            cell["response"] = max([cell["response"], *responses])
            cell["fail"] += worst > 1e-2
    return out


def check3(tune_dir):
    doc = load(REPO / "validation" / tune_dir / "derivative_summary.json") or {}
    out = {}
    for key, entry in doc.items():
        generator = key.split("|")[0]
        cell = out.setdefault(generator, dict(ok=0, inactive=0, fail=0))
        for row in entry.get("parameters", {}).values():
            state = row["state"].lower()
            cell["fail" if state not in ("ok", "inactive") else state] += 1
    return out


def fmt(value):
    return f"{value:.0e}" if value < 1e-3 else f"{100 * value:.2g}%"


def table(tune_dir):
    title, changed = TUNES[tune_dir]
    c4, total = check4(tune_dir)
    c1, c3 = check1(tune_dir), check3(tune_dir)
    base1, base3 = check1("g18_10a"), check3("g18_10a")
    identical = IDENTICAL.get(tune_dir, {})
    generators = sorted(set(c4) | set(c1) | set(c3) | set(identical), key=lambda g: (g not in (changed or ()), g))
    lines = [f"| Channel | 1 Moved parameters | 2 Quadrature | 3 Gradients | 4 Standard matrix |",
             "| --- | --- | --- | --- | --- |"]
    states = []
    for g in generators:
        if g in identical:
            source = identical[g]
            name = TUNES[source][0][:7]
            row = next(line for line in table(source)[2].splitlines() if line.startswith(f"| {g} |"))
            cells = [c.strip() for c in row.strip("|").split("|")][1:]
            states += ["fail" if c.startswith("fail") else "open" if c.startswith("open") else "pass" for c in cells]
            lines.append(f"| {g} | " + " | ".join(f"{c} (as {name})" if "(as " not in c else c for c in cells) + " |")
            continue
        own = changed is None or g in changed
        # check 1
        shared = SHARED.get((tune_dir, g))
        if shared:
            s1, s3 = check1(shared), check3(shared)
        if g in c1 and c1[g]["response"] == 0 and g in NOTHING_TO_MOVE:
            state, one = "pass", NOTHING_TO_MOVE[g]
        elif g in c1:
            cell = c1[g]
            state = "fail" if cell["fail"] else "pass"
            one = f"{state}, {'mean ' if cell['noisy'] else ''}{fmt(cell['worst'])} on {100 * cell['response']:.2g}%"
        elif shared and g in s1:
            cell = s1[g]
            state = "fail" if cell["fail"] else "pass"
            one = f"{state} (as {TUNES[shared][0][:7]})"
        elif g in NOTHING_TO_MOVE:
            state, one = "pass", NOTHING_TO_MOVE[g]
        elif not own and g in base1:
            state, one = "pass", "as G18_10a"
        else:
            state, one = "open", "not run"
        states.append(state)
        # check 2
        if g in CONVERGED.get(tune_dir, ()):
            two = "pass"
        elif shared and g in CONVERGED.get(shared, ()):
            two = f"pass (as {TUNES[shared][0][:7]})"
        elif g in CLOSED_FORM:
            two = "closed form"
        elif not own and g in CONVERGED["g18_10a"]:
            two = "as G18_10a"
        else:
            two, _ = "open", states.append("open")
        # check 3
        source = c3.get(g) or (s3.get(g) if shared else None) or (None if own else base3.get(g))
        if source is None:
            three = "none declared" if g in ("DIS-CC-CHARM", "IMD", "IMD-ANH") else "open"
            if three == "open":
                states.append("open")
        else:
            state = "fail" if source["fail"] else "pass"
            states.append(state)
            three = f"{state}, {source['ok']} ok" + (f", {source['inactive']} inactive" if source["inactive"] else "")
            if g not in c3:
                three += f" (as {TUNES[shared][0][:7]})" if shared and g in s3 else " (as G18_10a)"
        # check 4
        if g in c4 and c4[g]["cases"]:
            cell = c4[g]
            state = "fail" if cell["fail"] else "pass"
            states.append(state)
            four = f"{state}, {cell['cases']} pairs, {'weighted mean ' if cell['noisy'] else ''}{fmt(cell['worst'])}"
            if cell.get("rescaled"):
                four += f" after GENIE v3_04_00's NC scale {cell['rescaled']}"
        else:
            four = "open"
            states.append("open")
        lines.append(f"| {g} | {one} | {two} | {three} | {four} |")
    if total == "subset":
        lines.append("| **Total** | | | | not compared: the local reference covers only the channels above |")
    elif total:
        lines.append(f"| **Total** | | | | {'fail' if total['fail'] else 'pass'}, {total['cases']} pairs, "
                     f"{fmt(total['worst'])} |")
    verdict = "fail" if "fail" in states else ("open" if "open" in states else "pass")
    return title, verdict, "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    text = STATUS.read_text()
    for tune_dir in TUNES:
        title, verdict, block = table(tune_dir)
        if not args.write:
            print(f"## {title}: {verdict}\n{block}\n")
            continue
        start, end = f"<!-- grid:{tune_dir} -->", f"<!-- /grid:{tune_dir} -->"
        if start not in text:
            raise SystemExit(f"no {start} marker in {STATUS}")
        text = re.sub(re.escape(start) + r".*?" + re.escape(end),
                      lambda _: f"{start}\nState: **{verdict}**\n\n{block}\n{end}", text, flags=re.S)
    if args.write:
        STATUS.write_text(text)
        print(f"wrote {STATUS}")


if __name__ == "__main__":
    main()
