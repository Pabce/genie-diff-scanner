"""Recompute one generator's rows of a check-4 matrix after a change to its module.

    scripts/memguard.py --limit-gb 6 -- .venv/bin/python validation/refresh_channel.py \
        validation/g18_10a/matrix_summary.json DIS-CC out/official-splines/g18_10a/reduced.json

Every (probe, target) case of the summary is rerun for that generator alone
against the same reference, and its row is replaced. The stored total of each
case is then stale; validation/status_grid.py recomputes totals from the rows.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main(summary, generator, reference):
    doc = json.loads(Path(summary).read_text())
    with tempfile.TemporaryDirectory(dir=REPO / "out") as scratch:
        for case, entry in doc["cases"].items():
            if generator not in entry["channels"]:
                continue
            probe, target = case.split("|")
            out = Path(scratch) / "one.json"
            subprocess.run([sys.executable, str(REPO / "validation/check4_matrix.py"), "--tune", doc["tune"],
                            "--reference", reference, "--probe", probe, "--target", target, "--out", str(out),
                            "--generators", generator], check=True, capture_output=True)
            fresh = json.loads(out.read_text())["cases"][case]["channels"][generator]
            old = entry["channels"][generator]
            entry["channels"][generator] = fresh
            entry["total"]["stale"] = True
            out.unlink()
            print(f"{case}: {generator} worst {old.get('worst', float('nan')):.2e} -> {fresh.get('worst', float('nan')):.2e} "
                  f"{fresh.get('state')}", flush=True)
    Path(summary).write_text(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
