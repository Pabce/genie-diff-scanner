"""Add RES-EM and DIS-EM on free nucleons to the GEM21_11a check-4 matrix.

Their references are the unmodified local gmkspl knots in native_knots.json
(see its "how" fields). On nuclei GENIE's spline is Z sigma_p + N sigma_n for
both, which tests/test_tune_gem21_11a.py checks, so the free nucleons carry the
standard-target comparison. Run after validation/local_matrix.py gem21_11a compare:

    scripts/memguard.py --limit-gb 6 -- .venv/bin/python validation/gem21_11a/free_nucleon_matrix.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ALGORITHM = {"RES-EM": ("genie::BergerSehgalRESPXSec2014/EM-NoPauliBlock", "EM,RES"),
             "DIS-EM": ("genie::KNOTunedQPMDISPXSec/Default", "EM,DIS")}


def main():
    knots = json.loads((REPO / "validation/gem21_11a/native_knots.json").read_text())
    summary = REPO / "validation/gem21_11a/matrix_summary.json"
    with tempfile.TemporaryDirectory(dir=REPO / "out") as scratch:
        for key, entry in knots.items():
            generator, probe, target = key.split("|")
            if generator not in ALGORITHM or target not in ("1000010010", "1000000010"):
                continue
            algorithm, channel = ALGORITHM[generator]
            reference = Path(scratch) / f"{generator}_{target}.json"
            reference.write_text(json.dumps(dict(
                tune="GEM21_11a_00_000", source=f"validation/gem21_11a/native_knots.json {key}: {entry.get('how', '')}",
                energy_GeV=entry["energy_GeV"],
                channels=[dict(probe=int(probe), target=int(target), algorithm=algorithm, channel=channel,
                               xsec=entry["xsec"])])))
            subprocess.run([sys.executable, str(REPO / "validation/check4_matrix.py"), "--tune", "GEM21_11a_00_000",
                            "--reference", str(reference), "--probe", probe, "--target", target,
                            "--out", str(summary), "--generators", generator], check=True)


if __name__ == "__main__":
    main()
