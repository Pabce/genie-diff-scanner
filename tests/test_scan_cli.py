"""genie-diff-scan: kinematics, options and batch files as in xsec_scan, and one small end-to-end run.

    scripts/memguard.py --limit-gb 6 -- .venv/bin/python -m pytest tests/test_scan_cli.py -q
"""
import csv
import math

import numpy as np
import pytest

from genie_diff_scanner import scan


def test_kinematics_from_any_pair():
    reference = scan.solve({"E": 1.0, "Eprime": 0.7, "costheta_l": 0.8}, 11)
    for given in ({"omega": 0.3, "theta_l_deg": math.degrees(math.acos(0.8))},
                  {"Tl": 0.7 - scan.LEPTON_MASS[11], "Q2": reference["Q2"]},
                  {"W": reference["W"], "Q2": reference["Q2"]},
                  {"xB": reference["xB"], "Q2": reference["Q2"]},
                  {"y": 0.3, "q3": reference["q3"]}):
        solved = scan.solve({"E": 1.0, **given}, 11)
        for name in scan.OUTPUT_VARIABLES:
            assert solved[name] == pytest.approx(reference[name], rel=1e-9, abs=1e-12), (given, name)


def test_unphysical_and_inconsistent_points():
    with pytest.raises(scan.OutOfPhaseSpace):
        scan.solve({"E": 1.0, "Eprime": 1.2, "costheta_l": 0.5}, 11)
    with pytest.raises(scan.ScanError):
        scan.solve({"E": 1.0, "Eprime": 0.5}, 11)
    with pytest.raises(scan.ScanError):
        scan.solve({"E": 1.0, "Eprime": 0.5, "costheta_l": 0.5, "omega": 0.4}, 11)


def test_density_jacobian():
    point = scan.solve({"E": 2.0, "Eprime": 1.2, "costheta_l": 0.9}, 11)
    # d(Q2)/d(cos) = -2 p p' at fixed E' for an electron
    p, pp = math.sqrt(4 - scan.LEPTON_MASS[11] ** 2), math.sqrt(1.44 - scan.LEPTON_MASS[11] ** 2)
    assert scan.density_factor(("Eprime", "Q2"), point, 11) == pytest.approx(1 / (2 * p * pp), rel=1e-7)
    assert scan.density_factor(("omega", "costheta_l"), point, 11) == 1.0
    # d(theta in degrees)/d(cos) = -180 / (pi sin theta)
    sin = math.sqrt(1 - 0.81)
    assert scan.density_factor(("Eprime", "theta_l_deg"), point, 11) == pytest.approx(math.pi * sin / 180, rel=1e-7)


def test_scanner_options_are_reported_not_used():
    kept, ignored = scan._strip_scanner_options(
        ["--tune", "T", "--fold", "auto", "--jobs=4", "--qel-bin-fold", "--qel-fold-nr", "80", "--components"])
    assert kept == ["--tune", "T", "--components"]
    assert ignored == [("--fold", "auto"), ("--jobs", "4"), ("--qel-bin-fold", ""), ("--qel-fold-nr", "80")]


def test_batch_file(tmp_path):
    path = tmp_path / "b.ini"
    path.write_text("# comment\n[global]\ntune = GEM21_11a_00_000\nprobe = 11\nfold = auto\n"
                    "[scan A]\ntarget = 1000060120\nfixed = E=0.56\nfixed = costheta_l=0.5\nrange = Eprime:0.5:0.2:4\n"
                    "[scan B]\nfixed = E=1\nrange = omega:0.1:0.3:3\nrange = costheta_l:0.8:0.9:2\n")
    options, sections = scan.read_batch(path)
    assert options["tune"] == ["GEM21_11a_00_000"] and options["fold"] == ["auto"]
    assert sections[0]["fixed"] == ["E=0.56", "costheta_l=0.5"]
    section = scan.Section("B", 1000060120, dict(scan.parse_fixed(t) for t in sections[1]["fixed"]),
                           [scan.Range.parse(t) for t in sections[1]["range"]])
    points = scan.points_of(section, 11, {})
    assert len(points) == 6 and points[1][0] == {"E": 1.0, "omega": 0.1, "costheta_l": 0.9}


def test_end_to_end_against_point_spectrum(tmp_path):
    """Two C12 points: the CSV value is PointSpectrum's d2sigma/dOmega dE' times 2 pi, and a channel scale's
    derivative is the channel over the scale."""
    import jax
    jax.config.update("jax_enable_x64", True)
    from genie_diff_scanner.observables import lepton

    out = tmp_path / "scan.csv"
    scan.main(["--mode", "tune", "--tune", "GEM21_11a_00_000", "--probe", "11", "--target", "1000060120",
               "--observable", "d2", "--diff", "Eprime,costheta_l", "--fixed", "E=0.961", "--fixed", "costheta_l=0.7933533403",
               "--scan", "Eprime:0.7:0.6:2", "--xsec-unit", "nb", "--components", "--accuracy", "1e-2",
               "--param", "RES-EM-XSecScale=1.5", "--jacobian", "RES-EM-XSecScale,MEC-EM-XSecScale", "--output", str(out)])
    with out.open() as stream:
        rows = list(csv.DictReader(line for line in stream if not line.startswith("#")))
    totals = [r for r in rows if r["component"] == "total"]
    assert len(totals) == 2 and all(r["status"] == "ok" for r in rows)
    points = lepton.Points(np.full(2, 0.961), np.full(2, 0.7933533403), np.array([0.7, 0.6]))
    expected = lepton.PointSpectrum("GEM21_11a_00_000", 11, lepton.Target.nucleus(1000060120), points,
                                    accuracy=1e-2).value({"RES-EM-XSecScale": 1.5})
    assert [float(r["value"]) for r in totals] == pytest.approx(expected.total * 2 * np.pi, rel=1e-10)
    res = [r for r in rows if r["component"] == "RES-EM"]
    assert [float(r["d/dRES-EM-XSecScale"]) for r in res] == pytest.approx([float(r["value"]) / 1.5 for r in res], rel=1e-10)
    assert [float(r["d/dRES-EM-XSecScale"]) for r in totals] == pytest.approx([float(r["value"]) / 1.5 for r in res], rel=1e-10)
    assert totals[0]["unit"] == "nb/GeV/1"
