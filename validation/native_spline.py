"""Make a GENIE total-cross-section reference with the local build, optionally
at perturbed XML parameters.

    python validation/native_spline.py G18_10a_02_11a --probe 14 --target 1000060120 \
        --list CCQE --out out/native/g18_10a/ccqe_c12 [--set QEL-Ma=1.05 --set CKM-Vud=0.98]

This runs ``gmkspl`` and reduces its XML with extract_spline_reference.py.

Two things GENIE does that are easy to get wrong:

* The usual environment script sets ``GXMLPATH=$GENIE/config``. GENIE searches
  GXMLPATH before the tune directories, so the root CommonParam.xml then
  shadows the tune's own copy and tuned values are silently ignored. This
  helper always clears GXMLPATH.
* Parameter overrides are applied by copying the XML file the tune resolves to
  into a private directory, editing the value there, and passing that
  directory with ``--xml-path``, which GENIE searches first.

A run with ``--set`` is the cheap native check of parameter wiring: compare it
with this library's total at the same perturbed values.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from genie_diff_scanner.tunes.resolve import resolve_tune  # noqa: E402

SETUP = os.environ.get("GENIE_DIFF_SCANNER_GENIE_SETUP", "/Users/pbarham/opt/genie-dev/setup_m5.sh")


def write_overrides(tune, overrides, directory, files=("CommonParam.xml",)):
    """Copy the tune's resolved XML files into `directory` with values replaced.

    `overrides` maps an XML key to a number. Each key must occur in one of
    `files` (basenames, searched in order); every occurrence in that file is
    replaced. Returns {key: basename}.
    """
    directory.mkdir(parents=True, exist_ok=True)
    texts, where = {}, {}
    for key, value in overrides.items():
        pattern = re.compile(r'(<param\s+type\s*=\s*"(?:double|int)"\s+name\s*=\s*"%s"\s*>)([^<]*)(</param>)'
                             % re.escape(key))
        for basename in files:
            if basename not in texts:
                texts[basename] = tune.file(basename).read_text(encoding="latin-1")
            new, count = pattern.subn(lambda m: f"{m.group(1)} {value!r} {m.group(3)}", texts[basename])
            if count:
                texts[basename] = new
                where[key] = basename
                break
        else:
            raise KeyError(f"{key} not found in {files} for tune {tune.name}")
    for basename in set(where.values()):
        (directory / basename).write_text(texts[basename], encoding="latin-1")
    return where


def native_spline(tune_name, probe, target, generator_list, out_dir, *, overrides=None,
                  override_files=("CommonParam.xml",), emax=20.0, knots=30, timeout=3000,
                  emin=0.2, points=41, xml_dir=None):
    """Run gmkspl and return the path of the reduced JSON reference.

    ``xml_dir`` is a directory of already edited XML files passed with
    ``--xml-path``; it replaces ``overrides``.
    """
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    reduced = out_dir / "reference.json"
    record = dict(tune=tune_name, probe=probe, target=target, generator_list=generator_list,
                  overrides=overrides or {}, emax=emax, knots=knots)
    if xml_dir is not None:
        record["xml_files"] = {p.name: p.stat().st_size for p in sorted(Path(xml_dir).glob("*.xml"))}
    receipt = out_dir / "request.json"
    if reduced.is_file() and receipt.is_file() and json.loads(receipt.read_text()) == record:
        return reduced
    xml_path = ""
    if xml_dir is not None:
        xml_path = f"--xml-path {Path(xml_dir).resolve()}"
    elif overrides:
        tune = resolve_tune(tune_name)
        write_overrides(tune, overrides, out_dir / "xml", override_files)
        xml_path = f"--xml-path {out_dir / 'xml'}"
    command = (f"source {SETUP} >/dev/null 2>&1; unset GXMLPATH; cd {out_dir}; "
               f"gmkspl -p {probe} -t {target} -n {knots} -e {emax} --tune {tune_name} "
               f"--event-generator-list {generator_list} {xml_path} -o spline.xml > gmkspl.log 2>&1")
    started = time.time()
    subprocess.run(["bash", "-c", command], check=True, timeout=timeout)
    subprocess.run([sys.executable, str(REPO / "validation/extract_spline_reference.py"),
                    str(out_dir / "spline.xml"), str(reduced), "--probes", str(probe),
                    "--targets", str(target), "--emin", str(emin), "--emax", str(emax),
                    "--points", str(points)], check=True)
    record_time = dict(record, seconds=round(time.time() - started, 1))
    receipt.write_text(json.dumps(record))
    (out_dir / "timing.json").write_text(json.dumps(record_time))
    return reduced


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("tune")
    ap.add_argument("--probe", type=int, required=True)
    ap.add_argument("--target", type=int, required=True)
    ap.add_argument("--list", required=True, help="event generator list, e.g. Default, CCQE, RES, CCDIS")
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--file", action="append", default=[], help="extra XML basenames to search for --set keys")
    ap.add_argument("--emax", type=float, default=20.0)
    args = ap.parse_args()
    overrides = {k: float(v) for k, v in (item.split("=", 1) for item in args.set)}
    files = ("CommonParam.xml", *args.file)
    path = native_spline(args.tune, args.probe, args.target, args.list, args.out,
                         overrides=overrides or None, override_files=files, emax=args.emax)
    print(path)


if __name__ == "__main__":
    main()
