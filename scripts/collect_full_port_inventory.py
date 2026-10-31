#!/usr/bin/env python3
"""Create/resume the P00 ledger; optionally resolve tune registries in isolation.

Run in the pinned GENIE environment for --native-tune / --all-native-tunes.
This does not execute a physics model or promote any capability.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

from diff_xsec.inventory.ledger import (capability_ledger, identity, sha256,
    source_parameter_ledger, summarize, tune_candidates, verify_planning_identity,
    xml_parameter_ledger)
from diff_xsec.inventory.native import atomic_json, atomic_gzip_json, collect_native, import_native

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--genie", type=Path, default=Path("/Users/pbarham/opt/genie-dev"))
    parser.add_argument("--planning", type=Path, default=ROOT / "audit/full-port-plan-2026-10-31")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--native-tune", action="append", default=[])
    parser.add_argument("--all-native-tunes", action="store_true")
    parser.add_argument("--native-timeout", type=int, default=120)
    args = parser.parse_args()
    genie, out = args.genie.resolve(), args.output.resolve()
    planning = json.loads((args.planning / "inventory.json").read_text())
    planning_hashes = json.loads((args.planning / "source-hashes.json").read_text())
    assignments = json.loads((args.planning / "work-packages.json").read_text())["candidates"]
    commit = subprocess.check_output(["git", "-C", str(genie), "rev-parse", "HEAD"], text=True).strip()
    if commit != planning["genie_commit"]:
        parser.error("GENIE commit differs from the pinned planning reference")
    print("Verifying planning source and XML identities", flush=True)
    checked = verify_planning_identity(genie, planning_hashes)
    print(f"Verified {checked} source/XML files; extracting source reads and XML declarations", flush=True)
    reads, read_hashes = source_parameter_ledger(genie)
    declarations, failures, xml_hashes = xml_parameter_ledger(genie)
    reference = dict(genie=str(genie), commit=commit, planning_hashes=planning_hashes,
                     source_read_hashes=read_hashes, xml_hashes=xml_hashes)
    identity_hash = identity(reference)
    if out.exists() and (out / "reference.json").exists():
        if not args.resume or json.loads((out / "reference.json").read_text())["identity"] != identity_hash:
            parser.error("Use matching --resume or a fresh output directory")
    elif out.exists() and any(out.iterdir()):
        parser.error("Output contains unreceipted artifacts; use a fresh directory")
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / "reference.json", dict(identity=identity_hash, **reference,
        worktree_status=subprocess.check_output(["git", "-C", str(genie), "status", "--short"], text=True)))
    capabilities, tunes = capability_ledger(genie, assignments), tune_candidates(planning)
    atomic_json(out / "capabilities.json", capabilities)
    atomic_gzip_json(out / "source-reads.json.gz", reads)
    atomic_gzip_json(out / "xml-declarations.json.gz", declarations)
    atomic_json(out / "xml-parse-failures.json", failures)
    summary = summarize(reads, declarations, capabilities, tunes)
    native_tunes = {row["id"] for row in tunes} if args.all_native_tunes else set(args.native_tune)
    unknown = native_tunes - {row["id"] for row in tunes}
    if unknown:
        parser.error(f"Unknown tune candidates: {sorted(unknown)}")
    binary = ROOT / "out/reference/export_genie_catalogue"
    if native_tunes:
        if Path(os.environ.get("GENIE", "/missing")).resolve() != genie:
            parser.error("Source the pinned GENIE setup before requesting native resolution")
        if not binary.is_file():
            parser.error("Build out/reference/export_genie_catalogue with scripts/build_reference.py first")
        # This snapshot owns the pinned GENIE config tree and its native tune
        # overlays. Refuse unrecorded user/reweight overlays instead of pretending
        # the root-tree hashes identify their effective registry values.
        for variable in ("GXMLPATH", "GXMLPATHS", "GALGCONF"):
            for entry in re.split(r"[:;,]", os.environ.get(variable, "")):
                if entry and Path(os.path.expandvars(entry)).expanduser().resolve() != genie / "config":
                    parser.error(f"{variable} contains an untracked overlay; snapshot its sources before native export")
        if os.environ.get("GENIE_REWEIGHT") or os.environ.get("GUSERPHYSOPT"):
            parser.error("Reweight/user physics overlays are outside this pinned configuration snapshot")
        names = {Path(p).name for p in xml_hashes}
        names.update(e["filename"] for e in planning["master_entries"])
        names_file = out / "xml-names.txt"
        names_file.write_text("\n".join(sorted(names)) + "\n")
        runtime = dict(reference_identity=identity_hash, binary_sha256=sha256(binary),
                       adapter_sources={str(p.relative_to(ROOT)): sha256(p) for p in
                           [ROOT / "reference/export_genie_catalogue.cxx", ROOT / "reference/catalogue_json.h"]},
                       libraries={str(p.resolve()): sha256(p) for p in sorted((genie / "lib").glob("*"))
                                  if p.is_file() and p.suffix in (".dylib", ".so")},
                       environment={k: os.environ.get(k) for k in
                           ("GENIE", "GXMLPATH", "GXMLPATHS", "GALGCONF", "GENIE_REWEIGHT", "GUSERPHYSOPT", "GENIE_PDG_TABLE", "DYLD_LIBRARY_PATH")})
        if (out / "runtime.json").exists() and json.loads((out / "runtime.json").read_text()) != runtime:
            parser.error("Native runtime identity changed; use a fresh output directory")
        atomic_json(out / "runtime.json", runtime)
        for index, tune in enumerate(sorted(native_tunes), 1):
            print(f"Native configuration progress {index}/{len(native_tunes)}", flush=True)
            collect_native(binary, tune, "Default", out / "native" / tune, identity(runtime),
                           names_file, timeout=args.native_timeout)
    for index, row in enumerate(tunes, 1):
        directory = out / "native" / row["id"]
        if not (directory / "receipt.json").exists():
            continue
        receipt = json.loads((directory / "receipt.json").read_text())
        # Verify checkpoints again when importing even if this tune was not
        # requested in the current invocation.
        for name, digest in receipt["outputs"].items():
            if sha256(directory / name) != digest:
                raise ValueError(f"Corrupt native output: {directory / name}")
        row.update(configuration_state=receipt["state"], receipt=str((directory / "receipt.json").relative_to(out)))
        if receipt["state"] == "native_registry_resolved":
            if index == 1 or index % 10 == 0 or index == len(tunes):
                print(f"Importing native registry provenance {index}/{len(tunes)}", flush=True)
            info = import_native(directory)
            row["registry_summary"] = dict(counts=info["counts"],
                resolution_failures=info["resolution_failures"],
                unresolved_configured_references=info["unresolved_configured_references"],
                configured_generator_lists=info["configured_generator_lists"])
            if info["unresolved_configured_references"]:
                row["blockers"].append("Native declarative graph contains unresolved configured references.")
        else:
            row["blockers"].append(receipt["reason"])
    atomic_json(out / "tunes.json", tunes)
    from collections import Counter
    summary["native_configuration_states"] = dict(Counter(r["configuration_state"] for r in tunes))
    summaries = [r["registry_summary"] for r in tunes if "registry_summary" in r]
    summary["native_parameter_occurrences"] = sum(s["counts"]["occurrences"] for s in summaries)
    summary["declarative_generator_list_graphs"] = sum(s["configured_generator_lists"] for s in summaries)
    summary["default_graphs_with_unresolved_references"] = sum(bool(s["unresolved_configured_references"]) for s in summaries)
    atomic_json(out / "summary.json", summary)
    atomic_json(out / "processing-identity.json", {str(p.relative_to(ROOT)): sha256(p) for p in
        [Path(__file__), *sorted((ROOT / "src/diff_xsec/inventory").glob("*.py")), ROOT / "src/diff_xsec/parameters/catalogue.py"]})
    atomic_json(out / "manifest.json", {str(p.relative_to(out)): sha256(p) for p in sorted(out.rglob("*"))
        if p.is_file() and p.name != "manifest.json"})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
