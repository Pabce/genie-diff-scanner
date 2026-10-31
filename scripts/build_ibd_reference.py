#!/usr/bin/env python3
"""Build the development-only inverse-beta-decay oracle."""
import json
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1]
command = json.loads((root / "out/reference/build-command.json").read_text())
command = [s.replace("/reference/export_genie_runtime.cxx", "/reference/ibd.cxx")
            .replace("/out/reference/export_genie_runtime", "/out/reference/ibd") for s in command]
print("Building native IBD reference adapter", flush=True)
subprocess.run(command, check=True)
(root / "out/reference/ibd-build-command.json").write_text(json.dumps(command, indent=2) + "\n")
