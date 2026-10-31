#!/usr/bin/env python3
"""Build the development-only leptonic adapter with recorded native flags."""
import json
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1]
command = json.loads((root / "out/reference/build-command.json").read_text())
command = [word.replace("/reference/export_genie_runtime.cxx", "/reference/leptonic.cxx")
           .replace("/out/reference/export_genie_runtime", "/out/reference/leptonic") for word in command]
print("Building development-only leptonic oracle", flush=True)
subprocess.run(command, check=True)
(root / "out/reference/leptonic-build-command.json").write_text(json.dumps(command, indent=2) + "\n")
