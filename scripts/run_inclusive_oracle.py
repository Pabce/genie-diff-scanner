#!/usr/bin/env python3
"""Run a generic native oracle request in an isolated process."""
import argparse
import json
from pathlib import Path
from genie_diff_scanner.reference.oracle import run_case

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('request', type=Path)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--genie', type=Path, default=Path('/Users/pbarham/opt/genie-dev'))
parser.add_argument('--executable', type=Path, default=root/'out/reference/inclusive_oracle')
parser.add_argument('--resume', action='store_true')
parser.add_argument('--timeout', type=float, default=300)
args = parser.parse_args()
run_case(json.loads(args.request.read_text()), args.output, args.executable,
         args.genie, resume=args.resume, timeout=args.timeout)
