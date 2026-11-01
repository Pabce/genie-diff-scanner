#!/usr/bin/env python3
"""Build the statically linked APFEL component-operator observer."""
from pathlib import Path
import fcntl
import hashlib
import json
import subprocess
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'out/external-sources/apfel-72bf6ec7c72c923dd2115f2a98c6f593f9c91d2a/src'
PREFIX = ROOT/'out/reference-deps/apfel-3.1.1'
OUT = ROOT/'audit/full-port-execution-2026-10-31/hedis-operators/build-v1'
OUT.mkdir(parents=True, exist_ok=True)
BINARY = ROOT/'out/reference/apfel_zm_operators'
command = ['/opt/homebrew/bin/gfortran', '-O2', '-I'+str(SOURCE/'commons'),
           str(ROOT/'reference/apfel_zm_operators.f'),
           str(PREFIX/'lib/libAPFEL.a'),
           '/opt/homebrew/opt/lhapdf/lib/libLHAPDF.dylib', '-lc++',
           '-o', str(BINARY)]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
stop = threading.Event()


def pulse():
    while not stop.wait(15):
        print('APFEL component observer build waiting/running', flush=True)


threading.Thread(target=pulse, daemon=True).start()
try:
    with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        print('Building APFEL component observer', flush=True)
        start = time.monotonic()
        run = subprocess.run(command, text=True, capture_output=True)
        (OUT/'stdout.log').write_text(run.stdout)
        (OUT/'stderr.log').write_text(run.stderr)
        record = dict(command=command, returncode=run.returncode,
            seconds=time.monotonic()-start, source_sha256=sha(ROOT/'reference/apfel_zm_operators.f'),
            archive_sha256=sha(PREFIX/'lib/libAPFEL.a'))
        if run.returncode == 0:
            record.update(binary_sha256=sha(BINARY),
                linked_libraries=subprocess.check_output(['otool', '-L', str(BINARY)], text=True))
        (OUT/'result.json').write_text(json.dumps(record, indent=2)+'\n')
        print(json.dumps(record), flush=True)
        run.check_returncode()
finally:
    stop.set()
