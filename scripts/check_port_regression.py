#!/usr/bin/env python3
"""Checkpointed original-C12 regression, serialized by the root compute lock.

Completed test items can resume only with identical baseline source/test files,
Python and dependency versions. Native physics qualification remains separate.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time
import pytest
import jax
import numpy
from genie_diff_scanner.reference.oracle import atomic_json, canonical, digest_file

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', default='a985447')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    os.chdir(ROOT)
    files = subprocess.check_output(['git', 'ls-tree', '-r', '--name-only', args.baseline,
                                     'src', 'tests', 'config', 'pyproject.toml', 'uv.lock'], text=True).splitlines()
    tests = [f for f in files if f.startswith('tests/test_') and f.endswith('.py')]
    identity = dict(baseline=args.baseline, files={f: digest_file(ROOT/f) for f in files},
                    python=platform.python_version(), jax=jax.__version__, numpy=numpy.__version__,
                    runner=digest_file(__file__))
    digest = hashlib.sha256(canonical(identity).encode()).hexdigest()
    out = args.output.resolve()
    checkpoint = out/'checkpoint.json'
    passed = set()
    if out.exists() and any(out.iterdir()):
        if not args.resume or not checkpoint.exists():
            raise ValueError('Use a fresh directory or explicit matching resume')
        saved = json.loads(checkpoint.read_text())
        if saved['identity_sha256'] != digest:
            raise ValueError('Regression identity changed')
        passed.update(saved['passed'])
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out/'identity.json', identity)
    started, last_progress = time.monotonic(), time.monotonic()
    outcomes = {}
    class Progress:
        total = 0
        def pytest_collection_modifyitems(self, session, config, items):
            self.total = len(items)
            items[:] = [i for i in items if i.nodeid not in passed]
            print(f'\nRegression: {self.total} items, {len(passed)} verified completed, {len(items)} remaining', flush=True)
        def pytest_runtest_logreport(self, report):
            nonlocal last_progress
            if report.when != 'call' and not report.failed:
                return
            outcomes[report.nodeid] = report.outcome
            if report.when == 'call' and report.passed:
                passed.add(report.nodeid)
            else:
                passed.discard(report.nodeid)
            atomic_json(checkpoint, dict(identity_sha256=digest, state='running', passed=sorted(passed),
                                         outcomes=outcomes, elapsed_s=time.monotonic()-started))
            if time.monotonic()-last_progress >= 15 or report.failed:
                print(f'\nRegression progress: {len(passed)}/{self.total} passed; {report.nodeid}: {report.outcome}', flush=True)
                last_progress = time.monotonic()
    lock_path = ROOT/'out/full-port-heavy.lock'
    lock_path.parent.mkdir(exist_ok=True)
    with lock_path.open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock.write(json.dumps(dict(pid=os.getpid(), owner='root', work='original C12 regression')))
        lock.flush()
        print('Acquired single heavy-compute slot for original C12 regression', flush=True)
        code = int(pytest.main(['-q', *tests], plugins=[Progress()]))
        # A fully resumed suite has no remaining items (pytest code 5).
        if code == 5 and passed and not outcomes:
            code = 0
        unchanged = all(digest_file(ROOT/f) == h for f,h in identity['files'].items())
        state = 'passed' if code == 0 and unchanged else 'failed'
        result = dict(identity_sha256=digest, state=state, passed=sorted(passed), outcomes=outcomes,
                      exit_code=code, source_unchanged=unchanged, elapsed_s=time.monotonic()-started)
        atomic_json(checkpoint, result)
        atomic_json(out/'summary.json', result)
        print(f'Regression {state}: {len(passed)} verified items, {result["elapsed_s"]:.2f}s', flush=True)
        return 0 if state == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
