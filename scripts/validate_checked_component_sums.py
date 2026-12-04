"""Bounded resumable wrapper-only replay of saved GVLE H1 evidence.

No native binaries, new native configurations, events or remote operations.
"""
import argparse
from contextlib import contextmanager
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'audit/full-port-execution-2026-10-31/component-flux-mixtures/validation-v3'
sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
digest = lambda data: hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def atomic(path, data):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


@contextmanager
def unit(label):
    stop = threading.Event()
    started = time.monotonic()
    def report():
        while not stop.wait(20):
            print(f'Checked sum {label}: active/waiting, elapsed {time.monotonic()-started:.0f}s', flush=True)
    thread = threading.Thread(target=report, daemon=True)
    thread.start()
    try:
        with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
            print('Waiting for heavy slot: checked sum '+label, flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
            print('Acquired heavy slot: checked sum '+label, flush=True)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
    finally:
        stop.set();thread.join()
    print('Released heavy slot: checked sum '+label+'; 2s fair handoff', flush=True)
    time.sleep(2)


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    fixture_path = out/'fixture.json'
    original = json.loads((SOURCE/'fixture.json').read_text())
    for path, expected in original['processing_sources'].items():
        assert sha(ROOT/path) == expected, path
    # Select the one canonical nominal receipt, retaining its gzip identity.
    nominal = []
    for path in sorted((SOURCE/'native/cache').glob('*.json')):
        receipt = json.loads(path.read_text())
        if not receipt['request']['overrides']:
            nominal.append((path, receipt))
    assert len(nominal) == 1
    path, receipt = nominal[0]
    archive = path.with_suffix('.json.gz')
    assert sha(archive) == receipt['output_sha256']
    rows = json.loads(gzip.decompress(archive.read_bytes()))
    assert rows[0]['tune'] == 'GVLE18_01a_00_000' and rows[0]['generator_list'] == 'Default'
    energies = [row['energy'] for row in rows[1:]]
    assert len(energies) == 59
    native = [[max(row['components'][i], 0.) for row in rows[1:]] for i in range(2)]
    source_hashes = dict(original['processing_sources'])
    source_hashes['src/genie_diff_scanner/core/checked_composition.py'] = sha(ROOT/'src/genie_diff_scanner/core/checked_composition.py')
    fixture = dict(ibd_spec=original['ibd_spec'], nue_spec=original['nue_spec'], inner_order=original['inner_order'],
        energies=energies, native_values=native, source_sha256=source_hashes,
        saved_source_fixture=dict(path=str(SOURCE/'fixture.json'), sha256=sha(SOURCE/'fixture.json')),
        saved_native=dict(receipt=str(path), receipt_sha256=sha(path), archive=str(archive), archive_sha256=sha(archive),
                          native_identity=receipt['request']['identity']),
        gates=dict(operator_relative=2e-11, native_relative=1e-7, absolute=1e-30),
        scope='Wrapper invariance only: existing bounded GVLE anti-nue H1 two-channel recipe; no new native qualification')
    if fixture_path.exists():
        assert json.loads(fixture_path.read_text()) == fixture, 'Inputs changed; use a fresh versioned output'
    else:
        atomic(fixture_path, fixture)
    worker = ROOT/'scripts/checked_component_sum_worker.py'
    identity = dict(fixture_sha256=sha(fixture_path), worker_sha256=sha(worker),
        validator_sha256=sha(__file__), tests_sha256=sha(ROOT/'tests/test_checked_composition.py'))
    def compatible(saved):
        if saved == identity:
            return True
        bridge = json.loads((out/'bookkeeping-resume-bridge.json').read_text())
        assert bridge['new_worker_sha256'] == identity['worker_sha256']
        assert bridge['new_validator_sha256'] == identity['validator_sha256']
        assert bridge['fixture_sha256'] == identity['fixture_sha256']
        assert sha(out/'worker-before-bookkeeping-repair.py') == bridge['old_worker_sha256']
        assert sha(out/'validator-before-bookkeeping-repair.py') == bridge['old_validator_sha256']
        return saved == dict(identity, worker_sha256=bridge['old_worker_sha256'],
                             validator_sha256=bridge['old_validator_sha256'])
    test_receipt = out/'targeted-tests.json'
    if test_receipt.exists():
        saved = json.loads(test_receipt.read_text())
        assert compatible(saved['identity']) and saved['returncode'] == 0
        assert saved['stdout_sha256'] == sha(out/'targeted-tests.stdout.log')
    else:
        with unit('focused contracts'):
            with (out/'targeted-tests.stdout.log').open('w') as log:
                command = [str(ROOT/'.venv/bin/python'), '-m', 'pytest', '-q',
                           'tests/test_checked_composition.py', 'tests/test_composition.py']
                result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        atomic(test_receipt, dict(identity=identity, returncode=result.returncode, command=command,
            stdout_sha256=sha(out/'targeted-tests.stdout.log'),
            legacy_test_sha256=sha(ROOT/'tests/test_composition.py')))
        assert result.returncode == 0
    worker_receipt = out/'worker-controller-receipt.json'
    if worker_receipt.exists():
        saved = json.loads(worker_receipt.read_text())
        assert compatible(saved['identity']) and saved['returncode'] == 0
        assert saved['standalone_receipt_sha256'] == sha(out/'standalone-receipt.json')
        print('Resumed hash-verified complete standalone worker', flush=True)
    else:
        # Retain prior failure logs before a resume from worker checkpoints.
        for name in ('worker.stdout.log', 'worker.stderr.log'):
            prior = out/name
            if prior.exists():
                i = 1
                while (out/(name+f'.attempt-{i:03d}')).exists():
                    i += 1
                prior.rename(out/(name+f'.attempt-{i:03d}'))
        with tempfile.TemporaryDirectory(prefix='checked-sums-') as temporary:
            home = Path(temporary).resolve()
            environment = dict(PATH='/usr/bin:/bin', HOME=str(home), TMPDIR=str(home), JAX_ENABLE_X64='1',
                               XLA_PYTHON_CLIENT_PREALLOCATE='false')
            command = [str(ROOT/'.venv/bin/python'), '-I', str(worker), str(fixture_path), str(out)]
            with unit('guarded values and operators'):
                with (out/'worker.stdout.log').open('w') as stdout, (out/'worker.stderr.log').open('w') as stderr:
                    result = subprocess.run(command, cwd=home, env=environment, stdout=stdout, stderr=stderr)
        receipt = dict(identity=identity, returncode=result.returncode, command=command,
            stdout_sha256=sha(out/'worker.stdout.log'), stderr_sha256=sha(out/'worker.stderr.log'))
        if result.returncode == 0:
            receipt['standalone_receipt_sha256'] = sha(out/'standalone-receipt.json')
            atomic(worker_receipt, receipt)
        else:
            number = len(list(out.glob('worker-failure-*.json')))+1
            atomic(out/f'worker-failure-{number:03d}.json', receipt)
        assert result.returncode == 0, 'Worker failed; inspect preserved stderr and resume verified checkpoints'
    outputs = {name:sha(out/(name+'.json')) for name in
               ('values', 'outer-jit-numeric', 'full-jacobian', 'jvp', 'vjp', 'standalone-receipt')}
    value = json.loads((out/'values.json').read_text())['result']
    atomic(out/'summary.json', dict(passed=True, identity=identity, output_sha256=outputs,
        energies=59, components=2, selected_coordinates=7, point_basis_vjps=59, coordinate_basis_jvps=7,
        native_configurations_launched=0, native_relative=value['native_relative'],
        qualification='Existing bounded recipe only; wrapper status propagation/invariance, no added physics/tune closure'))
    print('Checked component sum validation complete: no native calls; saved native baseline and all operators pass', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    main(parser.parse_args().output.resolve())
