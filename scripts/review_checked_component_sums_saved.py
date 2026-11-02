"""Reconstruct checked-sum wrapper evidence from saved arrays without JAX/native."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
read = lambda path: json.loads(Path(path).read_text())


def review(out):
    summary = read(out/'summary.json')
    fixture = read(out/'fixture.json')
    identity = summary['identity']
    assert summary['passed'] and summary['native_configurations_launched'] == 0
    assert identity['fixture_sha256'] == sha(out/'fixture.json')
    assert identity['worker_sha256'] == sha(ROOT/'scripts/checked_component_sum_worker.py')
    assert identity['validator_sha256'] == sha(ROOT/'scripts/validate_checked_component_sums.py')
    assert identity['tests_sha256'] == sha(ROOT/'tests/test_checked_composition.py')
    assert fixture['gates'] == dict(operator_relative=2e-11, native_relative=1e-7, absolute=1e-30)
    for path, expected in fixture['source_sha256'].items():
        assert sha(ROOT/path) == expected, path
    for path, expected in summary['output_sha256'].items():
        assert sha(out/(path+'.json')) == expected, path
    worker = read(out/'worker-controller-receipt.json')
    assert worker['identity'] == identity and worker['returncode'] == 0
    assert worker['standalone_receipt_sha256'] == sha(out/'standalone-receipt.json')
    assert worker['stdout_sha256'] == sha(out/'worker.stdout.log')
    assert worker['stderr_sha256'] == sha(out/'worker.stderr.log')
    bridge_path = out/'bookkeeping-resume-bridge.json'
    bridge = read(bridge_path) if bridge_path.exists() else None
    if bridge:
        assert bridge['new_worker_sha256'] == identity['worker_sha256']
        assert bridge['new_validator_sha256'] == identity['validator_sha256']
        assert bridge['old_worker_sha256'] == sha(out/'worker-before-bookkeeping-repair.py')
        assert bridge['old_validator_sha256'] == sha(out/'validator-before-bookkeeping-repair.py')
        assert bridge['fixture_sha256'] == identity['fixture_sha256']
        assert bridge['failed_receipt_sha256'] == sha(out/'worker-failure-001.json')
        assert bridge['targeted_tests_receipt_sha256'] == sha(out/'targeted-tests.json')
        failure = read(out/'worker-failure-001.json')
        assert failure['returncode'] != 0
        assert failure['stdout_sha256'] == sha(out/'worker.stdout.log.attempt-001')
        assert failure['stderr_sha256'] == sha(out/'worker.stderr.log.attempt-001')
        assert 'last axis must be contiguous' in (out/'worker.stderr.log.attempt-001').read_text()
        for path, expected in bridge['reused_checkpoint_sha256'].items():
            assert sha(out/path) == expected
    tests = read(out/'targeted-tests.json')
    test_identity = dict(identity)
    if bridge:
        test_identity.update(worker_sha256=bridge['old_worker_sha256'], validator_sha256=bridge['old_validator_sha256'])
    assert tests['identity'] == test_identity and tests['returncode'] == 0
    assert tests['stdout_sha256'] == sha(out/'targeted-tests.stdout.log')
    assert tests['legacy_test_sha256'] == sha(ROOT/'tests/test_composition.py')
    assert '25 passed' in (out/'targeted-tests.stdout.log').read_text()
    expected_worker_identity = {key:identity[key] for key in ('fixture_sha256', 'worker_sha256')}
    def checkpoint(name):
        saved = read(out/(name+'.json'))
        if saved['identity'] != expected_worker_identity:
            assert bridge and saved['identity'] == dict(expected_worker_identity, worker_sha256=bridge['old_worker_sha256'])
            assert bridge['reused_checkpoint_sha256'][name+'.json'] == sha(out/(name+'.json'))
        return saved['result']
    value = checkpoint('values')
    jac = checkpoint('full-jacobian')
    jvp = checkpoint('jvp')
    vjp = checkpoint('vjp')
    jit = checkpoint('outer-jit-numeric')
    def close(actual, expected, rtol=2e-11):
        a, b = np.asarray(actual), np.asarray(expected)
        assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
        np.testing.assert_allclose(a, b, rtol=rtol, atol=1e-30)
    values = np.asarray(value['values'])
    assert values.shape == (2,59)
    assert np.asarray(value['value_status']).shape == values.shape
    assert np.asarray(value['gradient_status']).shape == values.shape
    assert np.asarray(value['errors']).shape == values.shape
    assert np.all(np.asarray(value['value_status']) <= 1) and np.all(np.asarray(value['gradient_status']) <= 1)
    close(values.sum(axis=0), value['total'])
    assert all(metric['bitwise_equal'] for metric in value['metrics'].values())
    native_meta = fixture['saved_native']
    assert sha(native_meta['receipt']) == native_meta['receipt_sha256']
    assert sha(native_meta['archive']) == native_meta['archive_sha256']
    receipt = read(native_meta['receipt'])
    assert receipt['output_sha256'] == native_meta['archive_sha256']
    assert receipt['request']['identity'] == native_meta['native_identity'] and not receipt['request']['overrides']
    native = json.loads(gzip.decompress(Path(native_meta['archive']).read_bytes()))
    assert native[0]['target'] == 1000010010 and native[0]['probe'] == -12
    assert native[0]['tune'] == 'GVLE18_01a_00_000' and native[0]['generator_list'] == 'Default'
    assert [row['energy'] for row in native[1:]] == fixture['energies']
    golden = np.maximum(np.asarray([row['components'] for row in native[1:]]).T, 0.)
    np.testing.assert_array_equal(golden, fixture['native_values'])
    close(values, golden, rtol=1e-7)
    native_relative = float(np.max(abs(values-golden)/np.maximum(abs(golden),1e-30)))
    assert native_relative == value['native_relative'] == summary['native_relative']
    matrix = np.asarray(jac['checked'])
    assert matrix.shape == (59,7)
    np.testing.assert_array_equal(matrix, jac['legacy'])
    assert jac['metrics']['bitwise_equal']
    close(jit['values'], values)
    assert np.asarray(jvp['coordinate_basis']).shape == (7,59)
    close(np.asarray(jvp['coordinate_basis']).T, matrix)
    close(jvp['directional'], matrix@jvp['direction'])
    assert all(metric['bitwise_equal'] for metric in jvp['metrics'])
    assert np.asarray(vjp['point_basis']).shape == (59,7)
    close(vjp['point_basis'], matrix)
    close(vjp['signed_pullback'], matrix.T@vjp['signed_cotangent'])
    assert vjp['all_basis_bitwise_equal'] and vjp['metrics']['bitwise_equal']
    standalone = read(out/'standalone-receipt.json')
    assert standalone['identity'] == expected_worker_identity and standalone['python_isolated'] and standalone['x64']
    assert standalone['cwd'] == standalone['environment']['HOME']
    assert set(standalone['environment']) <= {'PATH','HOME','TMPDIR','JAX_ENABLE_X64','XLA_PYTHON_CLIENT_PREALLOCATE','LC_CTYPE','__CF_USER_TEXT_ENCODING','TF_CPP_MIN_LOG_LEVEL','TPU_SKIP_MDS_QUERY'}
    # JAX adds these two defaults after the worker's pre-import environment assertion.
    assert standalone['environment'].get('TF_CPP_MIN_LOG_LEVEL') == '1'
    assert standalone['environment'].get('TPU_SKIP_MDS_QUERY') == '1'
    assert not any(standalone[key] for key in ('forbidden_attempts','forbidden_reads','process_events','native_modules'))
    for path in standalone['opened_paths']:
        assert '/genie-dev/' not in path and '/genie-xsec-scan/' not in path and '/reference/' not in path
        if '/audit/' in path:
            assert path.startswith(str(out)+'/')
    for path in standalone['loaded_images']:
        assert not any(part in path for part in ('/genie-dev/','/Cellar/root/','/opt/root/','libLHAPDF','libAPFEL'))
        assert not Path(path).name.startswith(('libGFw','libGPh'))
    assert {str(Path(path).relative_to(ROOT)):h for path,h in standalone['source_sha256'].items()} == fixture['source_sha256']
    result = dict(passed=True, numpy_saved_array_reconstruction=True, production_kernels_imported=False,
        native_processes_launched=0, components=2, energies=59, coordinates=7, point_basis_vjps=59,
        native_relative=native_relative, operator_bitwise_equal=True, numeric_outer_jit_within_original_gate=True,
        preserved_bookkeeping_failure=bool(bridge), summary_sha256=sha(out/'summary.json'), reviewer_sha256=sha(__file__),
        full_tune_qualified=False)
    temporary = out/'saved-evidence-review.json.tmp'
    temporary.write_text(json.dumps(result,indent=2)+'\n')
    temporary.replace(out/'saved-evidence-review.json')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    review(parser.parse_args().output.resolve())
