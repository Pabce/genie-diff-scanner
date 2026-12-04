#!/usr/bin/env python3
"""Bounded injected-coefficient/native component-operator comparison.

Fresh processes and immutable per-configuration checkpoints; no PDF or SF
convolution, coefficient construction, or derivative qualification.
"""
from pathlib import Path
import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'out/external-sources/apfel-72bf6ec7c72c923dd2115f2a98c6f593f9c91d2a/src'
PREFIX = ROOT/'out/reference-deps/apfel-3.1.1'
BINARY = ROOT/'out/reference/apfel_zm_operators'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, value):
    tmp = Path(str(p)+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    tmp.replace(p)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args(); out = args.out.resolve(); out.mkdir(parents=True, exist_ok=True)
    files = [Path(__file__), ROOT/'src/genie_diff_scanner/models/apfel_zm_operators.py',
             ROOT/'reference/apfel_zm_operators.f', BINARY,
             PREFIX/'lib/libAPFEL.a', ROOT/'tests/test_apfel_zm_operators.py',
             ROOT/'audit/full-port-execution-2026-10-31/hedis-operators/build-v1/result.json',
             ROOT/'audit/full-port-execution-2026-10-31/hedis/nlo-preparation-v1/apfel-acquisition.json']
    files += [SOURCE/p for p in ('DIS/ComputeDISOperators.f', 'DIS/ComputeChargesDIS.f',
        'DIS/initParametersDIS.f', 'DIS/SetCKM.f', 'Evolution/SetAlphaQCDRef.f',
        'Evolution/a_QCD.f', 'commons/DISOperators.h', 'commons/integralsDIS.h')]
    sources = {str(p): sha(p) for p in files}
    identity = dict(sources=sources, pilot=args.pilot,
        profile='injected_SC5_native_component_operators;no_PDF_SF_or_construction',
        literal_gate='bitwise equality of widened binary32 entries',
        continuous_gate='2e-7 * max(abs(native entry), 1e-14)')
    ip = out/'identity.json'
    if ip.exists():
        assert json.loads(ip.read_text()) == identity
    else:
        save(ip, identity)
    assert json.loads(files[6].read_text())['binary_sha256'] == sha(BINARY)
    stop = threading.Event()

    def pulse():
        while not stop.wait(15):
            print('APFEL operator validation waiting/running; configurations checkpointed', flush=True)

    threading.Thread(target=pulse, daemon=True).start()
    start = time.monotonic()
    try:
        with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            import jax
            jax.config.update('jax_enable_x64', True)
            import jax.numpy as jnp
            import numpy as np
            from genie_diff_scanner.models import apfel_zm_operators as m
            values = (.974, .225, .0037, .224, .973, .041, .0088, .04, .999,
                      .23126, 80.379, 91.1876, 0.)
            nominal = dict(zip(m.PARAMETER_KEYS, values))
            # Synthetic coefficient data test the assembly dependency itself.
            # Terminal slot explicitly matches the fresh zero SC readback.
            coefficients = np.array([
                [-6.44288142, 2.3, .8, .4, -7.15],
                [3.5, -.42, .12, .09, 2.8],
                [-.93, .27, .3, .14, -.7],
                [.028, -.007, .018, .003, .021],
                [1.2e-5, -3.4e-6, 5.6e-6, 2.1e-6, 8.7e-6],
                [-1e-9, 2e-10, 3e-10, 4e-10, -5e-10],
                [.5, .7, .2, .9, .6],
                [-2., -.3, .05, .7, -1.8],
                [0., 0., 0., 0., 0.]], dtype=np.float64)
            cases = []
            for nf, q2 in ((3, .25), (4, 4.), (5, 4.55**2), (6, 100.)):
                for current in ('NC', 'CC'):
                    for target in ('proton', 'neutron'):
                        for sign in (-1, 1):
                            cases.append(dict(nf=nf, q2=q2, alpha_s=.213,
                                current=current, target=target, probe_sign=sign,
                                parameters=nominal, label=f'nf{nf}-{current}-{target}-{sign}'))
            if args.pilot:
                cases = [cases[0], cases[4], cases[-8], cases[-4]]
            else:
                for key in m.PARAMETER_KEYS:
                    p = dict(nominal); p[key] += .071 if key in m.CKM_KEYS else .013
                    if key in ('MassW', 'MassZ'):
                        p['Rho'] = .03
                    cases.append(dict(nf=6, q2=100., alpha_s=.213,
                        current='CC' if key in m.CKM_KEYS else 'NC', target='proton',
                        probe_sign=1, parameters=p, label='varied-'+key))
            reports = []
            for index, case in enumerate(cases):
                key = hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()
                prefix = out/('case-'+key)
                record_file = prefix.with_suffix('.json')
                if record_file.exists():
                    rec = json.loads(record_file.read_text())
                    assert rec['case'] == case
                    assert all(sha(p) == h for p, h in rec['files'].items())
                    assert all(sha(p) == h for p, h in rec['runtime_hashes'].items())
                    reports.append(rec['comparison'])
                    print('Resume operator case', index+1, len(cases), case['label'], flush=True)
                else:
                    assert sources == {str(p): sha(p) for p in files}
                    p = case['parameters']
                    header = [len(coefficients), case['nf'], int(case['current']=='CC'),
                              int(case['target']=='proton'), case['probe_sign'],
                              case['q2'], case['alpha_s'], p['Sin2ThW'],
                              p['MassW'], p['MassZ'], p['Rho'],
                              *[p[k] for k in m.CKM_KEYS]]
                    text = ' '.join(str(x) for x in header)+'\n'
                    text += ''.join(' '.join(format(float(x), '.17g') for x in row)+'\n'
                                    for row in coefficients)
                    input_path = prefix.with_suffix('.stdin'); input_path.write_text(text)
                    native_path = prefix.with_suffix('.native')
                    env = dict(HOME=str(Path.home()), PATH='/usr/bin:/bin', DYLD_PRINT_LIBRARIES='1')
                    print('Fresh operator case', index+1, len(cases), case['label'], flush=True)
                    run = subprocess.run([str(BINARY), str(input_path), str(native_path)],
                        env=env, text=True, capture_output=True, timeout=90)
                    prefix.with_suffix('.stdout').write_text(run.stdout)
                    prefix.with_suffix('.stderr').write_text(run.stderr)
                    if run.returncode:
                        save(prefix.with_suffix('.failure.json'), dict(case=case, returncode=run.returncode))
                        run.check_returncode()
                    lines = [json.loads(line) for line in native_path.read_text().splitlines()]
                    assert lines[0]['nf'] == case['nf'] and lines[0]['rows'] == len(coefficients)
                    rounded = np.array([r['coefficients'] for r in lines[1:]])
                    expected = np.array([r['operators'] for r in lines[1:]]).reshape(len(coefficients),4,14,3)
                    assert np.array_equal(rounded, coefficients.astype(np.float32).astype(np.float64))
                    kwargs = {k: case[k] for k in ('nf','current','target','probe_sign')}
                    pp = {k: jnp.asarray(v,dtype=jnp.float64) for k,v in p.items()}
                    call = lambda c, a, q, par, policy: m.assemble(c,a,q,par,**kwargs,operator_storage=policy)
                    fn = jax.jit(call, static_argnames=('policy',))
                    literal = fn(rounded, case['alpha_s'], case['q2'], pp, 'float32')
                    continuous = fn(rounded, case['alpha_s'], case['q2'], pp, 'continuous')
                    actual = np.asarray(literal.operators); smooth = np.asarray(continuous.operators)
                    exact = np.array_equal(actual, expected)
                    relative = float(np.max(abs(smooth-expected)/np.maximum(abs(expected),1e-14)))
                    difference = float(np.max(abs(actual-expected)))
                    arrays = prefix.with_suffix('.npz')
                    np.savez_compressed(arrays, coefficients=rounded, native=expected,
                                        literal=actual, continuous=smooth)
                    images = [dict(uuid=match.group(1), path=match.group(2))
                        for line in run.stderr.splitlines()
                        if (match := re.match(r'dyld\[\d+\]: <([^>]+)> (/.+)',line))]
                    assert images
                    runtime = {im['path']:sha(im['path']) for im in images if Path(im['path']).is_file()}
                    comparison = dict(label=case['label'], values=actual.size, literal_bitexact=exact,
                        literal_max_absolute=difference, continuous_max_scaled=relative,
                        value_status=int(literal.value_status), gradient_status=int(literal.gradient_status))
                    rec = dict(case=case, comparison=comparison, runtime_images=images,
                        runtime_hashes=runtime, files={str(p):sha(p) for p in
                            (input_path,native_path,arrays,prefix.with_suffix('.stdout'),prefix.with_suffix('.stderr'))})
                    save(record_file, rec); reports.append(comparison)
                    print('Operator checkpoint', case['label'], comparison, flush=True)
                    save(out/'progress.json', reports)
                    assert exact and relative < 2e-7 and int(literal.value_status) == 0, comparison
                    jax.clear_caches()
                check = reports[-1]
                assert (check['literal_bitexact'] and check['continuous_max_scaled'] < 2e-7
                        and check['value_status'] == 0), check
                fcntl.flock(lock, fcntl.LOCK_UN); time.sleep(2)
                fcntl.flock(lock, fcntl.LOCK_EX)
            assert sources == {str(p):sha(p) for p in files}
            save(out/'summary.json', dict(passed=True, configurations=len(reports),
                values=sum(r['values'] for r in reports), reports=reports,
                identity=identity, seconds=time.monotonic()-start,
                scope='Injected native SC coefficient dependency, per-component operator values only; no SC construction/PDF/SF/gradient qualification'))
    finally:
        stop.set()


if __name__ == '__main__':
    main()
