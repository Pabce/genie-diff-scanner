#!/usr/bin/env python3
"""Continuous geometric log-coordinate RSL qualification; not literal tables."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import apfel_grid as grid, apfel_zm_log_convolution as conv

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT/'audit/full-port-execution-2026-10-31/hedis/apfel-zm-convolution-split-diagnostic-v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def main(lock):
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    out = parser.parse_args().output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    identity = read(PILOT/'identity.json')
    assert identity == {p:sha(p) for p in identity}
    identity[str(Path(__file__))] = sha(__file__)
    module = ROOT/'src/genie_diff_scanner/models/apfel_zm_log_convolution.py'
    identity[str(module)] = sha(module)
    binary = PILOT/'convolution-native'
    identity[str(binary)] = sha(binary)
    assert sha(binary) == read(PILOT/'build.json')['binary_sha256']
    if (out/'identity.json').exists():
        assert read(out/'identity.json') == identity
    else:
        save(out/'identity.json', identity)

    def release():
        fcntl.flock(lock, fcntl.LOCK_UN)
        time.sleep(2)
        fcntl.flock(lock, fcntl.LOCK_EX)

    def native(xmin, topology):
        indices = [(g,a) for g,n in enumerate(topology.intervals,1) for a in range(n)]
        text = ''.join(f'{g} {a} 1e-9\n' for g,a in indices)
        key = hashlib.sha256((repr(float(xmin))+'\n'+text).encode()).hexdigest()
        stem = out/('native-'+key)
        if stem.with_suffix('.json').exists():
            rec = read(stem.with_suffix('.json'))
            assert rec['xmin'] == float(xmin)
            assert stem.with_suffix('.stdin').read_text() == text
            assert rec['stdin_sha256'] == sha(stem.with_suffix('.stdin'))
            assert rec['stdout_sha256'] == sha(stem.with_suffix('.stdout'))
        else:
            stem.with_suffix('.stdin').write_text(text)
            env = dict(HOME=str(Path.home()), PATH='/usr/bin:/bin', DYLD_PRINT_LIBRARIES='1')
            run = subprocess.run([str(binary), repr(float(xmin))], input=text, text=True,
                                 capture_output=True, env=env, timeout=120)
            stem.with_suffix('.stdout').write_text(run.stdout)
            stem.with_suffix('.stderr').write_text(run.stderr)
            run.check_returncode()
            images = [dict(uuid=m.group(1),path=m.group(2)) for line in run.stderr.splitlines()
                      if (m:=re.match(r'dyld\[\d+\]: <([^>]+)> (/.+)',line))]
            assert images
            save(stem.with_suffix('.json'), dict(xmin=float(xmin), tolerance=1e-9,
                 indices=indices, stdin_sha256=sha(stem.with_suffix('.stdin')),
                 stdout_sha256=sha(stem.with_suffix('.stdout')), image_UUIDs=images,
                 image_hashes={i['path']:sha(i['path']) for i in images if Path(i['path']).is_file()}))
        lines = stem.with_suffix('.stdout').read_text().splitlines()
        assert json.loads(lines[0])['nin'] == [sum(topology.join_counts)-1,*topology.intervals]
        values = np.array([json.loads(line) for line in lines[1:]])
        assert values.shape == (len(indices),5) and np.isfinite(values).all()
        print('Native cell-split checkpoint', xmin, values.size, flush=True)
        return values

    checks = []
    for profile, xmin in enumerate((1.07e-6, 2.1e-5)):
        topology = grid.prepare(xmin)
        assert bool(grid.construct(xmin,topology).gradient_defined)
        expected = native(xmin,topology)
        results = []
        for order in (32,64):
            path = out/f'profile-{profile}-rule-{order}.npz'
            meta = path.with_suffix('.json')
            def fn(z):
                r = grid.construct(jnp.exp(z),topology)
                return jnp.concatenate(tuple(conv.first_row(s,n,d,order=order)
                    for s,n,d in zip(r.steps,topology.intervals,(3,5,5))))
            if meta.exists():
                assert sha(path) == read(meta)['sha256']
                arrays = np.load(path)
                value, derivative = arrays['value'], arrays['derivative']
            else:
                value = np.asarray(jax.jit(fn)(np.log(xmin)))
                derivative = np.asarray(jax.jit(jax.jacfwd(fn))(np.log(xmin)))
                assert np.isfinite(value).all() and np.isfinite(derivative).all()
                np.savez_compressed(path,value=value,derivative=derivative)
                save(meta,dict(sha256=sha(path),xmin=xmin,order=order,topology=repr(topology)))
            results.append((value,derivative))
            print('Convolution value/gradient checkpoint', profile, order, flush=True)
            release()
        value, derivative = results[-1]
        scale = np.maximum(abs(expected),1.)
        report = dict(xmin=xmin, topology=repr(topology), values=value.size,
                      value_max_scaled=float(np.max(abs(value-expected)/scale)),
                      value_refinement=float(np.max(abs(value-results[0][0])/scale)),
                      derivative_refinement=float(np.max(abs(derivative-results[0][1])/np.maximum(abs(derivative),1.))),
                      derivatives=[])
        save(out/f'profile-{profile}-diagnostic.json',report)
        assert report['value_max_scaled'] < 2e-7,report
        assert report['value_refinement'] < 2e-7,report
        assert report['derivative_refinement'] < 2e-6,report
        pure_value = jax.jit(fn)
        for fraction in (.002,.0005):
            pairs = {}
            pure_pairs = {}
            for s in (-2,-1,1,2):
                varied = xmin*np.exp(s*fraction)
                assert grid.prepare(varied) == topology
                pairs[s] = native(varied,topology)
                pure_path = out/f'profile-{profile}-fd-{fraction}-{s}.npz'
                if pure_path.with_suffix('.json').exists():
                    assert sha(pure_path) == read(pure_path.with_suffix('.json'))['sha256']
                    pure_pairs[s] = np.load(pure_path)['value']
                else:
                    pure_pairs[s] = np.asarray(pure_value(np.log(varied)))
                    np.savez_compressed(pure_path,value=pure_pairs[s])
                    save(pure_path.with_suffix('.json'),dict(sha256=sha(pure_path),xmin=varied,order=64))
            fd = (pairs[-2]-8*pairs[-1]+8*pairs[1]-pairs[2])/(12*fraction)
            error = float(np.max(abs(fd-derivative)/np.maximum(abs(derivative),1.)))
            pure_fd = (pure_pairs[-2]-8*pure_pairs[-1]+8*pure_pairs[1]-pure_pairs[2])/(12*fraction)
            curvature = float(np.max(abs(pure_fd-derivative)/np.maximum(abs(derivative),1.)))
            report['derivatives'].append(dict(coordinate='log(XGrid-Min)',fraction=fraction,max_scaled=error,pure_stencil_error=curvature))
            assert curvature < 2e-8, report
            save(out/f'profile-{profile}-diagnostic.json',report)
            print('Convolution native derivative', profile, fraction, error, flush=True)
            assert error < 2e-6, report
            release()
        save(out/f'profile-{profile}-summary.json',dict(passed=True,**report))
        checks.append(report)
    assert identity == {p:sha(p) for p in identity}
    save(out/'summary.json',dict(passed=True,profiles=checks,sources=identity,
         scope='Continuous geometric log-coordinate pre-storage first-row massless NLO RSL coefficients; excludes original unsplit DGAUSS policy, float32 SC/Op storage, SF evolution and NLO observables'))


if __name__ == '__main__':
    stop = threading.Event()
    def pulse():
        while not stop.wait(15):
            print('Geometric log convolution qualification waiting/running; vectors and rules checkpointed',flush=True)
    threading.Thread(target=pulse,daemon=True).start()
    try:
        with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            main(lock)
    finally:
        stop.set()
