#!/usr/bin/env python3
"""Bounded exact-PDF subgrid values and coordinate derivatives, resumable."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import threading
import time
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.assets import lhagrid, lhagrid_multi as lh
from validate_lhagrid import sha, save

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT/'audit/full-port-execution-2026-10-31/hedis/nlo-preparation-v1/pdf-acquisition.json'


def metadata(path):
    return dict((k.strip(), v.strip()) for line in Path(path).read_text().split('---')[0].splitlines()
                if ':' in line and not line.lstrip().startswith('#') for k, v in [line.split(':', 1)])


def main(lock):
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--reuse-native', type=Path)
    args = ap.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    acquired = json.loads(ASSET.read_text())
    conf = Path('/opt/homebrew/share/LHAPDF/lhapdf.conf')
    sources = [Path(__file__), ROOT/'scripts/validate_lhagrid.py', ROOT/'src/genie_diff_scanner/assets/lhagrid.py',
               ROOT/'src/genie_diff_scanner/assets/lhagrid_multi.py', ROOT/'reference/lhagrid.cxx',
               Path('/opt/homebrew/opt/lhapdf/lib/libLHAPDF.dylib'), conf,
               Path('/opt/homebrew/include/LHAPDF/KnotArray.h')]
    identity = {str(p): sha(p) for p in sources}
    identity.update({f['path']: f['sha256'] for f in acquired['files']})
    assert identity == {p: sha(p) for p in identity}
    if (out/'identity.json').exists():
        assert json.loads((out/'identity.json').read_text()) == identity
    else:
        save(out/'identity.json', identity)
    if args.reuse_native:
        old = args.reuse_native.resolve()
        old_identity = json.loads((old/'identity.json').read_text())
        processing = str(Path(__file__).resolve())
        assert {k:v for k,v in old_identity.items() if k != processing} == {k:v for k,v in identity.items() if k != processing}
        for source in [old/'build.json', old/'lhagrid-native', *old.glob('*/native-*')]:
            target = out/source.relative_to(old)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                assert sha(target) == sha(source)
            else:
                os.link(source, target)
        save(out/'resume-origin.json', dict(directory=str(old), native_identity_unchanged=True,
                                           old_identity_sha256=sha(old/'identity.json'), pure_results_reused=False))
    binary = out/'lhagrid-native'
    if (out/'build.json').exists():
        assert json.loads((out/'build.json').read_text())['binary_sha256'] == sha(binary)
    else:
        flags = shlex.split(subprocess.check_output(['/opt/homebrew/bin/lhapdf-config', '--cxxflags', '--ldflags'], text=True))
        command = ['clang++', '-std=c++17', '-O2', str(ROOT/'reference/lhagrid.cxx'), '-o', str(binary), *flags]
        subprocess.run(command, check=True, capture_output=True, text=True)
        save(out/'build.json', dict(command=command, binary_sha256=sha(binary)))
    profiles = []
    for member in (f for f in acquired['files'] if f['path'].endswith('.dat')):
        path = Path(member['path'])
        name = path.parent.name
        folder = out/name
        folder.mkdir(exist_ok=True)
        resolved = {**metadata(conf), **metadata(path.parent/(name+'.info')), **metadata(path)}
        positive = int(resolved['ForcePositive'])
        interpolation = resolved['Interpolator']
        grid = lh.load(path, expected_sha256=member['sha256'], force_positive=positive, interpolator=interpolation)
        prepared = lh.prepare(grid)
        env = dict(HOME=str(Path.home()), PATH='/usr/bin:/bin', LHAPDF_DATA_PATH=str(path.parent.parent)+':/opt/homebrew/share/LHAPDF')

        def native(rows, label):
            source = ''.join(f'{x:.17g} {q:.17g} {int(f)}\n' for x, q, f in rows)
            ih = hashlib.sha256(source.encode()).hexdigest()
            stem = folder/('native-'+ih)
            receipt = stem.with_suffix('.json')
            if receipt.exists():
                record = json.loads(receipt.read_text())
                assert record['input_sha256'] == ih and sha(stem.with_suffix('.stdin')) == ih
                assert record['stdout_sha256'] == sha(stem.with_suffix('.stdout'))
                data = [json.loads(line) for line in stem.with_suffix('.stdout').read_text().splitlines()]
                print('PDF native checkpoint', name, label, flush=True)
            else:
                stem.with_suffix('.stdin').write_text(source)
                print('PDF native vector', name, label, len(rows), flush=True)
                run = subprocess.run([str(binary), name, '0'], input=source, text=True, capture_output=True, env=env, timeout=90)
                stem.with_suffix('.stdout').write_text(run.stdout)
                stem.with_suffix('.stderr').write_text(run.stderr)
                run.check_returncode()
                data = [json.loads(line) for line in run.stdout.splitlines()]
                assert len(data) == len(rows)+1
                save(receipt, dict(input_sha256=ih, stdout_sha256=sha(stem.with_suffix('.stdout')), rows=len(rows), header=data[0]))
            assert data[0]['version'] == '6.5.4' and data[0]['force_positive'] == positive and data[0]['interpolator'] == interpolation
            assert len(data) == len(rows)+1
            return np.asarray(data[1:])[:, 3]

        xs = np.asarray(grid.blocks[0].x)
        qs = np.unique(np.concatenate([np.asarray(g.q2) for g in grid.blocks]))
        flavors = list(map(int, np.asarray(grid.blocks[0].flavors)))+[0, 999]
        points = [(x, q) for x in xs for q in qs]
        for g in grid.blocks:
            for q in (float(g.q2[0]), float(g.q2[-1])):
                for neighbor in (np.nextafter(q, 0), q, np.nextafter(q, np.inf)):
                    if qs[0] <= neighbor <= qs[-1]:
                        points.extend((x, neighbor) for x in xs)
        for x in xs[1:-1]:
            points.extend((a, qs[len(qs)//2]) for a in (np.nextafter(x, 0), np.nextafter(x, 1)))
        interior = []
        for g in grid.blocks:
            q = np.asarray(g.q2)
            for j in range(max(len(xs), len(q))-1):
                ix, iq = j % (len(xs)-1), (j*7) % (len(q)-1)
                interior.append((np.exp(.63*np.log(xs[ix])+.37*np.log(xs[ix+1])),
                                 np.exp(.37*np.log(q[iq])+.63*np.log(q[iq+1]))))
        points = np.asarray(points+interior)
        rows = [(x, q, f) for x, q in points for f in flavors]
        expected = native(rows, 'knots-threshold-ULPs-interiors').reshape(len(points), len(flavors))
        evaluate = jax.jit(lambda x, q: jax.vmap(lambda f: lh.xfx_q2(prepared, f, x, q))(jnp.array(flavors)).T)
        actual = np.asarray(evaluate(points[:, 0], points[:, 1]))
        scale = np.maximum(np.max(abs(expected), axis=1, keepdims=True), 1e-10)
        endpoint = points[:, 0] == xs[-1]
        zero_endpoint = all(np.all(np.asarray(g.values)[-1] == 0) for g in grid.blocks)
        coeff_scale = np.max(np.stack([np.max(np.sum(abs(np.asarray(g.coefficients)[-1]), axis=-1), axis=0) for g in prepared.blocks]), axis=0)
        stored = list(np.asarray(grid.blocks[0].flavors))
        allowance = np.array([64*np.finfo(float).eps*coeff_scale[stored.index(21 if f == 0 else f)] if zero_endpoint and (21 if f == 0 else f) in stored else 0 for f in flavors])
        error = abs(actual-expected)
        assert np.all(error <= 2e-12*scale+endpoint[:, None]*allowance[None, :]), float(np.max(error/scale))
        np.savez_compressed(folder/'values.npz', points=points, native=expected, pure=actual, flavors=flavors)
        print('PDF values passed', name, len(rows), float(np.max((error/scale)[~endpoint])), flush=True)
        fcntl.flock(lock, fcntl.LOCK_UN)
        time.sleep(2)
        fcntl.flock(lock, fcntl.LOCK_EX)
        z = jnp.log(jnp.asarray(interior))
        fn = lambda v: evaluate(jnp.exp(v[:, 0]), jnp.exp(v[:, 1]))
        center = np.asarray(fn(z))
        denom = np.maximum(np.max(abs(center), axis=1, keepdims=True), 1e-10)
        checks = []
        for axis in (0, 1):
            direction = jnp.zeros_like(z).at[:, axis].set(1.)
            ad = np.asarray(jax.jvp(fn, (z,), (direction,))[1])
            knots = np.log(xs if axis == 0 else qs)
            coordinates = np.asarray(z)[:, axis]
            index = np.searchsorted(knots, coordinates, side='right')-1
            distance = np.minimum(coordinates-knots[index], knots[index+1]-coordinates)
            assert np.all(distance > 0)
            for fraction in (.02, .005):
                step = fraction*distance
                pair = {}
                for sign in (-2, -1, 1, 2):
                    moved = np.asarray(jnp.exp(z+sign*jnp.asarray(step)[:, None]*direction))
                    pair[sign] = native([(x, q, f) for x, q in moved for f in flavors], f'axis{axis}-{fraction}-{sign}').reshape(len(moved), len(flavors))
                if positive:
                    assert all(np.array_equal(v > (0 if positive == 1 else 1e-10), center > (0 if positive == 1 else 1e-10)) for v in pair.values())
                fd = (pair[-2]-8*pair[-1]+8*pair[1]-pair[2])/(12*step[:, None])
                err = float(np.max(abs(fd-ad)/denom))
                checks.append(dict(axis=axis, fraction=fraction, max_scaled=err))
                save(folder/'progress.json', checks)
                assert err < 2e-7, checks[-1]
                print('PDF derivative passed', name, checks[-1], flush=True)
                fcntl.flock(lock, fcntl.LOCK_UN)
                time.sleep(2)
                fcntl.flock(lock, fcntl.LOCK_EX)
        profile = dict(passed=True, name=name, subgrids=len(grid.blocks), shapes=[list(g.values.shape) for g in grid.blocks],
                       force_positive=positive, interpolator=interpolation, values=len(rows), value_array_sha256=sha(folder/'values.npz'),
                       nonendpoint_max_scaled=float(np.max((error/scale)[~endpoint])), endpoint_absolute_allowances=allowance.tolist(),
                       endpoint_table_identically_zero=zero_endpoint, endpoint_max_scaled=float(np.max((error/scale)[endpoint])),
                       endpoint_allowance='64eps times maximum Q/block sumabs x-polynomial coefficients; only verified zero x endpoint', derivative_checks=checks)
        save(folder/'summary.json', profile)
        profiles.append(profile)
        fcntl.flock(lock, fcntl.LOCK_UN)
        time.sleep(2)
        fcntl.flock(lock, fcntl.LOCK_EX)
    test = subprocess.run([str(ROOT/'.venv/bin/python'), '-m', 'pytest', '-q', 'tests/test_lhagrid_multi.py'], cwd=ROOT, capture_output=True, text=True)
    (out/'tests.stdout').write_text(test.stdout)
    (out/'tests.stderr').write_text(test.stderr)
    test.check_returncode()
    assert identity == {p: sha(p) for p in identity}
    save(out/'summary.json', dict(passed=True, profiles=profiles, sources=identity, tests=test.stdout,
                                 scope='Only exact HERA/NNPDF central in-grid PDFs; no alpha_s, evolution, NLO coefficient or tune claim'))


if __name__ == '__main__':
    stop = threading.Event()
    def pulse():
        while not stop.wait(15):
            print('PDF subgrid campaign waiting/running; native vectors checkpointed', flush=True)
    threading.Thread(target=pulse, daemon=True).start()
    try:
        with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
            print('PDF subgrid campaign waiting for shared slot', flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
            main(lock)
    finally:
        stop.set()
