#!/usr/bin/env python3
"""Verify exact NLO-member AlphaS_Ipol values and log-Q derivatives."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import threading
import time
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.assets import lhapdf_alphas as alpha
from validate_lhagrid import sha, save

ROOT = Path(__file__).resolve().parents[1]


def main(lock):
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    acquisition = ROOT/'audit/full-port-execution-2026-10-31/hedis/nlo-preparation-v1/pdf-acquisition.json'
    files = json.loads(acquisition.read_text())['files']
    conf = Path('/opt/homebrew/share/LHAPDF/lhapdf.conf')
    sources = [Path(__file__), ROOT/'scripts/validate_lhagrid.py', ROOT/'src/genie_diff_scanner/assets/lhapdf_alphas.py',
               ROOT/'tests/test_lhapdf_alphas.py', ROOT/'reference/lhapdf_alphas.cxx', conf,
               Path('/opt/homebrew/opt/lhapdf/lib/libLHAPDF.dylib'),
               ROOT/'out/external-sources/LHAPDF-6.5.4/src/AlphaS_Ipol.cc', ROOT/'out/external-sources/LHAPDF-6.5.4/include/LHAPDF/KnotArray.h']
    identity = {str(p): sha(p) for p in sources}
    identity.update({f['path']: f['sha256'] for f in files})
    assert identity == {p: sha(p) for p in identity}
    if (out/'identity.json').exists():
        assert json.loads((out/'identity.json').read_text()) == identity
    else:
        save(out/'identity.json', identity)
    binary = out/'alphas-native'
    if (out/'build.json').exists():
        assert json.loads((out/'build.json').read_text())['binary_sha256'] == sha(binary)
    else:
        flags = shlex.split(subprocess.check_output(['/opt/homebrew/bin/lhapdf-config', '--cxxflags', '--ldflags'], text=True))
        command = ['clang++', '-std=c++17', '-O2', str(ROOT/'reference/lhapdf_alphas.cxx'), '-o', str(binary), *flags]
        subprocess.run(command, check=True, capture_output=True, text=True)
        save(out/'build.json', dict(command=command, binary_sha256=sha(binary)))
    profiles = []
    for member in (f for f in files if f['path'].endswith('.dat')):
        path = Path(member['path'])
        name = path.parent.name
        folder = out/name
        folder.mkdir(exist_ok=True)
        info = next(f for f in files if f['path'] == str(path.parent/(name+'.info')))
        table = alpha.load([(conf, identity[str(conf)]), (info['path'], info['sha256']), (path, member['sha256'])])
        env = dict(HOME=str(Path.home()), PATH='/usr/bin:/bin', LHAPDF_DATA_PATH=str(path.parent.parent)+':/opt/homebrew/share/LHAPDF')
        def native(q2, label):
            source = ''.join(f'{q:.17g}\n' for q in q2)
            ih = hashlib.sha256(source.encode()).hexdigest()
            stem = folder/('native-'+ih)
            if stem.with_suffix('.json').exists():
                record = json.loads(stem.with_suffix('.json').read_text())
                assert record['input_sha256'] == ih and sha(stem.with_suffix('.stdin')) == ih
                assert record['stdout_sha256'] == sha(stem.with_suffix('.stdout'))
                data = [json.loads(line) for line in stem.with_suffix('.stdout').read_text().splitlines()]
            else:
                print('AlphaS native', name, label, len(q2), flush=True)
                stem.with_suffix('.stdin').write_text(source)
                run = subprocess.run([str(binary), name, '0'], input=source, text=True, capture_output=True, env=env, timeout=30)
                stem.with_suffix('.stdout').write_text(run.stdout)
                stem.with_suffix('.stderr').write_text(run.stderr)
                run.check_returncode()
                data = [json.loads(line) for line in run.stdout.splitlines()]
                assert len(data) == len(q2)+1
                save(stem.with_suffix('.json'), dict(input_sha256=ih, stdout_sha256=sha(stem.with_suffix('.stdout')), rows=len(q2), header=data[0]))
            assert data[0]['version'] == '6.5.4' and data[0]['alpha_type'] == 'ipol'
            assert len(data) == len(q2)+1
            return np.asarray(data[1:])[:, 1]
        knots = np.unique(np.concatenate([np.asarray(b.q2) for b in table.blocks]))
        interior = np.exp(.61*np.log(knots[:-1])+.39*np.log(knots[1:]))
        points = np.array([*knots, *np.nextafter(knots, 0), *np.nextafter(knots, np.inf), *interior,
                           knots[0]*.01, knots[0]*.1, knots[-1]*2, knots[-1]*10])
        expected = native(points, 'knots-ULPs-interiors-tails')
        actual = np.asarray(jax.jit(lambda q: alpha.evaluate(table, q))(points))
        value_error = float(np.max(abs(actual-expected)/abs(expected)))
        np.savez_compressed(folder/'values.npz', q2=points, native=expected, pure=actual)
        assert value_error < 2e-12, value_error
        checks = []
        # All ordinary cells plus separately bounded extrapolation samples.
        centers = np.r_[interior, knots[0]*.1, knots[-1]*2]
        z = np.log(centers)
        distance = np.r_[np.minimum(np.log(interior)-np.log(knots[:-1]), np.log(knots[1:])-np.log(interior)), .1, .1]
        fn = lambda logq: alpha.evaluate(table, jnp.exp(logq))
        ad = np.asarray(jax.jvp(fn, (jnp.asarray(z),), (jnp.ones(len(z)),))[1])
        denom = np.asarray(fn(jnp.asarray(z)))
        for fraction in (.02, .005):
            step = fraction*distance
            pair = {s: native(np.exp(z+s*step), f'logQ2-{fraction}-{s}') for s in (-2, -1, 1, 2)}
            fd = (pair[-2]-8*pair[-1]+8*pair[1]-pair[2])/(12*step)
            error = float(np.max(abs(fd-ad)/abs(denom)))
            checks.append(dict(fraction_of_log_knot_distance=fraction, max_scaled=error))
            save(folder/'progress.json', checks)
            assert error < 2e-7, checks[-1]
            fcntl.flock(lock, fcntl.LOCK_UN)
            time.sleep(2)
            fcntl.flock(lock, fcntl.LOCK_EX)
        profile = dict(passed=True, name=name, subgrids=len(table.blocks), knots=len(knots), values=len(points),
                       max_relative=value_error, derivative_checks=checks, arrays_sha256=sha(folder/'values.npz'))
        save(folder/'summary.json', profile)
        profiles.append(profile)
        print('AlphaS profile passed', name, value_error, flush=True)
        fcntl.flock(lock, fcntl.LOCK_UN)
        time.sleep(2)
        fcntl.flock(lock, fcntl.LOCK_EX)
    test = subprocess.run([str(ROOT/'.venv/bin/python'), '-m', 'pytest', '-q', 'tests/test_lhapdf_alphas.py'], cwd=ROOT, capture_output=True, text=True)
    (out/'tests.stdout').write_text(test.stdout)
    (out/'tests.stderr').write_text(test.stderr)
    test.check_returncode()
    assert identity == {p: sha(p) for p in identity}
    save(out/'summary.json', dict(passed=True, profiles=profiles, sources=identity, tests=test.stdout,
                                 scope='Exact HERA/NNPDF AlphaS_Ipol metadata and native tails; no evolution/NLO coefficient or tune qualification'))


if __name__ == '__main__':
    stop = threading.Event()
    def pulse():
        while not stop.wait(15):
            print('AlphaS campaign waiting/running; native vectors checkpointed', flush=True)
    threading.Thread(target=pulse, daemon=True).start()
    try:
        with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
            print('AlphaS campaign waiting for shared slot', flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
            main(lock)
    finally:
        stop.set()
