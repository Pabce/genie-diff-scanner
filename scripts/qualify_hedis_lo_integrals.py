#!/usr/bin/env python3
"""Fresh native finite-bin HEDIS LO rules and XML derivatives; resumable."""
import argparse
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
import sys
import threading
import time
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.assets import lhagrid
from genie_diff_scanner.models import hedis_lo as he, hedis_lo_xsec as xs, hedis_lo_integrals as integ
from genie_diff_scanner.core import Target
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign, sha, digest

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'audit/full-port-execution-2026-10-31/hedis/native-continuous-Rho003-v1'


def main(lock):
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--columns', nargs='*', default=[])
    args = ap.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    baseline = json.loads((BASE/'summary.json').read_text())
    header = baseline['header']
    keys = xs.KEYS
    parameters = {k: float(header['registry'][k]['value']) for k in keys}
    vector = jnp.array([parameters[k] for k in keys])
    acquired = json.loads((ROOT/'audit/full-port-execution-2026-10-31/hedis/source-plan-v1/cteq6-acquisition.json').read_text())
    for f in acquired['files']:
        assert sha(f['path']) == f['sha256']
    member = next(f for f in acquired['files'] if f['path'].endswith('.dat'))
    os.environ['LHAPDF_DATA_PATH'] = str(Path(member['path']).parent.parent)+':/opt/homebrew/share/LHAPDF'
    pdf = lhagrid.prepare(lhagrid.load(member['path'], expected_sha256=member['sha256'], force_positive=1, interpolator='logcubic'))
    ni = json.loads((BASE/'identity.json').read_text())
    assert all(sha(p) == h for p, h in ni['files'].items())
    native = DirectCampaign(out/'native', ROOT/'out/reference/hedis_continuous', [Path(p) for p in ni['files']]+[Path(__file__)],
                            genie=Path('/Users/pbarham/opt/genie-dev'), tune='GHE19_00c_00_000', timeout=180,
                            native_profile='continuous16x16_LO_cteq6;Rho003;finiteWQ2bin;fresh_table_namespace;stationary_C12p;CC_NC;no_events')
    channels = (he.Channel('CC', 12, 2212, 1, False, 2), he.Channel('NC', 12, 2212, 1, False, 1))
    profiles = [dict(target=Target(1000060120, 12, 6), lepton_mass=(.0005109989461 if c.current == 'CC' else 0.),
                     mass_terms=True, fermi_constant=header['gf']) for c in channels]
    bounds = dict(w_bounds=(1.8, 6.), q2_bounds=(20., 400.))
    scales = {k: (abs(parameters[k]) if k == 'XGrid-Min' else max(abs(parameters[k]), .1)) for k in keys}
    sources = {str(Path(m.__file__).resolve()): sha(m.__file__) for name, m in sys.modules.items()
               if name.startswith('genie_diff_scanner') and getattr(m, '__file__', '').endswith('.py')}
    sources[str(Path(__file__).resolve())] = sha(__file__)
    identity = dict(sources=sources, native_identity=native.identity_hash, parameters=parameters, keys=keys,
                    channels=channels, bounds=bounds, energy=1e4, orders=[12, 20], profiles=[{**p, 'target':asdict(p['target'])} for p in profiles],
                    scales=scales, steps=[5e-5, 1.25e-5], density_gate=5e-11, fd_gate=3e-6,
                    value_refinement_gate=2e-7, gradient_refinement_gate=2e-6)
    ip = out/'processing-identity.json'
    if ip.exists():
        assert digest(json.loads(ip.read_text())) == digest(identity)
    else:
        atomic_json(ip, identity)
    ih = digest(identity)

    def function(order):
        def f(v):
            p = dict(zip(keys, v))
            return jnp.stack([integ.integral(p, pdf, c, 1e4, order=order, **bounds, **opts) for c, opts in zip(channels, profiles)])
        return jax.jit(f), jax.jit(jax.jacrev(f))

    def observed(p, order, label):
        checkpoint = out/(label+'.json')
        if checkpoint.exists():
            record = json.loads(checkpoint.read_text())
            assert record['identity'] == ih and record['parameters'] == p and record['order'] == order
            return np.asarray(record['native'])
        table = he.structure_tables({k:p[k] for k in he.KEYS}, pdf, channels)
        x, q, weight, valid = integ.nodes(p, table, he.Constants().proton_mass, order=order, **bounds)
        assert valid
        keep = np.asarray(weight) > 0
        x, q, weight = (np.asarray(a)[keep] for a in (x, q, weight))
        rows = [[1000060120, c.hit, c.probe, 1 if c.current == 'CC' else 2, 1e4, float(xx), float(qq), c.initial, int(c.sea), c.final, 0]
                for c in channels for xx, qq in zip(x, q)]
        override = {**p, 'Mass-Terms':'True'}
        request = dict(identity=native.identity_hash, model='HEDIS', rows=rows, overrides=override)
        key = digest(request)
        if not (native.cache/(key+'.json')).exists():
            attempt = key+f'-attempt-{len(list(native.cache.glob(key+"-attempt-*")))+1:03d}'
            assert not (ROOT/'out/hedis-cache'/attempt).exists()
        raw = native('HEDIS', rows, override)
        assert all(r['valid_kinematics'] for r in raw[1:])
        nv = np.asarray([r['value_xq2'] for r in raw[1:]]).reshape(2, -1)
        pure = np.stack([np.asarray(xs.from_tables(p, table, c, 1e4, x, q, channel_index=i, **opts))
                         for i, (c, opts) in enumerate(zip(channels, profiles))])
        np.testing.assert_allclose(pure, nv, rtol=identity['density_gate'], atol=1e-30)
        values = nv@weight
        files = {str(f):sha(f) for f in Path(raw[0]['table_directory']).iterdir() if f.is_file()}
        assert len(files) == 121
        atomic_json(checkpoint, dict(identity=ih, parameters=p, order=order, native=values.tolist(), native_nodes=len(rows),
                                     table_files=files, max_relative_density=float(np.max(abs(pure-nv)/np.maximum(abs(nv), 1e-30)))))
        print('HEDIS integral native checkpoint', label, values.tolist(), len(rows), flush=True)
        return values

    results = []
    for order in identity['orders']:
        filename = out/f'rule-{order}.npz'
        f, jac = function(order)
        if filename.exists():
            record = json.loads(filename.with_suffix('.json').read_text())
            assert record['identity'] == ih and record['arrays_sha256'] == sha(filename)
            arrays = dict(np.load(filename))
        else:
            print('HEDIS integral value/Jacobian', order, flush=True)
            value, gradient = np.asarray(f(vector)), np.asarray(jac(vector))
            expected = observed(parameters, order, f'nominal-{order}')
            assert np.isfinite(gradient).all()
            np.testing.assert_allclose(value, expected, rtol=5e-11, atol=1e-30)
            arrays = dict(value=value, jacobian=gradient, native=expected)
            np.savez_compressed(filename, **arrays)
            atomic_json(filename.with_suffix('.json'), dict(identity=ih, arrays_sha256=sha(filename)))
        results.append(arrays)
        fcntl.flock(lock, fcntl.LOCK_UN)
        time.sleep(2)
        fcntl.flock(lock, fcntl.LOCK_EX)
    low, high = results
    scale = abs(high['value'])
    sv = np.array([scales[k] for k in keys])
    refinement = dict(value=float(np.max(abs(low['value']-high['value'])/scale)),
                      gradient=float(np.max(abs(low['jacobian']-high['jacobian'])*sv[None,:]/scale[:,None])))
    atomic_json(out/'refinement.json', refinement)
    assert refinement['value'] < identity['value_refinement_gate'] and refinement['gradient'] < identity['gradient_refinement_gate'], refinement
    selected = set(args.columns) or set(keys)
    assert selected <= set(keys)
    checks = []
    for i, key in enumerate(keys):
        if key not in selected:
            continue
        for fraction in identity['steps']:
            step = fraction*scales[key]
            pair = [observed({**parameters, key:parameters[key]+s*step}, identity['orders'][-1], f'fd-{key}-{fraction}-{s}') for s in (-1, 1)]
            fd = (pair[1]-pair[0])/(2*step)
            error = float(np.max(abs(fd-high['jacobian'][:, i])*scales[key]/scale))
            check = dict(key=key, step=step, max_scaled=error)
            checks.append(check)
            atomic_json(out/'progress.json', checks)
            assert error < identity['fd_gate'], check
        print('HEDIS integral XML passed', key, flush=True)
        fcntl.flock(lock, fcntl.LOCK_UN)
        time.sleep(2)
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert sources == {p:sha(p) for p in sources}
    atomic_json(out/'summary.json', dict(passed=True, identity=ih, values=high['value'].tolist(), refinement=refinement,
                                        checks=checks, xml_coordinates=len(checks)//2, sources=sources,
                                        scope='Two continuous16x16 stationary C12p LO channels,E1e4,W[1.8,6],Q2[20,400]; no fulltotal/nuclearfold/NLO/tune'))


if __name__ == '__main__':
    stop = threading.Event()
    def pulse():
        while not stop.wait(15):
            print('HEDIS finite-bin campaign waiting/running; rules and native vectors checkpointed', flush=True)
    threading.Thread(target=pulse, daemon=True).start()
    try:
        with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
            print('HEDIS finite-bin campaign waiting for shared slot', flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
            main(lock)
    finally:
        stop.set()
