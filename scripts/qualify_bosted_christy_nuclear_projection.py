#!/usr/bin/env python3
"""Verify nuclear outgoing XML derivatives through native coordinate Jacobians.

The physical coordinate map has no represented XML dependence. Every prior
native stencil is verified and transported; the actual projected pure kernel
is differentiated independently by one reverse pullback per output ordinate.
"""
import argparse
import gzip
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import bosted_christy as r
from genie_diff_scanner.models import bosted_christy_nuclear as n
from genie_diff_scanner.models import bosted_christy_nuclear_xsec as point
from genie_diff_scanner.models import bosted_christy_nuclear_projection as m
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign, sha, digest, configuration_snapshot
from res_mk_validation_lock import heavy
from validate_bosted_christy_nuclear_xsec import load

ROOT = Path(__file__).resolve().parents[1]
GENIE = Path('/Users/pbarham/opt/genie-dev')
BASE = ROOT/'audit/full-port-execution-2026-10-31/bosted-christy'
SEED = BASE/'nuclear-density-xml-v1'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    read = lambda p: json.loads(p.read_text())
    fixture, old, summary = (read(SEED/p) for p in ('fixture.json', 'progress.json', 'summary.json'))
    assert summary['state'] == 'passed_bounded_nuclear_density_XML'
    keys, rows = fixture['keys'], fixture['rows']
    assert len(keys) == len(old['checks']) == len(old['gradients']) == 208
    for path, expected in fixture['source_hashes'].items():
        assert sha(ROOT/path) == expected, path
    paths = [GENIE/'src/Physics/Resonance/XSection/BostedChristyEMPXSec.cxx',
             GENIE/'src/Framework/Utils/KineUtils.cxx',
             ROOT/'reference/bosted_christy_nuclear_projection.cxx',
             ROOT/'out/reference/bosted-christy-nuclear-projection-build-command.json']
    native = DirectCampaign(out, ROOT/'out/reference/bosted_christy_nuclear_projection', paths,
                            genie=GENIE, timeout=120,
                            native_profile='BostedChristyEMPXSec_Fit_nuclear_stationary_actual_mass_Tlctl_projection')
    tablefile = BASE/'nuclear-source-v1/table-extraction.json'
    tabledata = read(tablefile)
    assert sha(Path(tabledata['source'])) == tabledata['source_sha256']
    tables = n.SmearingTables(*(jnp.asarray(tabledata['tables'][key])
                                for key in ('fyp', 'xxp', 'fyd', 'avpz', 'avp2', 'fydf', 'avp2f')))
    source = dict(fixture['source_hashes'])
    for path in ('src/genie_diff_scanner/models/bosted_christy_projection.py',
                 'src/genie_diff_scanner/models/bosted_christy_nuclear_projection.py',
                 'scripts/qualify_bosted_christy_nuclear_projection.py'):
        source[path] = sha(ROOT/path)
    identity = read(SEED/'identity.json')
    ih = digest(identity)
    assert configuration_snapshot(GENIE, 'G21_11a_00_000') == identity['configuration_namespace']
    checked = {}
    def check(path, expected):
        name = str(path)
        if name not in checked:
            checked[name] = sha(Path(path))
        assert checked[name] == expected, name
    for path, expected in {**identity['files'], **identity['configuration_namespace']['files']}.items():
        check(path, expected)
    def cached(overrides):
        request = dict(identity=ih, model='Fit', rows=rows, overrides=overrides)
        key = digest(request)
        path = SEED/'cache'/(key+'.json')
        receipt = read(path)
        assert receipt['request'] == request
        payload = path.with_suffix('.json.gz')
        check(payload, receipt['output_sha256'])
        for path_image, expected in receipt['loaded_image_hashes'].items():
            check(path_image, expected)
        data = json.loads(gzip.decompress(payload.read_bytes()))
        assert data == [json.loads(line) for line in (SEED/receipt['attempt']/'native.jsonl').read_text().splitlines()]
        assert len(data) == len(rows)+1 and data[0]['use_mec'] is True
        actual = data[0]['response_parameters'] | data[0]['free_parameters']
        actual.update({k: item['value'] for k, item in data[0]['registry'].items() if k.startswith(point.MAP_PREFIXES)})
        for k, value in overrides.items():
            if k == r.PREFIX+'UseMEC':
                assert bool(value) is data[0]['use_mec']
            else:
                assert (actual[k] if '#' not in k else actual[k.split('#')[0]][int(k.split('#')[1])]) == value
        for name, path_xml in data[0]['resolved_xml'].items():
            expected = next(str((Path(root)/name).resolve()) for root in identity['configuration_namespace']['roots'] if (Path(root)/name).is_file())
            assert str(Path(path_xml).resolve()) == expected
        for row, item in zip(rows, data[1:]):
            assert item['actual_a'] == row[0] and item['actual_z'] == row[1] and item['actual_hit'] == row[2]
            assert item['probe_energy_rest'] == row[4] and item['valid_process'] and item['valid_kinematics']
        return data, dict(request=key, receipt_sha256=sha(path), output_sha256=receipt['output_sha256'])
    controls = {r.PREFIX+'UseMEC': 1}
    nominal, nominal_receipt = cached(controls)
    with heavy('Bosted nuclear projection XML nominal geometry'):
        data = native('Fit', rows, controls)
    assert data[0]['response_parameters'] == nominal[0]['response_parameters']
    assert data[0]['free_parameters'] == nominal[0]['free_parameters']
    assert data[0]['resolved_A_maps'] == nominal[0]['resolved_A_maps']
    expected = np.asarray([item['projected_value'] for item in data[1:]])
    jacobian = np.asarray([item['jacobian'] for item in data[1:]])
    np.testing.assert_array_equal([item['value'] for item in data[1:]], [item['value'] for item in nominal[1:]])
    np.testing.assert_allclose(expected, np.asarray(old['values'])*jacobian, rtol=2e-11)
    assert np.isfinite(expected).all() and (expected > 0).all()
    p, c = load(data[0])
    vector = jnp.asarray([p[k] if '#' not in k else p[k.split('#')[0]][int(k.split('#')[1])] for k in keys])
    positions = {k: i for i, k in enumerate(keys)}
    def unpack(v):
        pp = dict(p)
        for key, value in p.items():
            if key in positions:
                pp[key] = v[positions[key]]
            elif key+'#0' in positions:
                pp[key] = v[jnp.asarray([positions[key+'#'+str(i)] for i in range(value.size)])]
        return pp
    signature = digest(dict(source=source, native=native.identity_hash, seed=ih,
                            seed_progress=sha(SEED/'progress.json'), seed_summary=sha(SEED/'summary.json')))
    checkpoint = out/'progress.json'
    saved = read(checkpoint) if checkpoint.exists() else dict(signature=signature, targets={}, checks=[])
    assert saved['signature'] == signature
    atomic_json(out/'fixture.json', dict(rows=rows, native=data, keys=keys, source_hashes=source))
    for a, z in ((2, 1), (12, 6), (40, 18)):
        name = str(a)
        if name in saved['targets']:
            continue
        indices = [i for i, row in enumerate(rows) if row[0] == a]
        field = lambda k: jnp.asarray([data[i+1][k] for i in indices])
        def fn(v):
            return m.outgoing_density(unpack(v), 10., field('eprime'), field('cosine'),
                mass_number=a, charge=z, probe=11, use_mec=True, constants=c, tables=tables,
                mass=field('hit_mass'), incident_mass=field('incident_mass'), final_mass=field('final_mass')).value
        with heavy('Bosted nuclear projection four-output reverse derivative A'+name):
            value = np.asarray(jax.jit(fn)(vector))
            reverse = jax.jit(lambda v, cov: jax.vjp(fn, v)[1](cov)[0])
            gradient = np.asarray([reverse(vector, jnp.eye(len(indices))[i]) for i in range(len(indices))])
            assert np.isfinite(value).all() and np.isfinite(gradient).all()
            saved['targets'][name] = dict(indices=indices, values=value.tolist(), jacobian=gradient.tolist())
            atomic_json(checkpoint, saved)
            jax.clear_caches()
            print('Bosted nuclear projection saved all208 derivatives A'+name, flush=True)
    value = np.concatenate([saved['targets'][str(a)]['values'] for a in (2, 12, 40)])
    gradient = np.concatenate([saved['targets'][str(a)]['jacobian'] for a in (2, 12, 40)])
    scale = np.maximum(abs(np.asarray(vector)), 1e-4)
    prior_gradient = np.asarray([old['gradients'][k] for k in keys]).T*jacobian[:, None]
    value_error = float(np.max(abs(value-expected)/expected))
    bridge_error = float(np.max(abs(gradient-prior_gradient)*scale/expected[:, None]))
    atomic_json(out/'ad-bridge.json', dict(value_relative=value_error, gradient_scaled=bridge_error))
    assert value_error < 2e-10 and bridge_error < 2e-10
    receipts = [nominal_receipt]
    checks = []
    for col, key in enumerate(keys):
        prior = old['checks'][col]
        assert prior['key'] == key
        steps = []
        for stepinfo in prior['steps']:
            step = stepinfo['step']
            pair = []
            for sign in (-1, 1):
                changed, receipt = cached(controls | {key: float(vector[col])+sign*step})
                receipts.append(receipt)
                pair.append(np.asarray([item['value'] for item in changed[1:]])*jacobian)
            fd = (pair[1]-pair[0])/(2*step)
            error = float(np.max(abs(fd-gradient[:, col])*scale[col]/expected))
            assert np.isfinite(error) and error < 2e-5, (key, error)
            steps.append(dict(step=step, scaled_error=error, transported_native_fd=fd.tolist()))
        checks.append(dict(key=key, steps=steps))
        if (col+1) % 16 == 0:
            atomic_json(out/'native-receipt-progress.json', dict(checked_columns=col+1, receipts=receipts, checks=checks))
            print('Bosted nuclear projection verified native stencils', col+1, '/208', flush=True)
    atomic_json(out/'xml-bridge.json', dict(passed=True, prior_receipts=receipts, coordinates=208,
        checks=checks, prior_identity=ih, source_hashes=source, maximum_ad_bridge=bridge_error,
        new_native_fd_calls=0, reason='Independent physical masses/map have no represented XML dependence; all208 prior native stencils transported by independently native WQ2/Tlctl Jacobian. Projected pure all208 derivatives independently evaluated.'))
    atomic_json(out/'summary.json', dict(state='passed_bounded_projection_XML_bridge', source_hashes=source,
        native_identity_hash=native.identity_hash, prior_identity_hash=ih, values=12,
        qualified_XML_coordinates=208, maximum_relative_value=value_error,
        maximum_ad_bridge=bridge_error,
        maximum_scaled_native_fd=max(s['scaled_error'] for item in checks for s in item['steps']),
        scope='Stationary E10 named Fit D/C12/Ar40 e-minus proton-hit actual physical masses, four WQ2 images, UseMEC true; no moving targets, outgoing bins or native Integral.'))


if __name__ == '__main__':
    main()
