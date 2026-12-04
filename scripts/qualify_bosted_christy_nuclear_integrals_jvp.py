#!/usr/bin/env python3
"""All208 XML derivatives of the previously piloted regular nuclear box.

Each scalar JVP column and native XML column is checkpointed; every32 columns yields.
The conservative domain must hold at every immutable native perturbation.
"""
import argparse
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import bosted_christy as r
from genie_diff_scanner.models import bosted_christy_nuclear as n
from genie_diff_scanner.models import bosted_christy_nuclear_xsec as point
from genie_diff_scanner.models import bosted_christy_nuclear_integrals as m
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign, sha, digest
from res_mk_validation_lock import heavy
from validate_bosted_christy_nuclear_xsec import load
from validate_bosted_christy_nuclear_integrals import CUTS, TARGETS, BOUNDS

ROOT = Path(__file__).resolve().parents[1]
GENIE = Path('/Users/pbarham/opt/genie-dev')
BASE = ROOT/'audit/full-port-execution-2026-10-31/bosted-christy'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--pilot', type=Path, default=BASE/'nuclear-integral-pilot-v1')
    args = ap.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    pilot = json.loads((args.pilot/'summary.json').read_text())
    assert pilot['state'] == 'passed_bounded_value_and_four_cut_pilot'
    for path, expected in pilot['source_hashes'].items():
        assert sha(ROOT/path) == expected, path
    tablefile = BASE/'nuclear-source-v1/table-extraction.json'
    tabledata = json.loads(tablefile.read_text())
    assert sha(Path(tabledata['source'])) == tabledata['source_sha256']
    tables = n.SmearingTables(*(jnp.asarray(tabledata['tables'][k]) for k in ('fyp', 'xxp', 'fyd', 'avpz', 'avp2', 'fydf', 'avp2f')))
    paths = [GENIE/'src/Physics/Resonance/XSection/BostedChristyEMPXSec.cxx',
             GENIE/'src/Physics/Resonance/XSection/BostedChristyEMPXSec.h',
             ROOT/'reference/bosted_christy_nuclear_integrals.cxx',
             ROOT/'out/reference/bosted-christy-nuclear-integrals-build-command.json']
    native = DirectCampaign(out, ROOT/'out/reference/bosted_christy_nuclear_integrals', paths,
                            genie=GENIE, timeout=240,
                            native_profile='BostedChristy_Fit_nuclear_explicit_regular_box_XSec_not_Integral')
    assert native.identity_hash == pilot['native_identity_hash']
    source = dict(pilot['source_hashes'])
    source['scripts/qualify_bosted_christy_nuclear_integrals_jvp.py'] = sha(Path(__file__))
    controls = CUTS | {r.PREFIX+'UseMEC': 1}
    rules = tuple(pilot['rules'])
    assert rules == (8, 12)
    fractions = (3.125e-6, 7.8125e-7)
    gates = dict(value_relative=2e-10, gradient_refinement=2e-5, xml_scaled_fd=2e-5)
    rows = [[a, z, 2212, 11, 10., 2.18, 2.42, .08, .24, 0, 12, 12] for a, z in TARGETS]
    signature = digest(dict(source=source, native=native.identity_hash, controls=controls,
                            rules=rules, rows=rows, fractions=fractions, gates=gates,
                            pilot_summary=sha(args.pilot/'summary.json')))
    checkpoint = out/'progress.json'
    saved = json.loads(checkpoint.read_text()) if checkpoint.exists() else dict(
        signature=signature, rules={}, checks=[])
    assert saved['signature'] == signature
    with heavy('Bosted nuclear integral all-XML native nominal'):
        data = native('Fit', rows, controls)
    p, c = load(data[0])
    key_fixture = json.loads((BASE/'nuclear-density-xml-v1/fixture.json').read_text())
    keys = key_fixture['keys']
    assert len(keys) == 208
    positions = {k: i for i, k in enumerate(keys)}
    theta = jnp.asarray([p[k] if '#' not in k else p[k.split('#')[0]][int(k.split('#')[1])] for k in keys])
    def unpack(v):
        pp = dict(p)
        for key, value in p.items():
            if key in positions:
                pp[key] = v[positions[key]]
            elif key+'#0' in positions:
                pp[key] = v[jnp.asarray([positions[key+'#'+str(i)] for i in range(value.size)])]
        return pp
    def verify(reference, overrides):
        parameters, _ = load(reference[0])
        assert reference[0]['use_mec'] is True
        for key, value in overrides.items():
            if key == r.PREFIX+'UseMEC':
                continue
            actual = parameters[key] if '#' not in key else parameters[key.split('#')[0]][int(key.split('#')[1])]
            assert float(actual) == value
        expected = [float(parameters[r.PREFIX+k]) for k in ('Wmin', 'Wmax', 'Q2min', 'Q2max')]
        for (a, z), item in zip(TARGETS, reference[1:]):
            assert item['actual_a'] == a and item['actual_z'] == z and item['status'] == 0
            assert item['negative_native_samples'] == 0 and item['active_bounds'] == expected
            assert bool(m.regular_box(parameters, *expected, mass_number=a, tables=tables))
            for prefix, field, clip in zip(point.MAP_PREFIXES, ('kf', 'removal', 'p18'), (True, True, False)):
                mapping = {int(k): v for k, v in reference[0]['resolved_A_maps'][field].items()}
                selected = min((k for k in mapping if k >= a), default=max(mapping))
                assert float(n.selected_map(parameters, prefix, a, positive_clip=clip)) == mapping[selected]
        return parameters
    with heavy('Bosted nuclear integral all-XML nominal domain'):
        verify(data, controls)
    expected = np.asarray([item['value'] for item in data[1:]], float)
    assert np.isfinite(expected).all() and (expected > 0).all()
    atomic_json(out/'fixture.json', dict(rows=rows, native=data, keys=keys,
        source_hashes=source, pilot_summary_sha256=sha(args.pilot/'summary.json')))
    for a, z in TARGETS:
        for order in rules:
            key = f'A{a}-order{order}'
            if key in saved['rules'] and len(saved['rules'][key].get('columns', {})) == len(keys):
                saved['rules'][key]['gradient'] = [saved['rules'][key]['columns'][name] for name in keys]
                continue
            def fn(v):
                return m.integral(unpack(v), 10., mass_number=a, charge=z, probe=11, use_mec=True,
                    constants=c, tables=tables, **BOUNDS, w_order=order, q2_order=order).value
            rule = saved['rules'].setdefault(key, dict(columns={}))
            compiled = jax.jit(lambda v, direction: jax.jvp(fn, (v,), (direction,)))
            pending = [(col, name) for col, name in enumerate(keys) if name not in rule['columns']]
            for start in range(0, len(pending), 32):
                with heavy('Bosted nuclear integral bounded32 JVP '+key+' batch'+str(start//32+1)):
                    for col, name in pending[start:start+32]:
                        value, derivative = compiled(theta, jnp.zeros_like(theta).at[col].set(1.))
                        assert np.isfinite(value) and np.isfinite(derivative), name
                        if 'value' in rule:
                            assert float(value) == rule['value']
                        rule['value'] = float(value)
                        rule['columns'][name] = float(derivative)
                        atomic_json(checkpoint, saved)
                        print('Bosted integral JVP saved', key, len(rule['columns']), '/208', name, flush=True)
            rule['gradient'] = [rule['columns'][name] for name in keys]
            atomic_json(checkpoint, saved)
            jax.clear_caches()
    values = np.asarray([saved['rules'][f'A{a}-order12']['value'] for a, _ in TARGETS])
    jac = np.asarray([saved['rules'][f'A{a}-order12']['gradient'] for a, _ in TARGETS])
    old = np.asarray([saved['rules'][f'A{a}-order8']['gradient'] for a, _ in TARGETS])
    scale = np.maximum(abs(np.asarray(theta)), 1e-4)
    value_error = float(np.max(abs(values-expected)/expected))
    grad_refine = float(np.max(abs(jac-old)*scale/values[:, None]))
    atomic_json(out/'refinement.json', dict(native_relative=value_error, gradient_scaled=grad_refine))
    assert value_error < gates['value_relative'] and grad_refine < gates['gradient_refinement']
    for col, key in enumerate(keys):
        if any(item['key'] == key for item in saved['checks']):
            continue
        with heavy('Bosted nuclear integral native two-step XML '+key):
            steps = []
            for fraction in fractions:
                step = fraction*scale[col]
                pair = []
                for sign in (-1, 1):
                    overrides = controls | {key: float(theta[col])+sign*step}
                    changed = native('Fit', rows, overrides)
                    verify(changed, overrides)
                    pair.append(np.asarray([item['value'] for item in changed[1:]], float))
                fd = (pair[1]-pair[0])/(2*step)
                error = float(np.max(abs(fd-jac[:, col])*scale[col]/values))
                latest = dict(step=float(step), scaled_error=error, native_fd=fd.tolist())
                atomic_json(out/'latest-fd.json', dict(key=key, result=latest))
                assert np.isfinite(error) and error < gates['xml_scaled_fd'], (key, error)
                steps.append(latest)
            saved['checks'].append(dict(key=key, steps=steps,
                nonzero_ad_count=int(np.count_nonzero(jac[:, col]))))
            atomic_json(checkpoint, saved)
            print('Bosted nuclear integral all-XML saved', len(saved['checks']), '/208', key, flush=True)
    atomic_json(out/'summary.json', dict(state='passed_bounded_regular_nuclear_box_XML',
        source_hashes=source, native_identity_hash=native.identity_hash,
        values=3, represented_coordinates=208, qualified_coordinates=len(saved['checks']),
        maximum_relative_value=value_error, gradient_refinement=grad_refine,
        maximum_scaled_fd=max(s['scaled_error'] for item in saved['checks'] for s in item['steps']),
        gates=gates, rules=rules, fractions=fractions,
        pilot_summary_sha256=sha(args.pilot/'summary.json'),
        scope='E10 named Fit stationary D/C12/Ar40 e-minus proton-hit, UseMEC true; explicit user W[2.18,2.42]Q2[.08,.24], live configured W[2.2,2.4]Q2[.1,.2], conservative regular rectangle only. Local zero columns retained; no general nuclear total, crossing box or native Integral claim.'))


if __name__ == '__main__':
    main()
