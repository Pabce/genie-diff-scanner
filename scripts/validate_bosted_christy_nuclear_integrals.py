#!/usr/bin/env python3
"""Bounded nuclear Bosted smooth-box pilot with live cuts and native rules.

This pilot checks values and four moving-cut derivatives. It does not qualify
the other204 represented XML coordinates or the unsupported native Integral.
"""
import argparse
import json
from pathlib import Path

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np

from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import bosted_christy as r
from genie_diff_scanner.models import bosted_christy_nuclear as n
from genie_diff_scanner.models import bosted_christy_nuclear_xsec as point
from genie_diff_scanner.models import bosted_christy_nuclear_integrals as m
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign, sha, digest
from res_mk_validation_lock import heavy
from validate_bosted_christy_nuclear_xsec import load

ROOT = Path(__file__).resolve().parents[1]
GENIE = Path('/Users/pbarham/opt/genie-dev')
CUTS = {r.PREFIX+k: v for k, v in dict(Wmin=2.2, Wmax=2.4, Q2min=.1, Q2max=.2).items()}
TARGETS = ((2, 1), (12, 6), (40, 18))
BOUNDS = dict(w_lower=2.18, w_upper=2.42, q2_lower=.08, q2_upper=.24)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    tablefile = ROOT/'audit/full-port-execution-2026-10-31/bosted-christy/nuclear-source-v1/table-extraction.json'
    tabledata = json.loads(tablefile.read_text())
    assert sha(Path(tabledata['source'])) == tabledata['source_sha256']
    t = tabledata['tables']
    tables = n.SmearingTables(*(jnp.asarray(t[k]) for k in ('fyp', 'xxp', 'fyd', 'avpz', 'avp2', 'fydf', 'avp2f')))
    paths = [GENIE/'src/Physics/Resonance/XSection/BostedChristyEMPXSec.cxx',
             GENIE/'src/Physics/Resonance/XSection/BostedChristyEMPXSec.h',
             ROOT/'reference/bosted_christy_nuclear_integrals.cxx',
             ROOT/'out/reference/bosted-christy-nuclear-integrals-build-command.json']
    native = DirectCampaign(out, ROOT/'out/reference/bosted_christy_nuclear_integrals', paths,
                            genie=GENIE, timeout=240,
                            native_profile='BostedChristy_Fit_nuclear_explicit_regular_box_XSec_not_Integral')
    source_paths = ('src/genie_diff_scanner/models/bosted_christy.py',
                    'src/genie_diff_scanner/models/bosted_christy_xsec.py',
                    'src/genie_diff_scanner/models/bosted_christy_nuclear.py',
                    'src/genie_diff_scanner/models/bosted_christy_nuclear_xsec.py',
                    'src/genie_diff_scanner/models/bosted_christy_nuclear_integrals.py',
                    'scripts/validate_bosted_christy_nuclear_xsec.py',
                    'scripts/validate_bosted_christy_nuclear_integrals.py')
    source = {p: sha(ROOT/p) for p in source_paths}
    source[str(tablefile.relative_to(ROOT))] = sha(tablefile)
    controls = CUTS | {r.PREFIX+'UseMEC': 1}
    rules = (8, 12)
    fractions = (3.125e-6, 7.8125e-7)
    adaptive_tolerances = (1e-7, 1e-9)
    gates = dict(native_rule=2e-10, value_refinement=2e-7,
                 gradient_refinement=2e-5, native_cut_fd=2e-5, adaptive=2e-7)
    def rows(mode, arg1, arg2):
        return [[a, z, 2212, 11, 10., 2.18, 2.42, .08, .24, mode, arg1, arg2] for a, z in TARGETS]
    signature = digest(dict(source=source, native=native.identity_hash, controls=controls,
                            rules=rules, rows=rows(0, 12, 12), fractions=fractions,
                            adaptive_tolerances=adaptive_tolerances, gates=gates))
    checkpoint = out/'progress.json'
    saved = json.loads(checkpoint.read_text()) if checkpoint.exists() else dict(
        signature=signature, rules={}, adaptive={}, checks=[])
    assert saved['signature'] == signature
    with heavy('Bosted nuclear regular-box native nominal12'):
        data = native('Fit', rows(0, 12, 12), controls)
    p, c = load(data[0])
    def verify(reference, overrides):
        parameters, _ = load(reference[0])
        assert reference[0]['use_mec'] is True
        for key, value in overrides.items():
            if key != r.PREFIX+'UseMEC':
                assert float(parameters[key]) == value
        for (a, z), item in zip(TARGETS, reference[1:]):
            assert item['actual_a'] == a and item['actual_z'] == z and item['status'] == 0
            assert item['negative_native_samples'] == 0
            expected = [float(parameters[r.PREFIX+k]) for k in ('Wmin', 'Wmax', 'Q2min', 'Q2max')]
            assert item['active_bounds'] == expected
            assert bool(m.regular_box(parameters, *expected, mass_number=a, tables=tables))
            for prefix, field, clip in zip(point.MAP_PREFIXES, ('kf', 'removal', 'p18'), (True, True, False)):
                mapping = {int(k): v for k, v in reference[0]['resolved_A_maps'][field].items()}
                selected = min((k for k in mapping if k >= a), default=max(mapping))
                assert float(n.selected_map(parameters, prefix, a, positive_clip=clip)) == mapping[selected]
        return parameters
    with heavy('Bosted nuclear regular-box resolved-domain verification'):
        verify(data, controls)
    keys = list(CUTS)
    theta = jnp.asarray([p[k] for k in keys])
    expected = np.asarray([item['value'] for item in data[1:]], float)
    assert np.isfinite(expected).all() and (expected > 0).all()
    atomic_json(out/'fixture.json', dict(rows=rows(0, 12, 12), native=data,
                                       source_hashes=source, cut_keys=keys, gates=gates))
    for a, z in TARGETS:
        for order in rules:
            key = f'A{a}-order{order}'
            if key in saved['rules']:
                continue
            def fn(v):
                pp = p | {key: v[i] for i, key in enumerate(keys)}
                return m.integral(pp, 10., mass_number=a, charge=z, probe=11, use_mec=True,
                                  constants=c, tables=tables, **BOUNDS,
                                  w_order=order, q2_order=order)
            with heavy('Bosted nuclear regular-box value/four-cut gradient '+key):
                result = jax.jit(fn)(theta)
                value, grad = jax.jit(jax.value_and_grad(lambda v: fn(v).value))(theta)
                assert int(result.value_status) == int(Status.OK)
                assert np.isfinite(value) and np.isfinite(np.asarray(grad)).all()
                np.testing.assert_allclose(value, result.value, rtol=2e-13)
                saved['rules'][key] = dict(value=float(value), cut_gradients=np.asarray(grad).tolist(),
                                           value_status=int(result.value_status))
                atomic_json(checkpoint, saved)
                jax.clear_caches()
                print('Bosted nuclear regular box saved', key, float(value), flush=True)
    values = np.asarray([saved['rules'][f'A{a}-order12']['value'] for a, _ in TARGETS])
    old = np.asarray([saved['rules'][f'A{a}-order8']['value'] for a, _ in TARGETS])
    jac = np.asarray([saved['rules'][f'A{a}-order12']['cut_gradients'] for a, _ in TARGETS])
    oldjac = np.asarray([saved['rules'][f'A{a}-order8']['cut_gradients'] for a, _ in TARGETS])
    parameter_scale = np.maximum(abs(np.asarray(theta)), 1e-4)
    native_error = float(np.max(abs(values-expected)/expected))
    value_refine = float(np.max(abs(values-old)/values))
    grad_refine = float(np.max(abs(jac-oldjac)*parameter_scale/values[:, None]))
    atomic_json(out/'refinement.json', dict(native_relative=native_error, value_relative=value_refine,
                                           cut_gradient_scaled=grad_refine))
    assert native_error < gates['native_rule'] and value_refine < gates['value_refinement']
    assert grad_refine < gates['gradient_refinement'], grad_refine
    for tol in adaptive_tolerances:
        key = str(tol)
        if key in saved['adaptive']:
            continue
        with heavy('Bosted nuclear regular-box independent adaptive '+key):
            adaptive = native('Fit', rows(1, tol, 1000000), controls)
            verify(adaptive, controls)
        for item in adaptive[1:]:
            assert item['evaluations'] < 1000000
        error = float(np.max(abs(np.asarray([item['value'] for item in adaptive[1:]])-values)/values))
        assert error < gates['adaptive'], error
        saved['adaptive'][key] = dict(relative_error=error, rows=adaptive[1:])
        atomic_json(checkpoint, saved)
    for col, key in enumerate(keys):
        if any(item['key'] == key for item in saved['checks']):
            continue
        with heavy('Bosted nuclear regular-box two-step moving cut '+key):
            steps = []
            for fraction in fractions:
                step = fraction*parameter_scale[col]
                pair = []
                for sign in (-1, 1):
                    overrides = controls | {key: float(theta[col])+sign*step}
                    changed = native('Fit', rows(0, 12, 12), overrides)
                    verify(changed, overrides)
                    pair.append(np.asarray([item['value'] for item in changed[1:]]))
                fd = (pair[1]-pair[0])/(2*step)
                error = float(np.max(abs(fd-jac[:, col])*parameter_scale[col]/values))
                latest = dict(step=float(step), scaled_error=error, native_fd=fd.tolist())
                atomic_json(out/'latest-fd.json', dict(key=key, result=latest))
                assert np.isfinite(error) and error < gates['native_cut_fd'], (key, error)
                steps.append(latest)
            saved['checks'].append(dict(key=key, steps=steps))
            atomic_json(checkpoint, saved)
            print('Bosted nuclear regular-box cut passed', key, flush=True)
    atomic_json(out/'summary.json', dict(state='passed_bounded_value_and_four_cut_pilot',
        source_hashes=source, native_identity_hash=native.identity_hash, values=3,
        represented_cut_coordinates=4, qualified_cut_coordinates=len(saved['checks']),
        native_relative=native_error, value_refinement=value_refine, cut_gradient_refinement=grad_refine,
        adaptive_relative=max(x['relative_error'] for x in saved['adaptive'].values()),
        maximum_scaled_cut_fd=max(s['scaled_error'] for item in saved['checks'] for s in item['steps']),
        gates=gates, rules=rules, fractions=fractions,
        scope='E10 named Fit stationary D/C12/Ar40 e-minus; user W[2.18,2.42]Q2[.08,.24] clipped by live W[2.2,2.4]Q2[.1,.2], UseMEC true; conservative regular box only. Other204 XML derivatives and native Integral remain unqualified.'))


if __name__ == '__main__':
    main()
