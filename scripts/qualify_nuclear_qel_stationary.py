#!/usr/bin/env python3
"""Stationary CCQE all-XML and live-boundary checks, checkpointed per coordinate.

This compares a pure one-dimensional projection with the independent linked
native adaptive two-angle oracle. It does not qualify a nuclear-state average.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_qel_stationary as s, nuclear_qel_com as q
from genie_diff_scanner.models import nuclear_general as n, free_weak as w
from validate_nuclear_histogram_quadrature import slot as original_slot, save

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT/'audit/full-port-execution-2026-10-31'
BASE = AUDIT/'nuclear-qel-stationary'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
read = lambda p: json.loads(Path(p).read_text())


@contextmanager
def slot(label):
    with original_slot(label):
        yield
    time.sleep(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    out = args.output.resolve()
    assert read(BASE/'pilot-v1/summary.json')['passed']
    prior_path = AUDIT/'nuclear-qel-local/qualification-v1/identity.json'
    prior = read(prior_path)
    build_path = ROOT/'out/reference/nuclear-qel-stationary-build.json'
    build = read(build_path)
    binary = ROOT/'out/reference/nuclear_qel_stationary'
    assert sha(binary) == build['binary_sha256']
    files = {str(ROOT/p): h for p, h in prior['sources'].items()}
    files.update({str(ROOT/p): h for p, h in prior['dependencies'].items()})
    for group in ('native_sources', 'xml', 'pdg'):
        files.update(prior[group])
    files.update({str(ROOT/p): h for p, h in build['sources'].items()})
    for path in (Path(__file__), prior_path, build_path, BASE/'pilot-v1/summary.json',
                 ROOT/'src/genie_diff_scanner/models/nuclear_qel_stationary.py',
                 ROOT/'src/genie_diff_scanner/models/free_weak_com.py',
                 ROOT/'src/genie_diff_scanner/core/contracts.py', ROOT/'uv.lock'):
        files[str(path)] = sha(path)
    assert all(sha(path) == digest for path, digest in files.items())
    pilot = [json.loads(line) for line in (BASE/'pilot-v1/native.jsonl').read_text().splitlines()]
    pilot_receipt = read(BASE/'pilot-v1/native.receipt.json')
    assert sha(BASE/'pilot-v1/native.jsonl') == pilot_receipt['output_sha256']
    images = pilot_receipt['images']
    assert all(sha(path) == digest for path, digest in images.items())
    meta = pilot[0]
    parameters = {key: float(value['value']) for group in ('elastic_registry', 'axial_registry', 'registry')
                  for key, value in meta[group].items() if key in w.cc_parameter_keys()}
    keys = sorted(parameters)
    assert len(keys) == 42
    rows = [[probe, 12, 6, 12. if abs(probe) == 16 else .8,
             0., 0., 0., .0317, 0., .23, .71, 'UseNuclearModel']
            for probe in (12, -12, 14, -14, 16, -16)]
    rows.append([14, 12, 6, .8, 0., 0., 0., .0317, 1.3, .23, .71, 'UseNuclearModel'])
    identity = {'files': files, 'images': images, 'rows': rows, 'parameters': parameters,
                'orders': [32, 64], 'steps': [1e-4, 3e-5],
                'gates': {'value': 3e-8, 'gradient_scaled': 5e-6, 'refinement_scaled': 1e-7},
                'scope': 'C12 stationary UseNuclearModel/Pauli: six signs/flavors at r=0, plus nu_mu r=1.3; no state average',
                'gradient_metric': 'absolute derivative difference times max(abs(coordinate),.1), divided by nominal native cross section',
                'binding_modes_with_gradient_evidence': ['UseNuclearModel']}
    if out.exists():
        assert args.resume and read(out/'identity.json') == identity
    else:
        out.mkdir(parents=True)
        save(out/'identity.json', identity)

    def native(label, requests, overrides=None):
        request = out/(label+'.txt')
        output = out/(label+'.jsonl')
        receipt_path = out/(label+'.receipt.json')
        text = ''.join(' '.join(format(x, '.17g') if isinstance(x, float) else str(x) for x in row)+'\n'
                       for row in requests)
        if request.exists():
            assert request.read_text() == text
        else:
            request.write_text(text)
        command = [str(binary), str(request), str(output), '1', '1e-10']
        command += [key+'='+format(value, '.17g') for key, value in (overrides or {}).items()]
        if receipt_path.exists():
            receipt = read(receipt_path)
            assert receipt['command'] == command and receipt['request_sha256'] == sha(request)
            assert receipt['output_sha256'] == sha(output) and receipt['images'] == images
        else:
            assert not output.exists(), 'Preserve unreceipted native output'
            start = time.monotonic()
            with (out/(label+'.log')).open('w') as log:
                result = subprocess.run(command, env=dict(os.environ, GENIE='/Users/pbarham/opt/genie-dev'),
                                        stdout=log, stderr=subprocess.STDOUT)
            assert result.returncode == 0, label
            save(receipt_path, {'command': command, 'request_sha256': sha(request),
                               'output_sha256': sha(output), 'images': images,
                               'seconds': time.monotonic()-start})
        parsed = [json.loads(line) for line in output.read_text().splitlines()]
        actual = {key: float(value['value']) for group in ('elastic_registry', 'axial_registry', 'registry')
                  for key, value in parsed[0][group].items() if key in keys}
        assert actual == {**parameters, **(overrides or {})}, 'Resolved native parameter mismatch'
        assert set(p for p in parsed[0]['loaded_images'] if Path(p).is_file()) == set(images)
        assert len(parsed) == len(requests)+1
        for expected, result in zip(requests, parsed[1:]):
            assert [result[k] for k in ('probe', 'a', 'z', 'energy')] == expected[:4]
            assert result['momentum'] == expected[4:7]
            assert [result[k] for k in ('removal_input', 'radius', 'cosine', 'phi', 'binding_mode')] == expected[7:]
            assert result['integration_failures'] == 0 and np.isfinite(result['value'])
        return parsed[1:]

    with slot('Stationary gradient baseline: seven native states'):
        baseline = native('nominal', rows)
    ff_vector = jnp.asarray([parameters[key] for key in keys])
    options = {'gf': meta['gf'], 'pion_mass': meta['pion_mass'], 'q2_min': meta['q2_min']}
    pure = []
    for index, (request, row) in enumerate(zip(rows, baseline)):
        path = out/f'pure-{index}.json'
        if path.exists():
            pure.append(read(path))
            continue
        spec = q.Spec(n.Target(row['a'], row['z'], row['probe'] > 0), row['probe'], row['binding_mode'])
        other = n.Target(row['a'], row['z'], row['probe'] < 0)
        state = s.State(*(row[key] for key in ('removal_input', 'nucleus_mass', 'remnant_mass',
                                              'isobar_mass', 'kf_initial', 'kf_final', 'pauli_kf')))
        coordinates = jnp.asarray([row['energy'], row['removal_input'], row['radius']])

        def evaluate(ff, coordinates, order):
            energy, removal, radius = coordinates
            kfi = n.local_fermi_momentum(radius, spec.target, hbarc=meta['local_hbarc'])
            kff = n.local_fermi_momentum(radius, other, hbarc=meta['local_hbarc'])
            kfp = n.local_fermi_momentum(radius, other, hbarc=meta['pauli_hbarc'])
            current = state._replace(removal=removal, kf_initial=kfi, kf_final=kff, pauli_kf=kfp)
            return s.integral(dict(zip(keys, ff)), current, spec, energy, order=order, **options).total

        with slot(f'Stationary integrated gradients {index+1}/{len(rows)}'):
            assert all(sha(path) == digest for path, digest in files.items())
            kfs = [float(n.local_fermi_momentum(row['radius'], target, hbarc=meta[hbarc]))
                   for target, hbarc in ((spec.target, 'local_hbarc'), (other, 'local_hbarc'), (other, 'pauli_hbarc'))]
            np.testing.assert_allclose(kfs, [state.kf_initial, state.kf_final, state.pauli_kf], rtol=2e-14)
            result = []
            for order in identity['orders']:
                fn = jax.jit(jax.value_and_grad(lambda ff, coords: evaluate(ff, coords, order), argnums=(0, 1)))
                value, gradients = fn(ff_vector, coordinates)
                jax.block_until_ready((value, gradients))
                result.append({'order': order, 'value': float(value), 'ff_gradient': np.asarray(gradients[0]).tolist(),
                               'coordinate_gradient': np.asarray(gradients[1]).tolist()})
            nominal = max(abs(row['value']), 1e-28)
            ff_scale = np.maximum(np.abs(np.asarray(ff_vector)), .1)
            input_scale = np.maximum(np.abs(np.asarray(coordinates)), .1)
            value_error = abs(result[-1]['value']-row['value'])/nominal
            ff_error = float(np.max(np.abs(np.subtract(result[1]['ff_gradient'], result[0]['ff_gradient']))*ff_scale/nominal))
            input_error = float(np.max(np.abs(np.subtract(result[1]['coordinate_gradient'], result[0]['coordinate_gradient']))*input_scale/nominal))
            record = {'index': index, 'request': request, 'native': row['value'], 'rules': result,
                      'native_value_error': value_error, 'ff_refinement': ff_error, 'input_refinement': input_error}
            save(path, record)
            pure.append(record)
            print({key: value for key, value in record.items() if key != 'rules'}, flush=True)
            assert value_error < 3e-8 and max(ff_error, input_error) < 1e-7
            assert np.isfinite(np.asarray(result[-1]['ff_gradient'])).all()
            assert np.isfinite(np.asarray(result[-1]['coordinate_gradient'])).all()
    assert all(row['native_value_error'] < 3e-8 and max(row['ff_refinement'], row['input_refinement']) < 1e-7 for row in pure)
    checks = []
    names = [*keys, 'energy', 'removal', 'radius']
    for coordinate in names:
        path = out/(coordinate+'-check.json')
        if path.exists():
            checks.append(read(path))
            continue
        results = []
        with slot(f'Stationary native FD {len(checks)+1}/{len(names)} {coordinate}'):
            assert all(sha(path) == digest for path, digest in files.items())
            assert all(sha(path) == digest for path, digest in images.items())
            for fraction in identity['steps']:
                pair = []
                steps = []
                for sign in (-1, 1):
                    requests = [list(row) for row in rows]
                    if coordinate in keys:
                        scale = max(abs(parameters[coordinate]), .1)
                        steps = [fraction*scale]*len(rows)
                        overrides = {coordinate: parameters[coordinate]+sign*steps[0]}
                    else:
                        column = {'energy': 3, 'removal': 7, 'radius': 8}[coordinate]
                        steps = [fraction*max(abs(row[column]), .1) for row in rows]
                        overrides = None
                        # r=0 is a boundary of the radial domain; only the
                        # final interior-radius fixture receives a radius FD.
                        if coordinate == 'radius':
                            requests, steps = [requests[-1]], [steps[-1]]
                        for row, step in zip(requests, steps):
                            row[column] += sign*step
                    values = native(f'{coordinate}-{fraction}-{sign}', requests, overrides)
                    pair.append(np.asarray([row['value'] for row in values]))
                derivative = (pair[1]-pair[0])/(2*np.asarray(steps))
                indices = [len(rows)-1] if coordinate == 'radius' else list(range(len(rows)))
                if coordinate in keys:
                    expected = np.asarray([pure[i]['rules'][-1]['ff_gradient'][keys.index(coordinate)] for i in indices])
                else:
                    j = ['energy', 'removal', 'radius'].index(coordinate)
                    expected = np.asarray([pure[i]['rules'][-1]['coordinate_gradient'][j] for i in indices])
                scaled = abs(derivative-expected)*(np.asarray(steps)/fraction)/np.asarray([abs(baseline[i]['value']) for i in indices])
                results.append({'fraction': fraction, 'indices': indices, 'native_fd': derivative.tolist(),
                                'jax_ad': expected.tolist(), 'scaled_error': scaled.tolist()})
                print(coordinate, fraction, 'maximum scaled FD error', float(max(scaled)), flush=True)
                assert np.isfinite(scaled).all() and max(scaled) < 5e-6
            record = {'coordinate': coordinate, 'checks': results}
            save(path, record)
            checks.append(record)
            save(out/'progress.json', checks)
    assert len(checks) == 45
    assert all(max(check['scaled_error']) < 5e-6 for record in checks for check in record['checks'])
    save(out/'summary.json', {'passed': True, 'scope': identity['scope'], 'all_xml_coordinates': 42,
         'direct_input_coordinates': ['energy', 'removal', 'radius'], 'native_stencils': 90,
         'maximum_scaled_native_fd_error': max(max(check['scaled_error']) for record in checks for check in record['checks']),
         'maximum_integrated_gradient_refinement': max(max(row['ff_refinement'], row['input_refinement']) for row in pure),
         'value_cases': len(rows), 'full_nuclear_QE_acceptance': False,
         'excluded': ['Exact support/weak_q2_limits ties', 'Other targets', 'Other binding-mode gradients',
                      'State/vertex averages', 'High-energy model dispatch'], 'checks': checks})


if __name__ == '__main__':
    main()
