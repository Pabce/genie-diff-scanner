#!/usr/bin/env python3
"""Compare verified native fold checkpoints to a prepared moving-cut measure."""
import argparse
import json
from pathlib import Path

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np

from genie_diff_scanner.observables import cut_density_c12 as cut
from benchmark_xml_fit import digest, save
from check_cut_fit import load
from validation_progress import progress


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preparation', type=Path, required=True)
    ap.add_argument('--reference', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with progress('Load and verify Gaussian measures'):
        _, _, plans, identity = load(args.preparation)
    native_identity = json.loads((args.reference/'identity.json').read_text())
    if native_identity['data'] != identity['data']:
        raise ValueError('Native and differentiable data identities differ')
    from genie_diff_scanner.observables.c12 import Parameters
    p = Parameters()
    evaluate = jax.jit(cut.values)
    reports = []
    for wc in [1.69, 1.6, 1.4]:
        path = args.reference/f'cut-{wc}.jsonl'
        receipt = json.loads(path.with_suffix('.receipt.json').read_text())
        if digest(path) != receipt['output_sha256']:
            raise ValueError('Native checkpoint hash mismatch')
        indices = receipt['request']['indices']
        if receipt['request']['command'][-2:] != [f'Wcut={wc}', 'NRB-EM-XSecScale=1.2']:
            raise ValueError('Unexpected native parameters')
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        native = np.asarray([[r['res'], r['dis']] for r in rows if 'res' in r])
        physical = p._replace(inelastic=p.inelastic._replace(
            common=p.inelastic.common._replace(wcut=wc),
            dis=p.inelastic.dis._replace(nrb_scale=1.2)))
        positions = [identity['indices'].index(i) for i in indices]
        plan = jax.tree.map(lambda x: x[jnp.asarray(positions)], plans[1])
        prediction = np.asarray(evaluate(plan, physical))
        relative = abs(prediction-native)/abs(native)
        passed = bool(np.isfinite(prediction).all() and np.isfinite(native).all()
                      and np.all(relative < .005))
        reports.append(dict(Wcut=wc, indices=indices, nrb=1.2,
                            jax=prediction.tolist(), scanner=native.tolist(),
                            relative_error=relative.tolist(), passed=passed,
                            native_output_sha256=digest(path)))
        save(args.out/'comparison.json', reports)
        print(f'Wcut={wc}: RES/DIS max relative errors {relative.max(axis=0)}, pass={passed}', flush=True)
    save(args.out/'identity.json', dict(
        preparation_identity_sha256=digest(args.preparation/'identity.json'),
        native_identity_sha256=digest(args.reference/'identity.json'),
        driver_sha256=digest(__file__),
        consumer_sha256=digest(Path(__file__).resolve().parents[1]/'src/genie_diff_scanner/numerics/cut_measure.py')))
    if not all(r['passed'] for r in reports):
        raise RuntimeError('Native component comparison failed')


if __name__ == '__main__':
    main()
