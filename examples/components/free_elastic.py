#!/usr/bin/env python3
"""Standalone manifest-loaded free elastic values and matrix-free derivatives."""
import argparse
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from genie_diff_scanner.core import load_model_manifest
from genie_diff_scanner.core.elastic import compile_free_elastic

root = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--manifest', type=Path, default=root/'config/free-elastic-bba07.json')
parser.add_argument('--neutron', action='store_true')
parser.add_argument('--positron', action='store_true')
args = parser.parse_args()
spec = load_model_manifest(args.manifest)
model = compile_free_elastic(spec, target_pdg=2112 if args.neutron else 2212,
                             probe_pdg=-11 if args.positron else 11)
points = jnp.array([[1., .05], [1., .2], [1., .8]])
parameters = dict(spec['parameters'])
prediction = model.evaluate(parameters, points)
direction = jnp.zeros(len(model.free_parameters)).at[-1].set(1.)
_, scale_jvp = model.jvp(parameters, points, direction)
_, sum_vjp = model.vjp(parameters, points, jnp.ones(len(points)))
print(json.dumps({'profile': model.reference_profile, 'units': 'nb/GeV^2 per nucleon',
                  'points': points.tolist(),
                  'coordinate_units': {'energy': 'GeV', 'Q2': 'GeV^2'},
                  'values': prediction.total.tolist(),
                  'value_status': prediction.value_status.tolist(),
                  'parameter_names': model.free_parameters, 'scale_direction_jvp': scale_jvp.tolist(),
                  'sum_vjp': sum_vjp.tolist(),
                  'qualification': dict(spec['qualification'])}, indent=2))
