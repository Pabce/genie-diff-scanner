"""Stationary free-neutron CCQE, with selected live XML derivatives."""
from pathlib import Path
import jax
jax.config.update('jax_enable_x64', True)

from genie_diff_scanner.core import compile_model, load_model_manifest
from genie_diff_scanner.core.contracts import Current, Interaction, Target

ROOT = Path(__file__).resolve().parents[2]
spec = load_model_manifest(ROOT/'config/free-ccqe-com.json')
state = Interaction(14, Current.CC, Target(2112, 1, 0, 'nucleon'), 'QEL', 2112)
model = compile_model(spec, interaction=state, observable='support_split_total',
                      free_parameters=('QEL-Ma', 'QEL-CC-XSecScale'))
points = [[1.], [5.]]  # Incident energy in GeV.
prediction = model.evaluate(spec['parameters'], points)
print('Total [GeV^-2 per neutron]:', prediction.total)
print('Value statuses:', prediction.value_status)
print('Selected XML Jacobian:', model.jacobian(spec['parameters'], points))
