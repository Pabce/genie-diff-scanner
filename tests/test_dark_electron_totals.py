import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import dark_electron_totals as model
from genie_diff_scanner.core import Target,Status

ROOT=Path(__file__).resolve().parents[1]
F=json.loads((ROOT/'audit/full-port-execution-2026-10-31/dark-electron/integral-pilot-v1/Velocity0-inputs.json').read_text())
H=F['header'];P=F['parameters']
OPTS=dict(target=Target(1000060120,12,6),probe_pdg=2000010000,velocity_mode=0,
          dark_mass=H['dark_mass'],mediator_mass=H['mediator_mass'],
          electron_mass=H['electron_mass'],epsilon=H['epsilon'])


def test_native_copy_resets_free_bit_and_retains_target_count():
    a=model.prediction(P,1.,**OPTS)
    b=model.prediction(P,1.,**OPTS,assume_free_electron=True)
    c=model.prediction(P,1.,**{**OPTS,'target':Target(1000010010,1,1)},assume_free_electron=True)
    assert a.value_status[0]==Status.OK
    np.testing.assert_array_equal(a.values,b.values)
    np.testing.assert_allclose(a.values,6*c.values,rtol=3e-15)


def test_total_energy_derivative_and_invalid_service_input():
    fn=lambda e:model.prediction(P,e,**OPTS).values[0]
    ad=jax.grad(fn)(1.);h=1e-4
    fd=(fn(1.-2*h)-8*fn(1.-h)+8*fn(1.+h)-fn(1.+2*h))/(12*h)
    np.testing.assert_allclose(ad,fd,rtol=2e-8)
    for epsilon in (-1.,0.,jnp.nan):
        assert model.prediction(P,1.,**{**OPTS,'epsilon':epsilon}).value_status[0]==Status.INVALID_INPUT
