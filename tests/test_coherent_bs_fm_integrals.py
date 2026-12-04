"""Analytic support and measure checks; these do not qualify native totals."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.models import coherent_bs as inputs
from genie_diff_scanner.models import coherent_bs_fm_integrals as m
from genie_diff_scanner.models.coherent_rs import limits
from genie_diff_scanner.core.contracts import Status


def fixture():
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root/'src/genie_diff_scanner/assets/coherent_bs_pion_inputs.json').read_text())
    fit = inputs.PionNucleonFit(**{k: jnp.asarray(v, dtype=jnp.float64) for k, v in data['fit'].items()})
    table = inputs.PionNucleusTable(**{k: jnp.asarray(v, dtype=jnp.float64) for k, v in data['nucleus_table'].items()})
    c = inputs.Constants(1.16639e-5, .938272081, .9389187473, .13957018,
                         .1349766, 5.067730716156395, 2.568189461147501, 1e-6)
    p = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in
         {'COH-Ma': 1., 'COH-Ro': 1., 'CabibboAngle': .23,
          'integrator::COH-Q2-max': .05, 'integrator::COH-t-max': .3}.items()}
    options = dict(target_mass=11.174863, lepton_mass=.1056583745,
        current='CC', use_rs_pion_xsec=True, fit=fit,
        nucleus_table=table, constants=c)
    return p, options


def test_live_q_cap_measure_and_angular_support():
    p, options = fixture()
    kw = {k: options[k] for k in ('target_mass', 'lepton_mass', 'current', 'constants')}
    t, nu, e = .05, .3, 3.
    def measure(cap):
        q, w = m.q_nodes(p | {'integrator::COH-Q2-max': cap}, t, nu, e,
                        **kw, order=20, panels=3)
        return jnp.sum(w)
    low = options['lepton_mass']**2*nu/(e-nu)
    value, derivative = jax.jit(jax.value_and_grad(measure))(p['integrator::COH-Q2-max'])
    assert value == pytest.approx(.05-low, rel=3e-13)
    assert derivative == pytest.approx(1., abs=2e-13)
    q, w = m.q_nodes(p, t, nu, e, **kw)
    recoil = t/(2*kw['target_mass']); epi = nu-recoil
    momentum = np.sqrt(epi**2-kw['constants'].pion_mass**2)
    denominator = 2*(recoil*epi-momentum*np.sqrt(recoil**2+t))
    costheta = (t-np.asarray(q)-kw['constants'].pion_mass**2)/denominator
    assert np.all(np.abs(costheta[np.asarray(w)>0]) < 1)


def test_t_measure_cap_tangent_at_response_endpoint():
    p, o = fixture(); e = 3.
    yl = limits(e, o['target_mass'], o['lepton_mass'], current=o['current'], constants=o['constants'])[2]
    # Exact redundant response endpoint equals the live upper integration cap.
    cap = 2*o['target_mass']*(e*yl-o['constants'].pion_mass)
    def measure(tmax):
        return jnp.sum(m.t_nodes(p | {'integrator::COH-t-max': tmax}, e,
                                **o, order=12, panels=3)[1])
    value, derivative = jax.jit(jax.value_and_grad(measure))(cap)
    assert value == pytest.approx(float(cap-o['constants'].epsilon), rel=3e-13)
    assert derivative == pytest.approx(1., abs=3e-13)


def test_nu_measure_is_dnu_over_energy_with_live_panel_roots():
    p, o = fixture(); e = 3.
    def measure(qcap):
        nu, weights = m.nu_nodes(p | {'integrator::COH-Q2-max': qcap}, .05, e,
                                  **o, order=3, panels=2)
        return jnp.sum(weights)
    value, derivative = jax.jit(jax.value_and_grad(measure))(p['integrator::COH-Q2-max'])
    _, _, yl, yh, _, _ = limits(e, o['target_mass'], o['lepton_mass'], current=o['current'], constants=o['constants'])
    assert value == pytest.approx(float(yh-yl), rel=4e-15)
    assert derivative == pytest.approx(0., abs=1e-13)


def test_missing_asset_and_required_consumers():
    p, o = fixture()
    result = m.integral(p, 3., mass_number=12, **(o | {'fit': None}))
    assert result.value_status == Status.MISSING_ASSET
    with pytest.raises(ValueError):
        m.integral({k: v for k, v in p.items() if k != 'integrator::COH-t-max'},
                   3., mass_number=12, **o)
