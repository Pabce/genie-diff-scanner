"""Check normalization and failure propagation of split Coulomb corrections."""
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np

from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import nuclear_coulomb
from genie_diff_scanner.models import nuclear_measure
from genie_diff_scanner.models import nuclear_nieves_local_coulomb as local
from genie_diff_scanner.models import nuclear_nieves_total as total


def test_coulomb_correction_parts_share_global_vertex_weights(monkeypatch):
    vertex = nuclear_measure.VertexRule(jnp.array([1., 2., 3., 4.]),
        jnp.array([.2, .0, .3, .5]), jnp.asarray(10.), jnp.asarray(True), jnp.asarray(False))
    monkeypatch.setattr(local, 'correction_vertex_rule', lambda *args, **kwargs: vertex)

    def signed_response(parameters, template, spec, energy, child, radius, *, controls, **options):
        value = (2.-radius)*controls.coulomb_parameters.scale
        return local.SignedCorrection(value, Status.OK, jnp.asarray(False))

    monkeypatch.setattr(local, 'fixed_radius_correction', signed_response)

    def correction(scale, interval=None, *, part=None):
        controls = total.Controls(coulomb_parameters=nuclear_coulomb.Parameters(scale=scale))
        return local.radial_correction({}, None, None, 1., None, config=None, controls=controls,
            atom_rule=None, momentum_order=2, transfer_orders=(2,2,2), potential_order=2,
            radial_orders=(1,2), front_shells=1, relative_q_shift=.03, initial_mass=.939,
            _radius_slice=interval,_radius_part=part)

    rate = lambda scale, interval: correction(scale,interval).value
    a,b = slice(0,2),slice(2,4)
    assert int(correction(1., None).status)==Status.OK
    np.testing.assert_allclose(rate(1., None), -1.1, atol=2e-16)
    np.testing.assert_allclose(rate(1., a)+rate(1., b), rate(1., None), atol=2e-16)
    padded = jax.jit(lambda start: correction(1.,part=(start,3)).value)
    np.testing.assert_allclose(padded(0)+padded(3), rate(1.,None), atol=2e-16)
    value, tangent = jax.jvp(lambda s:rate(s,None), (1.,), (1.,))
    np.testing.assert_allclose(value,tangent,atol=2e-16)

    def failing_response(*args, **kw):
        return local.SignedCorrection(jnp.asarray(jnp.nan), Status.NONCONVERGED, jnp.asarray(False))

    monkeypatch.setattr(local,'fixed_radius_correction',failing_response)
    bad = correction(1.,None)
    assert int(bad.status)==Status.NONCONVERGED and np.isnan(bad.value)
