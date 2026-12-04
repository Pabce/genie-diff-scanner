import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.core.compiled import Numerics
from genie_diff_scanner.core.contracts import Current, Interaction, Measure, Parameter, Prediction, Status, Target
from genie_diff_scanner.core.nuclear_elastic_folding import _PauliBinPrediction
from genie_diff_scanner.core.prediction_adapter import compile_prediction


jax.config.update('jax_enable_x64', True)


def adapter(displacement=0., status=Status.OK):
    interaction = Interaction(14,Current.NC,Target(1000060120,12,6),'QEL',2112)
    spec = {'schema_version':1,'algorithm':'genie::AhrensNCELPXSec','configuration':'Default',
            'reference_profile':'Every row and column checked before transpose',
            'parameters':{'first':0.,'second':0.}}

    def response(delta):
        def point(p,row):
            value = 1.+p['first']*(2.+delta*row[0])+p['second']*(3.-delta*row[0])
            return Prediction(jnp.atleast_1d(value),jnp.array([Status.OK]),
                              jnp.array([status]),jnp.zeros(1))
        return point

    declared = tuple(Parameter('genie::AhrensNCELPXSec','resolved XML',key,activity='active')
                     for key in spec['parameters'])
    model = compile_prediction(spec, interaction=interaction,observable='lepton_energy_bin',
        coordinates=('probe_energy',),measure=Measure((),'GeV^-2','per_nucleon','integral'),
        fine=response(0.),coarse=response(displacement),numerics=Numerics(relative_tolerance=1e-6),
        registry=declared)
    return _PauliBinPrediction(**vars(model))


def test_full_transpose_matches_forward_and_direct_reverse():
    model=adapter()
    parameters={'first':.2,'second':.1}
    points=[[-1.],[1.]]
    cotangent=jnp.array([.2,.6])
    value,result=model.vjp(parameters,points,cotangent)
    matrix=model.jacobian(parameters,points)
    np.testing.assert_allclose(result,cotangent@matrix,rtol=2e-15)
    fn,selected,_=model._selected(parameters,points)
    native_value,pullback=jax.vjp(fn,selected)
    np.testing.assert_array_equal(value,native_value)
    np.testing.assert_allclose(result,pullback(cotangent)[0],rtol=2e-15)
    assert model.vjp_method=='checked_full_forward_transpose'


@pytest.mark.parametrize('cotangent',([1.,1.],[0.,0.],[1.,-1.]))
def test_full_transpose_keeps_failed_columns_before_cancellation(cotangent):
    with pytest.raises(ValueError,match='Derivative quadrature refinement'):
        adapter(.01).vjp({'first':0.,'second':0.},[[-1.],[1.]],cotangent)


def test_full_transpose_keeps_undefined_state_even_for_zero_cotangent():
    with pytest.raises(ValueError):
        adapter(status=Status.UNDEFINED_DERIVATIVE).vjp(
            {'first':0.,'second':0.},[[-1.],[1.]],[0.,0.])


@pytest.mark.parametrize('cotangent',([1.],[0.,float('nan')]))
def test_full_transpose_rejects_malformed_cotangent(cotangent):
    with pytest.raises(ValueError,match='VJP cotangent'):
        adapter().vjp({'first':0.,'second':0.},[[-1.],[1.]],cotangent)


@pytest.mark.parametrize('direction',([0.,0.],[1.,1.]))
def test_full_forward_keeps_failed_columns_before_direction_contraction(direction):
    with pytest.raises(ValueError,match='Derivative quadrature refinement'):
        adapter(.01).jvp({'first':0.,'second':0.},[[-1.],[1.]],direction)


def test_checked_full_forward_matches_direct_jvp():
    model=adapter()
    parameters={'first':.2,'second':.1}
    points=[[-1.],[1.]]
    direction=jnp.array([.4,.7])
    value,tangent=model.jvp(parameters,points,direction)
    fn,selected,_=model._selected(parameters,points)
    expected_value,expected=jax.jvp(fn,(selected,),(direction,))
    np.testing.assert_array_equal(value,expected_value)
    np.testing.assert_allclose(tangent,expected,rtol=2e-15)
