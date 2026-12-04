"""Check the physical column bound under cancelled multirow contractions."""
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.core.compiled import Numerics
from genie_diff_scanner.core.contracts import Current, Interaction, Measure, Parameter, Target
from genie_diff_scanner.core.nieves_scaled_operators import with_yield_scaled_derivatives
from genie_diff_scanner.core.prediction_adapter import compile_prediction, scalar_prediction


@pytest.mark.parametrize('transpose_from_jacobian',[False,True])
@pytest.mark.parametrize('forward_column_batch_size',[0,1,4])
def test_absolute_column_floor_propagates_to_cancelled_jvp_and_vjp(
        transpose_from_jacobian,forward_column_batch_size):
    p = dict(x=1., y=1.)
    interaction = Interaction(14, Current.CC, Target(1000060120,12,6), 'QEL', 2112)
    points = jnp.asarray([[-1.],[1.]])
    names = ('x','y')

    def fine(values, row):
        return scalar_prediction(2.+values['x']-values['y'])

    def model(offset):
        def coarse(values, row):
            correction = offset*row[0]*(values['x']+values['y']-2.)
            return scalar_prediction(2.+values['x']-values['y']+correction)
        return with_yield_scaled_derivatives(compile_prediction(
            dict(schema_version=1,algorithm='test',configuration='fixture',
                 reference_profile='synthetic yield-scaled operators',parameters=p),
            interaction=interaction, observable='nieves_owning_total',coordinates=('condition',),
            measure=Measure((),'GeV^-2','per_nucleus',kind='total'),fine=fine,coarse=coarse,
            numerics=Numerics(relative_tolerance=1e-30,absolute_tolerance=1e-3),
            registry=tuple(Parameter('test','fixture',name,activity='active') for name in names)),
            transpose_from_jacobian=transpose_from_jacobian,
            forward_column_batch_size=forward_column_batch_size)

    stable = model(.0006)
    np.testing.assert_array_equal(stable.jacobian(p,points),[[1.,-1.],[1.,-1.]])
    np.testing.assert_array_equal(stable.jvp(p,points,[2.,2.])[1],[0.,0.])
    np.testing.assert_array_equal(stable.vjp(p,points,[2.,-2.])[1],[0.,0.])

    unstable = model(.002)
    with pytest.raises(ValueError,match='did not converge'):
        unstable.jvp(p,points,[.1,.1])
    with pytest.raises(ValueError,match='did not converge'):
        unstable.vjp(p,points,[.1,-.1])

    if forward_column_batch_size and transpose_from_jacobian:
        saved={}
        def execute(key,evaluate,parameters,query):
            assert parameters==p
            np.testing.assert_array_equal(query,points)
            if key not in saved:saved[key]=evaluate()
            return saved[key]
        resumed=stable.with_column_executor(execute)
        np.testing.assert_array_equal(resumed.jacobian(p,points),[[1.,-1.],[1.,-1.]])
        np.testing.assert_array_equal(resumed.jvp(p,points,[2.,-1.])[1],[3.,3.])
        with pytest.raises(ValueError,match='Nonfinite derivative'):
            resumed.jvp(p,points,[1e308,-1e308])
        # A resumed transpose must still enforce the paired scientific gate.
        count=min(forward_column_batch_size,len(names))
        assert ('coarse',0,count) in saved
        saved[('coarse',0,count)]=jnp.full((2,count),1.1)
        with pytest.raises(ValueError,match='did not converge'):
            resumed.jvp(p,points,[2.,-1.])
        with pytest.raises(ValueError,match='did not converge'):
            resumed.vjp(p,points,[2.,-2.])
        incomplete=stable.with_column_executor(lambda *args:jnp.zeros((1,1)))
        with pytest.raises(ValueError,match='incomplete batch'):
            incomplete.jacobian(p,points)
