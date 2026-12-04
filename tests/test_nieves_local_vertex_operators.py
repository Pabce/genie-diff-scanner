"""Endpoint, amplitude and branch columns retain separate acceptance gates."""
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest
from dataclasses import replace
from genie_diff_scanner.core.compiled import Numerics
from genie_diff_scanner.core.contracts import Current,Interaction,Measure,Parameter,Target
from genie_diff_scanner.core.prediction_adapter import compile_prediction,scalar_prediction
from genie_diff_scanner.core.nieves_local_vertex_operators import with_local_vertex_columns

P={'r':2.,'QEL-CC-XSecScale':3.,'a':1.,'b':2.,'c':3.,'d':4.,'e':5.,'cut':10.}
POINTS=[[1.],[2.]]
def model(amplitude_error=0.,endpoint_error=0.):
 def fine(p,row):
  return scalar_prediction(p['QEL-CC-XSecScale']*(p['r']+row[0]*sum(p[k] for k in 'abcde')))
 def coarse(p,row):
  return scalar_prediction(fine(p,row).total+amplitude_error*(p['a']-P['a']))
 adapter=compile_prediction(dict(schema_version=1,algorithm='test',configuration='test',reference_profile='synthetic separate endpoint gates',parameters=P),interaction=Interaction(14,Current.CC,Target(1000060120,12,6),'QEL',2112),observable='nieves_owning_total',coordinates=('e',),measure=Measure((),'GeV^-2','per_nucleus',kind='total'),fine=fine,coarse=coarse,numerics=Numerics(relative_tolerance=3e-6),registry=tuple(Parameter('test','test',k,activity='active') for k in P))
 def endpoint(p,x):
  f=adapter.kernel(p,x);c=adapter.coarse_kernel(p,x)
  return f+p['QEL-CC-XSecScale'],c+p['QEL-CC-XSecScale']+endpoint_error,1.,jnp.ones(f.shape,dtype=bool)
 return with_local_vertex_columns(adapter,vertex_coordinate='r',endpoint_kernel=endpoint,amplitude_coordinates=tuple('abcde'),inactive_branch_coordinates=('cut',))

def test_complete_columns_preserve_selection_and_multirow_contractions():
 m=model();j=m.jacobian(P,POINTS)
 expected=np.array([[3.,17.,3.,3.,3.,3.,3.,0.],[3.,32.,6.,6.,6.,6.,6.,0.]])
 np.testing.assert_allclose(j,expected)
 direction=np.linspace(-.3,.2,len(P));cotangent=np.array([.4,-.2])
 np.testing.assert_allclose(m.jvp(P,POINTS,direction)[1],expected@direction)
 np.testing.assert_allclose(m.vjp(P,POINTS,cotangent)[1],cotangent@expected)
 subset=replace(m,free_parameters=('e','r','cut','a'))
 np.testing.assert_allclose(subset.jacobian(P,POINTS),expected[:,[6,0,7,2]])

def test_replayed_columns_cannot_bypass_amplitude_or_endpoint_refinement():
 saved={}
 def execute(key,evaluate,*unused):
  if key not in saved:saved[key]=evaluate()
  return saved[key]
 m=model().with_column_executor(execute)
 m.jacobian(P,POINTS)
 saved[('coarse',0,4)]=saved[('coarse',0,4)]+.01
 with pytest.raises(ValueError,match='yield-scaled'):m.vjp(P,POINTS,[.4,-.2])
 with pytest.raises(ValueError,match='vertex derivative'):
  model(endpoint_error=2e-6).jvp(P,POINTS,np.zeros(len(P)))
 with pytest.raises(ValueError,match='yield-scaled'):
  model(amplitude_error=.01).jvp(P,POINTS,np.zeros(len(P)))


def test_momentum_shape_requires_paired_validity_before_any_contraction():
    keys = ('b', 'a', 'QEL-CC-XSecScale')

    def shape_kernel(parameters, points, execute):
        fine = jnp.asarray([2., 4.])
        payload = (fine, fine, jnp.ones(2, dtype=bool))
        return payload if execute is None else execute('shape', lambda: payload, parameters, points)

    base = replace(model(), free_parameters=keys, shape_coordinate='b', shape_kernel=shape_kernel)
    expected = np.array([[2.,3.,17.],[4.,6.,32.]])
    np.testing.assert_allclose(base.jacobian(P,POINTS),expected)
    np.testing.assert_allclose(base.jvp(P,POINTS,[.2,-.4,.1])[1],expected@[.2,-.4,.1])
    np.testing.assert_allclose(base.vjp(P,POINTS,[.1,-.2])[1],np.array([.1,-.2])@expected)

    def conflicting(_, evaluate, *unused):
        coarse,fine,valid = evaluate()
        return coarse+.01,fine,valid

    with pytest.raises(ValueError,match='momentum-shape derivative did not converge'):
        base.with_shape_executor(conflicting).jvp(P,POINTS,[0.,0.,0.])
