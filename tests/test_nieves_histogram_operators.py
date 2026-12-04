"""Mixed histogram and amplitude operators preserve every selected column gate."""
from dataclasses import replace
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.core.compiled import Numerics
from genie_diff_scanner.core.contracts import Current,Interaction,Measure,Parameter,Target
from genie_diff_scanner.core.prediction_adapter import compile_prediction,scalar_prediction
from genie_diff_scanner.core.nieves_histogram_operators import with_fixed_bin_columns

P={'s':2.,'t':4.,'QEL-CC-XSecScale':3.,'a':1.,'b':2.,'c':3.,'d':4.,'e':5.,'r':1.4,'cut':10.}
POINTS=[[1.],[2.]]

def model(shape_error=0.,amplitude_error=0.,shape_valid=True):
    def fine(p,row):
        return scalar_prediction(p['QEL-CC-XSecScale']*(p['s']+2*p['t']+row[0]*sum(p[k] for k in 'abcde')))
    def coarse(p,row):
        return scalar_prediction(fine(p,row).total+amplitude_error*(p['a']-P['a']))
    adapter=compile_prediction(dict(schema_version=1,algorithm='test',configuration='test',reference_profile='mixed histogram amplitude gate',parameters=P),
        interaction=Interaction(14,Current.CC,Target(1000060120,12,6),'QEL',2112),observable='nieves_owning_total',
        coordinates=('e',),measure=Measure((),'GeV^-2','per_nucleus',kind='total'),fine=fine,coarse=coarse,
        numerics=Numerics(relative_tolerance=3e-6),registry=tuple(Parameter('test','test',k,activity='active') for k in P))
    def shape(p,x):
        high=jnp.broadcast_to(p['QEL-CC-XSecScale']*jnp.array([1.,2.]),(len(x),2))
        return high+shape_error,high,jnp.full((len(x),),shape_valid)
    return with_fixed_bin_columns(adapter,coordinates=('s','t'),kernel=shape,
        amplitude_coordinates=(*'abcde','QEL-CC-XSecScale'),inactive_branch_coordinates=('r','cut'))

def test_mixed_shape_amplitude_selection_and_contractions():
    m=model();expected=np.array([[3.,6.,25.,3.,3.,3.,3.,3.,0.,0.],[3.,6.,40.,6.,6.,6.,6.,6.,0.,0.]])
    np.testing.assert_allclose(m.jacobian(P,POINTS),expected)
    direction=np.linspace(-.4,.3,len(P));cotangent=np.array([.7,-.2])
    np.testing.assert_allclose(m.jvp(P,POINTS,direction)[1],expected@direction)
    np.testing.assert_allclose(m.vjp(P,POINTS,cotangent)[1],cotangent@expected)
    subset=replace(m,free_parameters=('e','s','r','t','a'))
    np.testing.assert_allclose(subset.jacobian(P,POINTS),expected[:,[7,0,8,1,3]])
    amplitude=replace(model(shape_valid=False),free_parameters=('e','a'))
    np.testing.assert_allclose(amplitude.jacobian(P,POINTS),expected[:,[7,3]])

def test_cancellation_and_replay_cannot_bypass_either_refinement():
    saved={}
    def execute(key,evaluate,*unused):
        if key not in saved:saved[key]=evaluate()
        return saved[key]
    m=model().with_column_executor(execute);m.jacobian(P,POINTS)
    saved[('coarse',0,4)]=saved[('coarse',0,4)]+.01
    with pytest.raises(ValueError,match='yield-scaled'):m.vjp(P,POINTS,[.7,-.2])
    for other in (model(shape_error=.01),model(amplitude_error=.01)):
        with pytest.raises(ValueError,match='yield-scaled'):other.jvp(P,POINTS,np.zeros(len(P)))
    with pytest.raises(ValueError,match='unavailable'):
        model(shape_valid=False).jvp(P,POINTS,np.zeros(len(P)))
