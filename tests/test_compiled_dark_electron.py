from dataclasses import replace
import copy
import json
from pathlib import Path

import jax
jax.config.update('jax_enable_x64', True)
import numpy as np
import pytest

from genie_diff_scanner.core import Current, Interaction, Target, Status, compile_model
from genie_diff_scanner.core.dark_electron import POINT, BIN, YLIM, TOTAL, DarkElectronNumerics
from genie_diff_scanner.core.composition import compile_sum

ROOT=Path(__file__).resolve().parents[1]

def model(observable=POINT, mode=0, free=False, **kwargs):
    spec=json.loads((ROOT/f'config/dark-electron-velocity{mode}.json').read_text())
    spec['selectors']['assume_free_electron']=free
    state=Interaction(2000010000,Current.EXOTIC,Target(1000060120,12,6),'DMElectron')
    return compile_model(spec,interaction=state,observable=observable,**kwargs),spec


def test_density_and_fresh_total_have_distinct_free_bit_contracts():
    for observable,points in ((POINT,[[1.,.95],[10.,.8]]),(BIN,[[1.,.94,.98],[10.,.7,.9]]),
                              (YLIM,[[1.],[10.]]),(TOTAL,[[1.],[10.]])):
        nucleus,s=model(observable)
        free,_=model(observable,free=True)
        a=nucleus.evaluate(s['parameters'],points).total
        b=free.evaluate(s['parameters'],points).total
        np.testing.assert_allclose(a,b if observable==TOTAL else b*6,rtol=3e-15)
        assert free.measure.normalization==('per_nucleus' if observable==TOTAL else 'per_electron')
        np.testing.assert_allclose(nucleus.jacobian(s['parameters'],points),
                                   free.jacobian(s['parameters'],points)*(1 if observable==TOTAL else 6),rtol=3e-13,atol=1e-25)


@pytest.mark.parametrize('mode',[0,2])
def test_full_selected_and_empty_operators(mode):
    m,s=model(TOTAL,mode=mode);p=s['parameters'];x=[[.2],[1.],[10.]]
    jac=m.jacobian(p,x);direction=np.linspace(-.3,.4,len(m.free_parameters));weights=np.array([1.,-.7,.2])
    np.testing.assert_allclose(m.jvp(p,x,direction)[1],jac@direction,rtol=3e-13,atol=1e-27)
    np.testing.assert_allclose(m.vjp(p,x,weights)[1],weights@jac,rtol=3e-13,atol=1e-27)
    subset=replace(m,free_parameters=m.free_parameters[-2:])
    np.testing.assert_allclose(subset.jacobian(p,x),jac[:,-2:],rtol=3e-13,atol=1e-27)
    empty=replace(m,free_parameters=())
    assert empty.jacobian(p,x).shape==(3,0)
    np.testing.assert_array_equal(empty.jvp(p,x,[])[1],np.zeros(3))
    assert empty.vjp(p,x,weights)[1].shape==(0,)
    for key in m.inactive_parameters:
        with pytest.raises(ValueError):model(mode=mode,free_parameters=[key])
        np.testing.assert_array_equal(m.evaluate(p,x).total,m.evaluate({**p,key:p[key]+.8},x).total)


def test_raw_signed_values_empty_and_invalid_cases_remain_distinct():
    m,s=model(mode=2);p=s['parameters']
    negative=m.evaluate(p,[[1.,0.]])
    assert negative.values[0,0]<0 and negative.value_status[0,0]==Status.UNQUALIFIED
    assert np.isnan(negative.total[0])
    with pytest.raises(ValueError):m.jacobian(p,[[1.,0.]])
    assert m.raw_prediction(p,[[10.,.8]]).gradient_status[0,0]==Status.UNQUALIFIED
    assert m.evaluate(p,[[.1,.8]]).value_status[0,0]==Status.INVALID_INPUT
    b,_=model(BIN,mode=2)
    assert b.evaluate(p,[[1.,.8,.8]]).value_status[0,0]==Status.PHYSICAL_ZERO
    assert b.evaluate(p,[[1.,.9,.8]]).value_status[0,0]==Status.INVALID_INPUT
    with pytest.raises(ValueError):b.evaluate({**p,'ZpCoupling':float('nan')},[[1.,.8,.8]])


def test_pole_crossing_does_not_receive_quadrature_certificate():
    m,s=model(BIN,numerics=DarkElectronNumerics(relative_tolerance=1e99,derivative_tolerance=1e99))
    pole=1+.3**2/(2*10*.0005109989461)
    x=[[10.,pole-.1,pole+.1]]
    result=m.evaluate(s['parameters'],x)
    assert result.value_status[0,0]==Status.UNQUALIFIED
    assert result.gradient_status[0,0]==Status.UNDEFINED_DERIVATIVE
    with pytest.raises(ValueError):m.jacobian(s['parameters'],x)


def test_point_pole_roundoff_and_negative_bin_edge_are_rejected():
    m,s=model(POINT,mode=2);p=s['parameters']
    x=[[1000.,1+.3**2/(2*1000*.0005109989461)]]
    result=m.evaluate(p,x)
    assert result.value_status[0,0]==Status.UNQUALIFIED
    assert result.gradient_status[0,0]==Status.UNDEFINED_DERIVATIVE
    with pytest.raises(ValueError):m.jacobian(p,x)
    b,_=model(BIN,mode=2)
    root=.9072857321706973
    x=[[1.,root-1e-8,root+.01]]
    assert b.raw_prediction(p,x).value_status[0,0]==Status.OK
    assert b.evaluate(p,x).value_status[0,0]==Status.UNQUALIFIED
    with pytest.raises(ValueError):b.jacobian(p,x)


def test_negative_quadratic_minimum_between_bin_nodes_is_rejected():
    m,s=model(BIN,mode=0);p={**s['parameters'], 'DarkLeftCharge':1., 'DarkRightCharge':1.,
                            'ElectronLeftCharge':1., 'ElectronRightCharge':1.}
    # Pure vector numerator: y² + r*y + 1-r. Choose a narrow negative
    # interval around its minimum that both production rules miss.
    r=2*np.sqrt(2)-2+1e-10
    energy=(.0005109989461+.1**2/.0005109989461)/r
    center=-r/2
    x=[[energy,center-.3,center+.5]]
    assert m.raw_prediction(p,x).value_status[0,0]==Status.OK
    assert m.evaluate(p,x).value_status[0,0]==Status.UNQUALIFIED
    with pytest.raises(ValueError):m.jacobian(p,x)


def test_nonfinite_guard_arithmetic_fails_closed():
    import jax.numpy as jnp
    point,s=model(POINT)
    assert not bool(point.pole_kernel(jnp.asarray([[1e308,1e300]]))[0,0])
    b,_=model(BIN)
    assert bool(b.interval_kernel(s['parameters'],jnp.asarray([[1e308,1e300,2e300]]))[0,0])


def test_checked_single_component_keeps_failure_and_shared_selection():
    m,s=model(TOTAL);p=s['parameters'];x=[[1.],[10.]]
    total=compile_sum({'dark':m},required_components=('dark',),
                      parameter_bindings={'dark':{k:k for k in m.parameter_names}},free_parameters=m.free_parameters)
    np.testing.assert_allclose(total.jacobian(p,x),m.jacobian(p,x),rtol=2e-13,atol=1e-27)
    np.testing.assert_allclose(total.vjp(p,x,[1.,-.2])[1],m.vjp(p,x,[1.,-.2])[1],rtol=2e-13,atol=1e-27)
    assert np.isnan(total.evaluate(p,[[.1]]).total[0])
    with pytest.raises(ValueError):total.jvp(p,[[.1]],np.zeros(len(m.free_parameters)))


def test_manifest_and_numerical_guards():
    m,s=model()
    for field,value in (('schema_version',True),('parameters',{})):
        with pytest.raises(ValueError):compile_model({**s,field:value},interaction=m.interaction,observable=POINT)
    bad=copy.deepcopy(s);bad['selectors']['velocity-mode']=2
    with pytest.raises(ValueError):compile_model(bad,interaction=m.interaction,observable=POINT)
    with pytest.raises(ValueError):DarkElectronNumerics(fine_order=16)
    with pytest.raises(ValueError):m.jvp(s['parameters'],[[10.,.8]],[1.])
    with pytest.raises(ValueError):replace(m,free_parameters=('ZpCoupling','ZpCoupling')).jacobian(s['parameters'],[[10.,.8]])
