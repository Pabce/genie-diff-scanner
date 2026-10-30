"""Feasible directional stencils and provenance checks without physics runs."""
import importlib
from pathlib import Path
import numpy as np
import pytest


@pytest.fixture
def checker(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]/'scripts'))
    return importlib.import_module('check_all_xml_directions')


def test_projected_directions_are_repeatable_unit_vectors_in_all_coordinates(checker):
    z=np.full(36,.5);project=lambda x:np.clip(x,0.,1.)
    feasible=lambda x:bool(np.all((x>=0)&(x<=1)))
    first=checker.projected_directions(z,project,feasible)
    assert first==checker.projected_directions(z,project,feasible)
    assert len(first)==3
    for record in first:
        direction=np.array(record['direction'])
        assert np.count_nonzero(direction)==36
        np.testing.assert_allclose(np.linalg.norm(direction),1.)
        assert feasible(z+record['projected_distance']*direction)


def test_projection_failure_shrinks_before_giving_up(checker):
    z=np.zeros(2)
    def project(x):
        if np.linalg.norm(x)>2e-4:raise ValueError('Outside projection domain')
        return x
    rows=checker.projected_directions(z,project,lambda x:True,count=1)
    assert rows[0]['projection_shrinks']==3


def test_central_derivative_matches_quadratic_components(checker):
    matrix=np.arange(24,dtype=float).reshape(3,2,4)/20
    z=np.array([.2,-.4,.3,.1]);direction=np.array([1.,-2.,2.,1.]);direction/=np.linalg.norm(direction)
    function=lambda x:np.einsum('pcj,j->pc',matrix,x*x)
    derivative,record=checker.directional_difference(function,z,direction,1e-4,lambda x:True)
    expected=np.einsum('pcj,j->pc',matrix,2*z*direction)
    np.testing.assert_allclose(derivative,expected,rtol=1e-10,atol=1e-12)
    assert record['stencil']=='central' and not record['one_sided'] and record['h']==1e-4


@pytest.mark.parametrize('sign,stencil',[(1,'forward_second_order'),(-1,'backward_second_order')])
def test_boundary_uses_second_order_feasible_side(checker,sign,stencil):
    calls=[]
    def function(x):
        assert x[0]>=0;calls.append(x.copy())
        return np.array([[3+2*x[0]+5*x[0]**2]])
    derivative,record=checker.directional_difference(function,np.array([0.]),np.array([float(sign)]),
                                                    1e-3,lambda x:x[0]>=0,origin=np.array([[3.]]))
    np.testing.assert_allclose(derivative,[[2*sign]],atol=1e-10)
    assert record['stencil']==stencil and record['one_sided'] and len(calls)==2


def test_thin_feasible_interval_shrinks_without_projecting_stencil(checker):
    calls=[];z=np.array([1e-6]);direction=np.array([1.])
    feasible=lambda x:bool(0<x[0]<2e-6)
    def function(x):
        assert feasible(x);calls.append(x.copy());return x*x
    derivative,record=checker.directional_difference(function,z,direction,1e-4,feasible)
    np.testing.assert_allclose(derivative,2*z)
    assert record['shrink_count']==7 and record['stencil']=='central'
    np.testing.assert_array_equal(calls[0],z-record['h']*direction)
    np.testing.assert_array_equal(calls[1],z+record['h']*direction)


def test_nonfinite_and_no_feasible_stencil_are_explicit(checker):
    with pytest.raises(ValueError,match='Nonfinite'):
        checker.directional_difference(lambda x:np.nan,np.zeros(1),np.ones(1),1e-4,lambda x:True)
    with pytest.raises(ValueError,match='No feasible'):
        checker.directional_difference(lambda x:x,np.zeros(1),np.ones(1),1e-4,lambda x:bool(x[0]==0))


def test_changed_driver_or_preparation_cannot_reuse_fit(checker,tmp_path,monkeypatch):
    (tmp_path/'src').mkdir();(tmp_path/'scripts').mkdir()
    (tmp_path/'src/model.py').write_text('fixed physics')
    driver=tmp_path/'scripts/run_all_xml_fit.py';driver.write_text('driver A')
    monkeypatch.setattr(checker,'ROOT',tmp_path)
    identity=dict(sources={'src/model.py':checker.digest(tmp_path/'src/model.py')},
                  driver=checker.digest(driver),jax=checker.jax.__version__,data='data A',assets=['tensor'],indices=[0])
    assets={k:identity[k] for k in ('data','assets','indices')}
    assert checker.verify_fit(identity,assets)['res_preparation'] is None
    driver.write_text('driver B')
    with pytest.raises(ValueError,match='driver identity'):checker.verify_fit(identity,assets)
    driver.write_text('driver A')
    with pytest.raises(ValueError,match='Preparation differs'):checker.verify_fit(identity,{**assets,'indices':[1]})
