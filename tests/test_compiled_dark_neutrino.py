from dataclasses import replace
import copy
import json
from pathlib import Path

import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
import pytest

from genie_diff_scanner.core import Current,Interaction,Target,Status,compile_model
from genie_diff_scanner.core.composition import compile_sum
from genie_diff_scanner.core.dark_neutrino import POINT,BIN,RANGE,KEYS,MIXINGS,DarkNeutrinoNumerics

ROOT=Path(__file__).resolve().parents[1]


def model(obs=POINT,label='unitarity-nominal',probe=14,target=1000060120,**kwargs):
    spec=json.loads((ROOT/f'config/compiled-dark-neutrino-{label}.json').read_text())
    interaction=Interaction(probe,Current.EXOTIC,Target(target,target//10%1000,target//10000%1000),'DarkNeutrinoCoherent')
    m=compile_model(spec,interaction=interaction,observable=obs,**kwargs)
    rows=[r[2:] for r in spec['anchors'][obs] if r[:2]==[target,probe]]
    return m,spec,rows


@pytest.mark.parametrize('label',['unitarity-nominal','independent-chiral'])
def test_eight_represented_with_flavor_specific_inactive_coordinates(label):
    m,s,x=model(label=label);p=s['parameters'];x=x[-2:]
    assert m.parameter_names==KEYS
    expected=(MIXINGS[3],) if label=='unitarity-nominal' else (MIXINGS[0],MIXINGS[2])
    assert m.inactive_parameters==expected
    for key in expected:
        changed={**p,key:p[key]+.1}
        np.testing.assert_array_equal(m.evaluate(p,x).total,m.evaluate(changed,x).total)
        with pytest.raises(ValueError):model(label=label,free_parameters=[key])
        with pytest.raises(ValueError):replace(m,free_parameters=(key,)).jacobian(p,x)
    assert all(param.activity==('inactive' if param.key in expected else 'active') for param in m.parameter_registry)


@pytest.mark.parametrize('obs',[POINT,BIN,RANGE])
def test_full_selected_empty_operators_and_raw_status(obs):
    m,s,rows=model(obs,label='independent-chiral');p=s['parameters'];x=rows[-2:]
    assert np.all(m.evaluate(p,x).value_status==Status.OK)
    assert np.all(m.raw_prediction(p,x).gradient_status==Status.UNQUALIFIED)
    j=np.asarray(m.jacobian(p,x));v=np.linspace(-.3,.4,len(m.free_parameters));w=np.array([.7,-.2])
    np.testing.assert_allclose(m.jvp(p,x,v)[1],j@v,rtol=3e-11,atol=1e-25)
    np.testing.assert_allclose(m.vjp(p,x,w)[1],w@j,rtol=3e-11,atol=1e-25)
    subset=replace(m,free_parameters=m.free_parameters[-2:][::-1]);indices=[m.free_parameters.index(k) for k in subset.free_parameters]
    np.testing.assert_allclose(subset.jacobian(p,x),j[:,indices],rtol=3e-11,atol=1e-25)
    empty=replace(m,free_parameters=())
    assert empty.jacobian(p,x).shape==(2,0)
    np.testing.assert_array_equal(empty.jvp(p,x,[])[1],[0.,0.])
    assert empty.vjp(p,x,w)[1].shape==(0,)


def test_reference_domain_is_explicit_and_invalid_zero_negative_stay_distinct():
    m,s,x=model();p=s['parameters']
    result=m.evaluate(p,[[1.,.99]])
    assert result.value_status[0,0]==Status.UNQUALIFIED and np.isfinite(result.values[0,0]) and np.isnan(result.total[0])
    with pytest.raises(ValueError):m.jacobian(p,[[1.,.99]])
    assert m.evaluate(p,[[.1,.09]]).value_status[0,0]==Status.PHYSICAL_ZERO
    negative={**p,MIXINGS[0]:.8,MIXINGS[1]:.8}
    result=m.evaluate(negative,x[-2:]);assert np.all(result.values<0) and np.all(result.value_status==Status.UNQUALIFIED)
    invalid={**p,MIXINGS[3]:-1.}
    assert m.evaluate(invalid,[[.1,.09]]).value_status[0,0]==Status.INVALID_INPUT
    b,_,_=model(BIN)
    assert b.evaluate(p,[[4.,.2,.2]]).value_status[0,0]==Status.PHYSICAL_ZERO
    assert b.evaluate(p,[[4.,.2,.1]]).value_status[0,0]==Status.INVALID_INPUT


def test_ordinary_integral_composition_and_literal_total_rejection():
    m,s,x=model(RANGE);p=s['parameters']
    total=compile_sum({'dnu':m},required_components=('dnu',),parameter_bindings={'dnu':{k:k for k in KEYS}},free_parameters=m.free_parameters)
    np.testing.assert_allclose(total.jacobian(p,x),m.jacobian(p,x),rtol=3e-12,atol=1e-28)
    assert np.isnan(total.evaluate(p,[[3.]]).total[0])
    with pytest.raises(ValueError):total.vjp(p,[[3.]],[1.])
    with pytest.raises(NotImplementedError):model('literal_default_total')
    with pytest.raises(NotImplementedError):model(RANGE,target=1000822080)


def test_manifest_four_elements_masses_rules_and_selection_guards():
    m,s,x=model()
    for key,value in (('mixing_elements',3),('mass_consumers','independent'),('force_unitarity',1)):
        bad=copy.deepcopy(s);bad['selectors'][key]=value
        with pytest.raises(ValueError):compile_model(bad,interaction=m.interaction,observable=POINT)
    with pytest.raises(ValueError):DarkNeutrinoNumerics(fine_order=64)
    with pytest.raises(ValueError):DarkNeutrinoNumerics(relative_tolerance=1e-3)
    with pytest.raises(ValueError):replace(m,free_parameters=('Dark-Alpha','Dark-Alpha')).jacobian(s['parameters'],x[-2:])


def test_nominal_certificate_survives_caller_manifest_mutation():
    m,s,x=model();original=dict(s['parameters'])
    s['parameters']['Dark-Alpha']*=1.1
    assert m.evaluate(s['parameters'],x[-1:]).value_status[0,0]==Status.UNQUALIFIED
    assert m.evaluate(original,x[-1:]).value_status[0,0]==Status.OK
    with pytest.raises(ValueError):m.jacobian(s['parameters'],x[-1:])


def test_immutable_manifest_loader_matches_plain_json():
    from genie_diff_scanner.core.contracts import load_model_manifest
    from genie_diff_scanner.core.dark_neutrino import digest,QUALIFIED
    plain,s,x=model();path=ROOT/'config/compiled-dark-neutrino-unitarity-nominal.json'
    frozen=load_model_manifest(path)
    assert digest(frozen)==digest(s) and digest(frozen) in QUALIFIED
    bound=compile_model(frozen,interaction=plain.interaction,observable=POINT)
    assert bound.evaluate(s['parameters'],x[-1:]).value_status[0,0]==Status.OK
    np.testing.assert_array_equal(bound.evaluate(s['parameters'],x[-1:]).total,plain.evaluate(s['parameters'],x[-1:]).total)
