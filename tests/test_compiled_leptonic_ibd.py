from dataclasses import replace
import json
import math
from pathlib import Path

import jax
jax.config.update('jax_enable_x64', True)
import numpy as np
import pytest
from scipy.optimize import brentq

from genie_diff_scanner.core import Current, Interaction, Status, Target, compile_model, load_model_manifest
from genie_diff_scanner.core.composition import compile_sum
from genie_diff_scanner.core.ibd import KLV, MAP, SV, resolve_ibd_map
from genie_diff_scanner.core.leptonic import ANNIHILATION, NUE
from genie_diff_scanner.models import ibd, leptonic

ROOT=Path(__file__).resolve().parents[1]
H=Target(1000010010,1,1)
N=Target(1000000010,1,0)
C=Target(1000060120,12,6)
O=Target(1000080160,16,8)
ELECTRON=Target(11,0,0,'electron')


def spec(name,*,frozen=True):
    path=ROOT/f'config/compiled-{name}-v1.json'
    return load_model_manifest(path) if frozen else json.loads(path.read_text())


def operators(m,p,x):
    j=np.asarray(m.jacobian(p,x))
    d=np.linspace(-.2,.3,len(m.free_parameters))
    w=np.linspace(.4,-.7,len(x))
    value,tangent=m.jvp(p,x,d)
    reverse_value,adjoint=m.vjp(p,x,w)
    np.testing.assert_allclose(value,reverse_value,rtol=3e-13,atol=1e-28)
    np.testing.assert_allclose(tangent,j@d,rtol=3e-11,atol=1e-28)
    np.testing.assert_allclose(adjoint,w@j,rtol=3e-11,atol=1e-28)
    empty=replace(m,free_parameters=())
    assert empty.jacobian(p,x).shape==(len(x),0)
    np.testing.assert_array_equal(empty.jvp(p,x,[])[1],np.zeros(len(x)))
    assert empty.vjp(p,x,w)[1].shape==(0,)
    return j


@pytest.mark.parametrize('probe',[-16,-14,-12,12,14,16])
def test_nue_flavors_target_count_and_operators(probe):
    s=spec('nu-electron',frozen=False)
    i=Interaction(probe,Current.MIXED if abs(probe)==12 else Current.NC,C,'NuElectron')
    p=s['parameters']
    x=[[.02,.2],[1.,.4]]
    m=compile_model(s,interaction=i,observable='dSigma_dy')
    assert m.algorithm==NUE and m.measure.normalization=='per_nucleus'
    j=operators(m,p,x)
    free=compile_model(s,interaction=replace(i,target=ELECTRON),observable='dSigma_dy')
    np.testing.assert_allclose(m.evaluate(p,x).total,6*free.evaluate(p,x).total,rtol=2e-15)
    np.testing.assert_allclose(j,6*free.jacobian(p,x),rtol=2e-14,atol=1e-28)
    s['selectors']['assume_free_electron']=True
    restored=compile_model(s,interaction=i,observable='native_cut_total')
    literal=compile_model(s,interaction=i,observable='native_total')
    es=[[.02],[1.]]
    np.testing.assert_allclose(literal.evaluate(p,es).total,6*restored.evaluate(p,es).total,rtol=2e-15)
    bare=compile_model(s,interaction=replace(i,target=ELECTRON),observable='native_total')
    assert np.all(bare.evaluate(p,es).value_status==Status.NATIVE_PLACEHOLDER)
    assert np.all(bare.evaluate(p,es).values==0)
    with pytest.raises(ValueError):
        bare.jacobian(p,es)


def test_annihilation_turning_point_and_exact_energy_pushforward():
    s=spec('imd-annihilation')
    i=Interaction(-12,Current.CC,H,'IMDAnnihilation')
    m=compile_model(s,interaction=i,observable='lepton_energy_angle_bin')
    total=compile_model(s,interaction=i,observable='full_support_total')
    energy=20.
    me,mu=leptonic.ELECTRON_MASS,leptonic.MUON_MASS
    a=1+me/energy
    b=-me-(me**2+mu**2)/(2*energy)
    lower=(mu**2+me**2)/(2*me)
    upper=lower+energy*(1-mu**2/(2*me*energy+me**2))
    turning=-a*mu**2/b
    def angle(u): return (a*u+b)/math.sqrt((u-mu)*(u+mu))
    c=(1+angle(turning))/2
    left=brentq(lambda u:angle(u)-c,lower,turning)
    right=brentq(lambda u:angle(u)-c,turning,upper)
    energy_bin=compile_model(s,interaction=i,observable='lepton_energy_bin')
    values=m.evaluate({},[[energy,mu,energy+me,-1.,1.],[energy,mu,energy+me,c,1.],
                          [energy,mu,energy+me,-1.,c]]).total
    middle=energy_bin.evaluate({},[[energy,left,right]]).total[0]
    tails=sum(energy_bin.evaluate({},[[energy,lower,left],[energy,right,upper]]).total)
    np.testing.assert_allclose(values,[middle+tails,tails,middle],rtol=3e-9,atol=1e-28)
    np.testing.assert_allclose(values[0],total.evaluate({},[[energy]]).total[0],rtol=3e-13)
    assert m.algorithm==ANNIHILATION
    operators(m,{},[[energy,mu,energy+me,c,1.],[8.,mu,1.,-1.,1.]])
    assert m.evaluate({},[[energy,mu,energy+me,c,c]]).value_status[0,0]==Status.PHYSICAL_ZERO


@pytest.mark.parametrize('probe,target,hit',[(-12,H,2212),(12,N,2112)])
def test_sv_rectangles_partitions_and_selected_operators(probe,target,hit):
    s=spec('strumia-vissani')
    i=Interaction(probe,Current.CC,target,'IBD',hit)
    p=s['parameters']
    m=compile_model(s,interaction=i,observable='lepton_energy_angle_bin')
    total=compile_model(s,interaction=i,observable='total')
    assert m.algorithm==SV
    e=.02
    lo=.0005109989461
    x=[[e,lo,.1,-1.,1.],[e,lo,.1,-1.,0.],[e,lo,.1,0.,1.]]
    values=m.evaluate(p,x).total
    np.testing.assert_allclose(values[0],total.evaluate(p,[[e]]).total[0],rtol=3e-11)
    np.testing.assert_allclose(values[0],values[1]+values[2],rtol=3e-11)
    j=operators(m,p,x)
    reordered=replace(m,free_parameters=(m.parameter_names[-1],m.parameter_names[0]))
    np.testing.assert_allclose(reordered.jacobian(p,x),j[:,[-1,0]],rtol=3e-12,atol=1e-28)
    with pytest.raises(ValueError):
        replace(m,free_parameters=('QEL-Ma','QEL-Ma')).jacobian(p,x)


def test_klv_total_only_assets_and_map_key_policies():
    manifest=spec('ibd-map',frozen=False)
    cfg=manifest['selectors']
    i=Interaction(-12,Current.CC,O,'IBD',2212)
    cfg['refinements']={str(O.pdg):KLV+'/Default','1000080170':SV+'/Default'}
    literal=resolve_ibd_map(manifest,O)
    assert literal.model==SV+'/Default' and len(literal.ignored_keys)==2
    with pytest.raises(NotImplementedError):
        compile_model(manifest,interaction=i,observable='total')
    cfg['IsotopesUseSameModel']=False
    direct=compile_model(spec('klv-oxygen'),interaction=i,observable='total')
    routed=compile_model(manifest,interaction=i,observable='total')
    assert routed.algorithm==MAP and routed.route.model==KLV+'/Default'
    x=[[.01],[.0114],[.015],[.1],[.101]]
    np.testing.assert_array_equal(direct.evaluate({},x).total,routed.evaluate({},x).total)
    operators(routed,{},x)
    with pytest.raises(NotImplementedError,match='total-only'):
        compile_model(manifest,interaction=i,observable='native_dSigma_dQ2')
    cfg['IsotopesUseSameModel']=True
    cfg['key_policy']='isotope_z_corrected'
    assert resolve_ibd_map(manifest,Target(1000080170,17,8)).matched_key==O.pdg
    cfg['refinements']['1000080161']=KLV+'/Default'
    assert 1000080161 in resolve_ibd_map(manifest,O).ignored_keys


def test_checked_bare_electron_status_survives_composition_and_recoil_empty():
    s=spec('nu-electron')
    p=s['parameters']
    i=Interaction(-12,Current.MIXED,ELECTRON,'NuElectron')
    m=compile_model(s,interaction=i,observable='native_total')
    summed=compile_sum({'native':m},required_components=('native',),
                      parameter_bindings={'native':{'WeinbergAngle':'WeinbergAngle'}})
    assert np.isnan(summed.evaluate(p,[[1.]]).total[0])
    with pytest.raises(ValueError):
        summed.jacobian(p,[[1.]])
    recoil=compile_model(s,interaction=i,observable='recoil_bin')
    assert recoil.evaluate(p,[[1.,0.,1.,-1.,-.2]]).value_status[0,0]==Status.PHYSICAL_ZERO


@pytest.mark.parametrize('observable,regular,vetoed',[
    ('native_dSigma_dQ2',[.02,.0002],[1e-200,.0002]),
    ('supported_dSigma_dQ2',[.02,.0002],[.02,1e150]),
    ('Q2_bin',[.02,1e-5,5e-4],[.02,1e150,2e150]),
])
def test_sv_fixed_zero_cannot_poison_reverse_operator(observable,regular,vetoed):
    s=spec('strumia-vissani')
    i=Interaction(-12,Current.CC,H,'IBD',2212)
    m=compile_model(s,interaction=i,observable=observable)
    p=s['parameters']
    x=[regular,vetoed]
    prediction=m.evaluate(p,x)
    np.testing.assert_array_equal(prediction.value_status,[[Status.OK,Status.PHYSICAL_ZERO]])
    values,adjoint=m.vjp(p,x,[.7,-.3])
    np.testing.assert_allclose(values,prediction.total,rtol=3e-13,atol=1e-28)
    np.testing.assert_allclose(adjoint,m.vjp(p,[regular],[.7])[1],rtol=3e-12,atol=1e-27)
    np.testing.assert_array_equal(m.vjp(p,[vetoed],[.8])[1],np.zeros(6))


def test_ibd_map_validates_eager_children_before_literal_lookup():
    s=spec('ibd-map',frozen=False)
    i=Interaction(-12,Current.CC,H,'IBD',2212)
    refs=s['selectors']['refinements']
    refs['1000010030']='genie::NoSuchModel/Default'  # A == 3Z is never loaded.
    assert compile_model(s,interaction=i,observable='total').route.model==SV+'/Default'
    refs['1000080160']='genie::NoSuchModel/Default'  # Canonical and eagerly loaded.
    assert resolve_ibd_map(s,H).model==SV+'/Default'
    with pytest.raises(NotImplementedError,match='constructible IBD map child'):
        compile_model(s,interaction=i,observable='total')
    refs['1000080160']=KLV+'/Default'
    s['children'][KLV+'/Default']['assets']={}
    with pytest.raises(ValueError,match='sealed KLV'):
        compile_model(s,interaction=i,observable='total')
    s['children'][KLV+'/Default']=dict(spec('klv-oxygen'))
    # The unselected O16 child is structurally checked without trying to
    # evaluate its physics on the selected H1 interaction.
    assert compile_model(s,interaction=i,observable='total').route.model==SV+'/Default'
