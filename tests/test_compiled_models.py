import json
from pathlib import Path
import dataclasses
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.core.contracts import Current,Interaction,Target,Status
from genie_diff_scanner.core.compiled import compile_model,Numerics

ROOT=Path(__file__).resolve().parents[1]
IBD=json.loads((ROOT/'config/free-ibd-strumia-vissani.json').read_text())
FIX=json.loads((ROOT/'audit/full-port-execution-2026-10-31/ibd/qualification-v2/fixtures.json').read_text())
H3_FIX=json.loads((ROOT/'audit/full-port-execution-2026-10-31/anomaly-gamma/qualification-v2/fixtures.json').read_text())
H3=dict(schema_version=1,algorithm='genie::H3AMNuGammaPXSec',configuration='Default',reference_profile='direct H3 Default',
        parameters={'AMNuGamma-Gw':20},assets=[],constants={k:H3_FIX['meta'][k] for k in ('mean_nucleon_mass','cm2_in_gev_minus2')})


def interaction(probe=-12,hit=2212):
    return Interaction(probe,Current.CC,Target(hit,1,int(hit==2212),'nucleon'),'IBD',hit)


@pytest.mark.parametrize('probe,hit',[(-12,2212),(12,2112)])
@pytest.mark.parametrize('observable',['native_dSigma_dQ2','total'])
def test_compiled_ibd_against_native(probe,hit,observable):
    model=compile_model(IBD,interaction=interaction(probe,hit),observable=observable)
    total=observable=='total'
    pairs=[(r,v) for r,v in zip(FIX['rows'],FIX['native']) if r[2]==probe and bool(r[5])==total]
    points=np.array([[r[3]] if total else [r[3],r[4]] for r,v in pairs])
    prediction=model.evaluate(IBD['parameters'],points)
    np.testing.assert_allclose(prediction.total,[v for r,v in pairs],rtol=1e-7,atol=1e-28)
    assert np.all(np.isin(prediction.value_status,[Status.OK,Status.PHYSICAL_ZERO]))


def test_operator_selection_float_promotion_and_checked_refinement():
    model=compile_model(IBD,interaction=interaction(),observable='total',free_parameters=('QEL-Ma','CabibboAngle'))
    p=dict(IBD['parameters']);p['QEL-Ma']=1  # integer spelling is still a continuous XML coordinate
    x=np.array([[.01],[.1]]);direction=jnp.array([.02,-.01]);cotangent=jnp.array([1.,-2.])
    jac=model.jacobian(p,x);value,jvp=model.jvp(p,x,direction);other,vjp=model.vjp(p,x,cotangent)
    np.testing.assert_allclose(value,other,rtol=1e-14)
    np.testing.assert_allclose(jvp,jac@direction,rtol=1e-12)
    np.testing.assert_allclose(vjp,jac.T@cotangent,rtol=1e-12)
    h=1e-5;plus=dict(p);minus=dict(p);plus['QEL-Ma']+=h;minus['QEL-Ma']-=h
    fd=(model.evaluate(plus,x).total-model.evaluate(minus,x).total)/(2*h)
    np.testing.assert_allclose(jac[:,0],fd,rtol=2e-7)
    # A deliberately tiny rule must report nonconvergence, not a valid total.
    coarse=compile_model(IBD,interaction=interaction(),observable='total',numerics=Numerics(2,1e-12,1e-40))
    result=coarse.evaluate(p,[[.4]])
    assert result.value_status[0,0]==Status.NONCONVERGED and jnp.isnan(result.total[0])
    with pytest.raises(ValueError,match='nonconverged'):coarse.jvp(p,[[.4]],jnp.ones(6))


def test_compiled_total_only_h3_and_zero_coordinate_operators():
    i=Interaction(14,Current.NC,Target(1000060120,12,6),'AMNuGamma',2212)
    model=compile_model(H3,interaction=i,observable='total',free_parameters=())
    points=[[.02],[.2],[.5]]
    value,jvp=model.jvp(H3['parameters'],points,[])
    assert model.jacobian(H3['parameters'],points).shape==(3,0)
    assert model.vjp(H3['parameters'],points,[1,2,3])[1].shape==(0,)
    assert jnp.all(jvp==0) and value[-1]==0
    with pytest.raises(NotImplementedError,match='total-only'):compile_model(H3,interaction=i,observable='dSigma_dQ2')


def test_malformed_and_unsupported_inputs_fail_explicitly():
    model=compile_model(IBD,interaction=interaction(),observable='native_dSigma_dQ2')
    for p in ({}, {**IBD['parameters'],'invented':1.}, {**IBD['parameters'],'QEL-Ma':np.nan}):
        with pytest.raises(ValueError):model.evaluate(p,[[.02,.001]])
    with pytest.raises(ValueError):model.evaluate(IBD['parameters'],[[.02]])
    result=model.evaluate(IBD['parameters'],[[-1,.001]])
    assert result.value_status[0,0]==Status.INVALID_INPUT and jnp.isnan(result.total[0])
    with pytest.raises(ValueError):model.jacobian(IBD['parameters'],[[-1,.001]])
    with pytest.raises(NotImplementedError):compile_model({**IBD,'algorithm':'unported'},interaction=interaction(),observable='total')
    with pytest.raises(NotImplementedError):compile_model({**IBD,'selectors':{'silent':True}},interaction=interaction(),observable='total')
    with pytest.raises(NotImplementedError):compile_model(IBD,interaction=dataclasses.replace(interaction(),target=Target(1000060120,12,6)),observable='total')
    with pytest.raises(ValueError):compile_model(IBD,interaction=interaction(),observable='total',free_parameters=('FermiConstant',))


@pytest.mark.parametrize('probe',[12,-12,14,-14,16,-16])
def test_compiled_nuelectron_native_values_totals_and_bin(probe):
    spec=json.loads((ROOT/'config/nu-electron.json').read_text())
    fixture=json.loads((ROOT/'audit/full-port-execution-2026-10-31/integration/compiled-v1/leptonic-fixtures.json').read_text())
    target=Target(1000010010,1,1)
    state=Interaction(probe,Current.MIXED if abs(probe)==12 else Current.NC,target,'NuElectron')
    rows=[r for r in fixture['rows'] if r['probe']==probe and r['target']==target.pdg and not r['assume_free']]
    density=compile_model(spec,interaction=state,observable='dSigma_dy')
    np.testing.assert_allclose(density.evaluate(spec['parameters'],[[r['energy'],r['y']] for r in rows]).total,
                               [r['value'] for r in rows],rtol=3e-13,atol=1e-27)
    totals=[r for r in rows if r['total_requested']]
    model=compile_model(spec,interaction=state,observable='native_total')
    np.testing.assert_allclose(model.evaluate(spec['parameters'],[[r['energy']] for r in totals]).total,
                               [r['native_total'] for r in totals],rtol=3e-12,atol=1e-27)
    full=compile_model(spec,interaction=state,observable='full_support_total')
    bins=compile_model(spec,interaction=state,observable='recoil_bin')
    np.testing.assert_allclose(full.evaluate(spec['parameters'],[[.02]]).total,
                               bins.evaluate(spec['parameters'],[[.02,0.,.02,0.,1.]]).total,rtol=2e-14)
    jac=full.jacobian(spec['parameters'],[[.02]])
    _,jvp=full.jvp(spec['parameters'],[[.02]],[.1])
    np.testing.assert_allclose(jvp,jac[:,0]*.1,rtol=1e-13)


def test_explicit_electron_native_total_does_not_invent_a_positive_native_contract():
    spec=json.loads((ROOT/'config/nu-electron.json').read_text())
    state=Interaction(14,Current.NC,Target(11,0,0,'electron'),'NuElectron')
    with pytest.raises(NotImplementedError,match='Z=0'):
        compile_model(spec,interaction=state,observable='native_total')
    physical=compile_model(spec,interaction=state,observable='full_support_total')
    assert physical.evaluate(spec['parameters'],[[.02]]).total[0]>0
