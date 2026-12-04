import dataclasses
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.core import CompiledModel, Numerics, Measure, Interaction, Current, Target, compile_model
from genie_diff_scanner.observables.flux_mixture import compile_flux_mixture


def polynomial(scale=1.,coarse=None):
    return CompiledModel('analytic','test','independent polynomial',Interaction(14,Current.NC,Target(2212,1,1,'nucleon'),'test'),
                         'total',('energy_GeV',),Measure((),'GeV^-2','per_nucleon',kind='total'),('a',),('a',),
                         lambda p,x:scale*p['a']*x[:,0]**2,coarse)


def setup():
    obj=compile_flux_mixture({'p':polynomial(),'n':polynomial(2)},required_targets=('p','n'),flux_knots=(0.,1.),numerics=Numerics(3,1e-11,1e-13))
    p={('physics','p','a'):3.,('physics','n','a'):4.,('flux',0):1.,('flux',1):2.,('target','p'):2.,('target','n'):1.}
    return obj,p


def test_exact_normalized_measures_and_full_derivatives():
    obj,p=setup()
    # Integral E^2(1+E) dE / integral (1+E) dE = 7/18.
    assert float(obj.evaluate(p,[[]]).total[0])==pytest.approx((2*3+2*4)/3*7/18)
    jac=np.asarray(obj.jacobian(p,[[]]))
    for i,key in enumerate(obj.free_parameters):
        for h in (1e-4,5e-5):
            plus=dict(p);minus=dict(p);plus[key]+=h;minus[key]-=h
            fd=(obj.evaluate(plus,[[]]).total-obj.evaluate(minus,[[]]).total)/(2*h)
            np.testing.assert_allclose(jac[:,i],fd,rtol=2e-8,atol=2e-9)
    # Common scaling cancels in each normalized measure, including its derivative.
    for prefix in ('flux','target'):
        direction=np.array([p[k] if k[0]==prefix else 0. for k in obj.free_parameters])
        assert abs(float(obj.jvp(p,[[]],direction)[1][0]))<1e-13
    direction=np.arange(len(p))*.03;cot=np.array([2.])
    val,tangent=obj.jvp(p,[[]],direction);other,pull=obj.vjp(p,[[]],cot)
    np.testing.assert_allclose(val,other)
    np.testing.assert_allclose(tangent,jac@direction,rtol=1e-13)
    np.testing.assert_allclose(pull,jac.T@cot,rtol=1e-13)
    np.testing.assert_allclose(cot@tangent,pull@direction,rtol=1e-13)


def test_zero_weight_cannot_hide_required_child_failure():
    child=polynomial(coarse=lambda p,x:1.1*p['a']*x[:,0]**2)
    obj=compile_flux_mixture({'bad':child},required_targets=('bad',),flux_knots=(0.,1.))
    p={('physics','bad','a'):1.,('flux',0):0.,('flux',1):1.,('target','bad'):1.}
    with pytest.raises(ValueError,match='Required child'):obj.evaluate(p,[[]])
    good,p=setup()
    bad=dataclasses.replace(good.children[1],kernel=lambda p,x:jnp.full(len(x),jnp.nan))
    obj=dataclasses.replace(good,children=(good.children[0],bad))
    p[('target','n')]=0
    with pytest.raises(ValueError,match='Required child'):obj.evaluate(p,[[]])


def test_refinement_and_structure_fail_closed():
    m=dataclasses.replace(polynomial(),kernel=lambda p,x:jnp.exp(10*x[:,0])*p['a'])
    obj=compile_flux_mixture({'a':m},required_targets=('a',),flux_knots=(0.,1.),numerics=Numerics(2,1e-12,1e-25))
    p={('physics','a','a'):1.,('flux',0):1.,('flux',1):1.,('target','a'):1.}
    with pytest.raises(ValueError,match='unweighted flux integral'):obj.evaluate(p,[[]])
    with pytest.raises(ValueError,match='nonconverged'):obj.jacobian(p,[[]])
    with pytest.raises(ValueError):compile_flux_mixture({'a':m},required_targets=('a','missing'),flux_knots=(0.,1.))
    with pytest.raises(ValueError):compile_flux_mixture({'a':m},required_targets=('a',),flux_knots=(0.,1.),energy_breaks=(2.,))
    with pytest.raises(ValueError):compile_flux_mixture({'a':m,'b':dataclasses.replace(m,measure=Measure((),'cm2','per_nucleon',kind='total'))},required_targets=('a','b'),flux_knots=(0.,1.))


def test_nuelectron_total_bin_and_target_scaling():
    root=Path(__file__).resolve().parents[1]
    spec=json.loads((root/'config/nu-electron.json').read_text())
    def child(z,a,observable):
        return compile_model(spec,interaction=Interaction(14,Current.NC,Target(1000000000+z*10000+a*10,a,z),'NuElectron'),observable=observable)
    children={'H':child(1,1,'full_support_total'),'C':child(6,12,'full_support_total')}
    kwargs=dict(required_targets=('H','C'),flux_knots=(.01,.02,.05),parameter_bindings={k:{'WeinbergAngle':('physics','weak')} for k in children})
    obj=compile_flux_mixture(children,**kwargs)
    p={('physics','weak'):spec['parameters']['WeinbergAngle'],('flux',0):1.,('flux',1):2.,('flux',2):.5,('target','H'):2.,('target','C'):1.}
    # All recoil/forward-angle support integrates the same existing finite-bin measure.
    bins=compile_flux_mixture({k:child(1,1,'recoil_bin') if k=='H' else child(6,12,'recoil_bin') for k in children},**kwargs)
    np.testing.assert_allclose(obj.evaluate(p,[[]]).total,bins.evaluate(p,[[0.,.05,0.,1.]]).total,rtol=3e-13)
    np.testing.assert_allclose(obj.jacobian(p,[[]]),bins.jacobian(p,[[0.,.05,0.,1.]]),rtol=1e-10,atol=1e-30)


def test_h3_fixed_support_split_matches_exact_power_moment():
    root=Path(__file__).resolve().parents[1]
    fixture=json.loads((root/'audit/full-port-execution-2026-10-31/anomaly-gamma/qualification-v2/fixtures.json').read_text())
    constants={k:fixture['meta'][k] for k in ('mean_nucleon_mass','cm2_in_gev_minus2')}
    spec=dict(algorithm='genie::H3AMNuGammaPXSec',configuration='Default',reference_profile='direct H3 Default',parameters={'AMNuGamma-Gw':20.},assets=[],constants=constants)
    child=compile_model(spec,interaction=Interaction(14,Current.NC,Target(2212,1,1,'nucleon'),'AMNuGamma',2212),observable='total')
    cutoff=constants['mean_nucleon_mass']/2
    obj=compile_flux_mixture({'p':child},required_targets=('p',),flux_knots=(0.,.6),energy_breaks=(cutoff,),numerics=Numerics(4,1e-11,1e-30))
    p={('physics','p','AMNuGamma-Gw'):20.,('flux',0):1.,('flux',1):1.,('target','p'):1.}
    exact=2.2e-41*constants['cm2_in_gev_minus2']*2**4*cutoff**7/7/.6
    np.testing.assert_allclose(obj.evaluate(p,[[]]).total,[exact],rtol=2e-14)
    jac=obj.jacobian(p,[[]])
    np.testing.assert_allclose(jac[:,0],[4*exact/20],rtol=2e-14)


def test_zero_abundance_cannot_hide_outer_values_or_unselected_weight_derivatives():
    good=polynomial()
    bad=dataclasses.replace(good,kernel=lambda p,x:1.+p['a']*jnp.exp(10*x[:,0]))
    obj=compile_flux_mixture({'good':good,'bad':bad},required_targets=('good','bad'),
        flux_knots=(0.,1.),numerics=Numerics(2,1e-12,1e-13),
        free_parameters=(('physics','bad','a'),('flux',0),('flux',1)))
    p={('physics','good','a'):1.,('physics','bad','a'):1.,('flux',0):1.,('flux',1):1.,('target','good'):1.,('target','bad'):0.}
    with pytest.raises(ValueError,match='unweighted flux integral'):obj.evaluate(p,[[]])
    with pytest.raises(ValueError,match='unweighted flux integral'):obj.jacobian(p,[[]])
    # Value is exactly constant but the selected physics derivative is unresolved.
    p[('physics','bad','a')]=0.
    assert np.isfinite(obj.evaluate(p,[[]]).total[0])
    for method,args in ((obj.jacobian,()),(obj.jvp,([1.,0.,0.],)),(obj.vjp,([1.],))):
        with pytest.raises(ValueError,match='Derivative quadrature refinement'):
            method(p,[[]],*args)


def test_result_metadata_for_normalized_and_exposure_observables():
    obj,p=setup()
    assert obj.measure.units=='GeV^-2'
    assert obj.measure.normalization=='per_nucleon'
    with pytest.raises(ValueError,match='flux_units'):
        compile_flux_mixture({'p':polynomial()},required_targets=('p',),flux_knots=(0.,1.),normalize_flux=False)
    exposure=compile_flux_mixture({'p':polynomial(),'n':polynomial(2)},required_targets=('p','n'),flux_knots=(0.,1.),
        normalize_flux=False,normalize_targets=False,flux_units='cm^-2 GeV^-1',numerics=Numerics(3,1e-11,1e-13))
    assert exposure.measure.units=='(GeV^-2) * (cm^-2 GeV^-1) * GeV'
    assert exposure.measure.normalization=='per_declared_ensemble'
    assert exposure.measure.child_normalization=='per_nucleon'
    np.testing.assert_allclose(exposure.evaluate(p,[[]]).total,obj.evaluate(p,[[]]).total*1.5*3,rtol=1e-14)
    # Both denominators are absent, so common scaling changes exposure linearly.
    for prefix in ('flux','target'):
        direction=[p[k] if k[0]==prefix else 0. for k in exposure.free_parameters]
        value,tangent=exposure.jvp(p,[[]],direction)
        np.testing.assert_allclose(tangent,value,rtol=1e-13)
