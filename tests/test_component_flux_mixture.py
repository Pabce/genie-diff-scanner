"""Component-first measure, consumer binding and failure isolation contracts."""
from dataclasses import replace
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.core import CompiledModel, Numerics, Measure, Interaction, Current, Target, compile_sum
from genie_diff_scanner.observables.component_flux_mixture import compile_component_flux_mixture,compile_gvle_h1_native_sum
from genie_diff_scanner.models import tune_gvle,ibd


def polynomial(channel,scale=1.,coarse=None,target=None):
    return CompiledModel(channel,'test','exact independent polynomial',Interaction(14,Current.NC,target or Target(1000010010,1,1),channel),
        'total',('energy_GeV',),Measure((),'GeV^-2','per_nucleus',kind='total'),('a',),('a',),
        lambda p,x:scale*p['a']*x[:,0]**2,coarse)


def recipe(target=None):
    return compile_sum({'first':polynomial('first',target=target),'second':polynomial('second',2.,target=target)},required_components=('first','second'))


def setup(normalize_flux=True,normalize_targets=True):
    children={'H':recipe(),'C':recipe(Target(1000060120,12,6))}
    bindings={t:{k:('physics',k[0]) for k in m.parameter_names} for t,m in children.items()}
    obj=compile_component_flux_mixture(children,required_targets=('H','C'),flux_knots=(0.,.4,1.),
        parameter_bindings=bindings,normalize_flux=normalize_flux,normalize_targets=normalize_targets,
        flux_units=None if normalize_flux else 'cm^-2 GeV^-1',numerics=Numerics(3,1e-11,1e-13))
    p={('physics','first'):3.,('physics','second'):4.,('flux',0):1.,('flux',1):1.4,('flux',2):2.,('target','H'):2.,('target','C'):1.}
    return obj,p


def test_exact_component_rows_shared_identities_full_AD_and_FD():
    obj,p=setup()
    expected=np.array([2*3,2*8,3,8])/3*7/18
    np.testing.assert_allclose(obj.evaluate(p,[[]]).values[:,0],expected,rtol=2e-14)
    assert obj.labels==(('H','first'),('H','second'),('C','first'),('C','second'))
    jac=np.asarray(obj.jacobian(p,[[]]))
    for i,key in enumerate(obj.free_parameters):
        for h in (1e-4,5e-5):
            plus=dict(p);minus=dict(p);plus[key]+=h;minus[key]-=h
            fd=(obj.evaluate(plus,[[]]).total-obj.evaluate(minus,[[]]).total)/(2*h)
            np.testing.assert_allclose(jac[:,i],fd,rtol=1e-8,atol=1e-9)
    d=np.arange(len(p))*.03;cot=np.array([2.])
    value,tangent=obj.jvp(p,[[]],d);other,pull=obj.vjp(p,[[]],cot)
    np.testing.assert_allclose(value,other)
    np.testing.assert_allclose(tangent,jac@d,rtol=1e-13)
    np.testing.assert_allclose(pull,jac.T@cot,rtol=1e-13,atol=1e-14)
    for prefix in ('flux','target'):
        direction=[p[k] if k[0]==prefix else 0. for k in obj.free_parameters]
        np.testing.assert_allclose(obj.jvp(p,[[]],direction)[1],0.,atol=1e-13)


def test_exposure_units_and_single_target_abundance():
    obj,p=setup(False,False)
    assert obj.measure.units=='(GeV^-2) * (cm^-2 GeV^-1) * GeV'
    assert obj.measure.normalization=='per_declared_ensemble'
    normalized,_=setup()
    np.testing.assert_allclose(obj.evaluate(p,[[]]).total,normalized.evaluate(p,[[]]).total*1.5*3,rtol=1e-14)
    for norm in (True,False):
        single=compile_component_flux_mixture({'H':recipe()},required_targets=('H',),flux_knots=(0.,1.),normalize_targets=norm,numerics=Numerics(3))
        p={k:2. for k in single.parameter_names}
        # Use raw component Jacobian to check abundance before any sum.
        jac=np.asarray(single.operator.jacobian(p,[[]]));col=single.free_parameters.index(('target','H'))
        if norm:
            np.testing.assert_array_equal(jac[:,col],0.)
            vector=jnp.asarray([p[k] for k in single.parameter_names])
            def raw(v):return single.operator.kernel(dict(zip(single.parameter_names,v)),jnp.empty((1,0)))
            def reverse(v):
                value,pull=jax.vjp(raw,v)
                return jax.vmap(lambda cot:pull(cot)[0])(jnp.eye(value.size))
            np.testing.assert_array_equal(np.asarray(jax.jit(reverse)(vector))[:,col],0.)
            np.testing.assert_array_equal(single.vjp(p,[[]],[1.])[1][col],0.)
        else: np.testing.assert_allclose(jac[:,col],single.evaluate(p,[[]]).values[:,0]/2,rtol=1e-14)


def test_inspect_every_component_not_only_sum_anchor():
    good=recipe()
    malformed=replace(good,components=(good.components[0],replace(good.components[1],interaction=Interaction(-14,Current.NC,Target(1000010010,1,1),'second'))))
    with pytest.raises(ValueError,match='Every component'):compile_component_flux_mixture({'H':malformed},required_targets=('H',),flux_knots=(0.,1.))
    altered=replace(good,components=(good.components[0],replace(good.components[1],measure=Measure((),'cm2','per_nucleus',kind='total'))))
    with pytest.raises(ValueError,match='Every component'):compile_component_flux_mixture({'H':altered},required_targets=('H',),flux_knots=(0.,1.))
    first=polynomial('same');second=replace(first,observable='native_total')
    children={'H':first,'C':replace(second,interaction=replace(second.interaction,target=Target(1000060120,12,6)))}
    with pytest.raises(ValueError,match='native/full-support'):compile_component_flux_mixture(children,required_targets=('H','C'),flux_knots=(0.,1.))


def test_zero_weights_and_cancellation_cannot_hide_component_failure():
    good=recipe();bad=replace(good.components[1],coarse_kernel=lambda p,x:2.01*p['a']*x[:,0]**2)
    broken=replace(good,components=(good.components[0],bad))
    obj=compile_component_flux_mixture({'H':good,'C':broken},required_targets=('H','C'),flux_knots=(0.,.4,1.))
    p={k:1. for k in obj.parameter_names};p[('target','C')]=0.;p[('flux',0)]=p[('flux',1)]=0.
    with pytest.raises(ValueError,match='Required component'):obj.evaluate(p,[[]])
    # Equal/opposite unresolved outer integrals must fail before cancellation.
    plus=replace(polynomial('first'),kernel=lambda p,x:1.+p['a']*jnp.exp(10*x[:,0]))
    minus=replace(polynomial('second'),kernel=lambda p,x:1.-p['a']*jnp.exp(10*x[:,0]))
    child=compile_sum({'first':plus,'second':minus},required_components=('first','second'))
    obj=compile_component_flux_mixture({'H':child},required_targets=('H',),flux_knots=(0.,1.),numerics=Numerics(2,1e-12,1e-13))
    p={k:1. for k in obj.parameter_names}
    with pytest.raises(ValueError,match='unweighted component'):obj.evaluate(p,[[]])
    for key in p:
        if key[0]=='physics':p[key]=0.
    assert np.isfinite(obj.evaluate(p,[[]]).total[0])
    for method,args in ((obj.jacobian,()),(obj.jvp,([1.]*len(p),)),(obj.vjp,([1.],))):
        with pytest.raises(ValueError,match='Derivative quadrature'):method(p,[[]],*args)


def test_zero_flux_panel_does_not_hide_outer_or_excluded_physics_derivative():
    # The exponentially varying component exists solely on the zero-flux panel.
    base=polynomial('first')
    sharp=replace(base,kernel=lambda p,x:1.+p['a']*jnp.where(x[:,0]<.4,jnp.exp(25*x[:,0]),0.))
    obj=compile_component_flux_mixture({'H':sharp},required_targets=('H',),flux_knots=(0.,.4,.5,1.),
        numerics=Numerics(2,1e-12,1e-13),free_parameters=(('target','H'),))
    p={k:1. for k in obj.parameter_names};p[('flux',0)]=p[('flux',1)]=0.
    with pytest.raises(ValueError,match='unweighted component'):obj.evaluate(p,[[]])
    p[('physics','H','a')]=0.
    assert np.isfinite(obj.evaluate(p,[[]]).total[0])
    with pytest.raises(ValueError,match='Derivative quadrature'):obj.jacobian(p,[[]])


def test_actual_H1_recipe_preserves_native_measures_and_formula():
    root=Path(__file__).resolve().parents[1]
    sv=json.loads((root/'config/free-ibd-strumia-vissani.json').read_text());ne=json.loads((root/'config/nu-electron.json').read_text())
    child=compile_gvle_h1_native_sum(ibd_spec=sv,nue_spec=ne)
    p={(label,key):spec['parameters'][key] for label,spec in (('ibd',sv),('nue',ne)) for key in spec['parameters']}
    e=jnp.asarray([.005,.02,.08])
    raw=tune_gvle.native_totals({'ibd':sv['parameters'],'nue':ne['parameters']},e,
        constants=ibd.Constants(**sv['constants']),phase_space=ibd.PhaseSpace(**sv['phase_space']),order=128)
    np.testing.assert_allclose(child.evaluate(p,e[:,None]).values,raw.values,rtol=3e-14)
    assert child.measure.normalization=='per_nucleus'
    assert child.components[1].observable=='native_total'
    assert child.components[0].interaction.target==Target(1000010010,1,1)
    assert 'factor one' in child.components[0].measure.support_description


def test_H1_recipe_rejects_nondefault_configuration():
    root=Path(__file__).resolve().parents[1]
    sv=json.loads((root/'config/free-ibd-strumia-vissani.json').read_text());ne=json.loads((root/'config/nu-electron.json').read_text())
    for which in ('sv','ne'):
        first=dict(sv);second=dict(ne)
        (first if which=='sv' else second)['configuration']='Other'
        with pytest.raises(ValueError,match='Default configurations'):
            compile_gvle_h1_native_sum(ibd_spec=first,nue_spec=second)


def test_multiple_finite_bins_preserve_component_and_operator_axes():
    def bins_recipe(target):
        originals=recipe(target);components={}
        for label,m in zip(originals.labels,originals.components):
            def kernel(p,x,fn=m.kernel):return fn(p,x)*(x[:,2]-x[:,1])
            components[label]=replace(m,observable='explicit_energy_bin',point_coordinates=('energy_GeV','lower_GeV','upper_GeV'),
                measure=Measure((),'GeV^-2','per_nucleus',kind='integral'),kernel=kernel)
        return compile_sum(components,required_components=originals.labels)
    obj=compile_component_flux_mixture({'H':bins_recipe(Target(1000010010,1,1)),'C':bins_recipe(Target(1000060120,12,6))},
        required_targets=('H','C'),flux_knots=(0.,.4,1.),numerics=Numerics(3,1e-11,1e-13))
    p={k:3. if k[0]=='physics' else [1.,1.4,2.][k[1]] if k[0]=='flux' else 2. if k[1]=='H' else 1. for k in obj.parameter_names}
    bins=[[0.,.5],[.2,.4]];expected=np.array([2.,4.,1.,2.])[:,None]*7/18*np.array([.5,.2])[None,:]
    np.testing.assert_allclose(obj.evaluate(p,bins).values,expected,rtol=2e-14)
    jac=np.asarray(obj.jacobian(p,bins));direction=np.arange(len(p))*.03;cot=np.array([2.,-3.])
    value,tangent=obj.jvp(p,bins,direction);other,pull=obj.vjp(p,bins,cot)
    assert jac.shape==(2,len(p))
    np.testing.assert_allclose(value,other,rtol=1e-14)
    np.testing.assert_allclose(tangent,jac@direction,rtol=1e-13)
    np.testing.assert_allclose(pull,jac.T@cot,rtol=1e-13,atol=1e-14)
    np.testing.assert_allclose(cot@tangent,pull@direction,rtol=1e-13)
