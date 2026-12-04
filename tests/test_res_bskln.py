"""Scoped native BSKLN fixtures and independent boundary/AD regressions."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import res_weak as rs,res_bskln as bs
BASE=Path(__file__).resolve().parents[1]/'audit/full-port-execution-2026-10-31/weak-res'
PROFILES={'BRS':bs.Profile(),'KLN-completed':bs.Profile('KLN'),'BRS-I':bs.Profile('BRS','SaritaSchwinger','SaritaSchwinger'),'BRS-II':bs.Profile('BRS','SaritaSchwinger','SaritaSchwinger'),'BRS-Dipole':bs.Profile('BRS','Dipole','Dipole')}

def fixture(name='BRS'):
    d=json.loads((BASE/'bskln-pilot-v2'/(name+'-pilot.json')).read_text())
    return d,d['parameters'],rs.Constants(**d['constants']),tuple(d['counts'])

@pytest.mark.parametrize('name',PROFILES)
def test_native_profiles_flavors_and_massive_lepton_contractions(name):
    d,p,c,counts=fixture(name)
    for row,reference in zip(d['rows'],d['native']):
        r,cc,hit,probe,e,w,q,total=row;current='NC' if cc else 'CC'
        actual=bs.density(p[current],e,w,q,current=current,probe=probe,hit=hit,resonance=r,counts=counts,constants=c,profile=PROFILES[name])
        np.testing.assert_allclose(actual,reference,rtol=1e-9,atol=1e-27)

def test_invalid_inputs_and_below_threshold_derivatives_remain_distinct():
    _,p,c,counts=fixture();args=dict(current='CC',probe=16,hit=2112,resonance=0,counts=counts,constants=c)
    fn=lambda e:bs.integral(p['CC'],e,**args)
    derivative=jax.jit(jax.grad(fn))
    for e in (.1,.5,2.):assert fn(e)==0 and derivative(e)==0
    for e in (0.,-.1,jnp.nan,jnp.inf):assert jnp.isnan(fn(e))
    for pion in (0.,-1.,jnp.nan,jnp.inf):assert jnp.isnan(bs.integral(p['CC'],.1,charged_pion_mass=pion,**args))
    for key in p['CC']:assert jnp.isnan(bs.integral({**p['CC'],key:jnp.nan},.1,**args))
    for key in ('RES-Omega','RES-Ma','RES-Mv'):assert jnp.isnan(bs.integral({**p['CC'],key:0.},.1,**args))
    for bound in (jnp.nan,jnp.inf,-1.):assert jnp.isnan(bs.integral(p['CC'],.1,w_upper=bound,**args))
    with pytest.raises(ValueError):bs.integral(p['CC'],5.,**{**args,'hit':1000060120})
    with pytest.raises(ValueError):bs.density(p['CC'],5.,1.3,.2,**{**args,'counts':(1,)*18})

def test_optional_sarita_controls_and_native_ca50_misspelling():
    d,p,c,counts=fixture('BRS-II');reg=d['meta']['registry']
    assert p['CC']['RES-CA50']==reg['RES-CA50']['value'] and p['CC']['RES-CA50']!=reg['CA50']['value']
    assert p['CC']['GAcII']==1.
    _,p,c,counts=fixture('BRS-I');args=dict(current='CC',probe=14,hit=2112,resonance=0,counts=counts,constants=c,profile=PROFILES['BRS-I'])
    assert p['CC']['GAcII']==0. and p['CC']['RES-Mb']==1.
    f=lambda mb,cii:bs.density({**p['CC'],'RES-Mb':mb,'GAcII':cii},5.,1.3,.2,**args)
    assert jax.grad(f,0)(1.,0.)==0 and jax.grad(f,1)(1.,0.)!=0
    assert jax.grad(f,0)(1.,.5)!=0

def test_brs_pion_pole_distinct_from_kln_and_live_bin_jvp_vjp():
    _,p,c,counts=fixture();args=dict(current='CC',probe=14,hit=2112,resonance=0,counts=counts,constants=c,w_order=48,q_order=48)
    brs=bs.integral(p['CC'],5.,**args);kln=bs.integral(p['CC'],5.,profile=bs.Profile('KLN'),**args)
    assert not np.isclose(brs,kln,rtol=1e-4,atol=0)
    parts=bs.integral(p['CC'],5.,w_upper=1.35,**args)+bs.integral(p['CC'],5.,w_lower=1.35,**args)
    np.testing.assert_allclose(brs,parts,rtol=2e-8)
    fn=lambda upper:bs.integral(p['CC'],5.,w_upper=upper,**args)
    step=1e-5;np.testing.assert_allclose(jax.grad(fn)(1.35),(fn(1.35+step)-fn(1.35-step))/(2*step),rtol=3e-7)
    keys=bs.parameter_keys('CC');x=jnp.array([p['CC'][k] for k in keys]);direction=jnp.linspace(.001,.01,len(keys))
    fn=lambda v:bs.integral(dict(zip(keys,v)),5.,**args)
    _,jvp=jax.jvp(fn,(x,),(direction,));_,pull=jax.vjp(fn,x)
    np.testing.assert_allclose(jvp,jnp.dot(direction,pull(jnp.array(1.))[0]),rtol=3e-11,atol=1e-27)


def test_low_energy_pion_closed_integrals_have_zero_derivatives():
    _,p,c,counts=fixture();args=dict(current='CC',probe=12,hit=2112,resonance=0,counts=counts,constants=c)
    fn=lambda e:bs.integral(p['CC'],e,**args)
    derivative=jax.jit(jax.grad(fn))
    for energy in (.03,.05,.1):assert fn(energy)==0 and derivative(energy)==0


def test_native_angular_singularities_are_explicitly_outside_profile():
    d,p,c,counts=fixture();kwargs=dict(current='CC',probe=14,hit=2112,resonance=0,counts=counts,constants=c)
    low,high,_=rs.weak_q2_limits(5.,c.neutron_mass,1.3,bs.LEPTON_MASSES[14])
    for q in (low,high):assert jnp.isnan(bs.density(p['CC'],5.,1.3,q,**kwargs))
    assert bs.density(p['CC'],5.,1.3,low*(1-1e-9),**kwargs)==0
    assert bs.density(p['CC'],5.,1.3,high*(1+1e-9),**kwargs)==0
    assert jnp.isfinite(bs.density(p['CC'],5.,1.3,low*(1+1e-9),**kwargs))
    # The configured Q² floor is supported when it is inside physical angles.
    assert jnp.isfinite(bs.density(p['CC'],5.,1.3,c.q2_min,**{**kwargs,'probe':12}))


def test_forbidden_isospin_channel_reverse_derivatives_are_exact_zero():
    _,p,c,counts=fixture()
    for probe in (12,-12,14,-14,16,-16):
        hit=2212 if probe>0 else 2112;e=20. if abs(probe)==16 else 5.
        mass=c.proton_mass if hit==2212 else c.neutron_mass
        lo,hi,_=rs.weak_q2_limits(e,mass,1.3,bs.LEPTON_MASSES[abs(probe)])
        for q in (lo,hi):
            fn=lambda scale:bs.density({**p['CC'],'RES-CC-XSecScale':scale},e,1.3,q,current='CC',probe=probe,hit=hit,resonance=1,counts=counts,constants=c)
            assert fn(1.)==0 and jax.grad(fn)(1.)==0
