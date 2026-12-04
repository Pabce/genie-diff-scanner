"""Native COM fixtures and independent free two-body measure identities."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models.free_weak import llewellyn_smith_cc,PROTON_MASS,NEUTRON_MASS,LEPTON_MASSES
from genie_diff_scanner.models.free_weak_com import com_kinematics,com_differential,full_dq2,com_total
ROOT=Path(__file__).resolve().parents[1]
DATA=json.loads((ROOT/'audit/full-port-execution-2026-10-31/weak-com/qualified/fixtures.json').read_text())
P=DATA['parameters']
def opts(probe):
    m=DATA['metadata']['masses'];hit=2112 if probe>0 else 2212
    return dict(probe_pdg=probe,hit_pdg=hit,initial_mass=m[str(hit)],final_mass=m[str(2212 if hit==2112 else 2112)],lepton_mass=m[str(abs(probe)-1)])


@pytest.mark.parametrize('probe',[12,-12,14,-14,16,-16])
def test_native_com_angles_all_flavors_signs_thresholds(probe):
    rows=[r for r in DATA['rows'] if r['probe']==probe]
    es=jnp.array([r['energy'] for r in rows]);cs=jnp.array([r['cosine'] for r in rows])
    np.testing.assert_allclose(com_differential(P,es,cs,**opts(probe)),[r['value'] for r in rows],rtol=2e-10,atol=1e-24)


def test_com_boost_and_delta_jacobian_identity():
    e=5.;mi=NEUTRON_MASS;mf=PROTON_MASS;ml=LEPTON_MASSES[16]
    for c in (-.7,.3,.9):
        k=com_kinematics(e,c,mi,mf,ml);beta=e/(e+mi);gamma=(e+mi)/k.sqrt_s
        estar=(k.sqrt_s**2-mf**2+ml**2)/(2*k.sqrt_s)
        px=k.momentum*np.sqrt(1-c*c);pz=gamma*(k.momentum*c+beta*estar)
        pnz=e-pz
        vel=np.sqrt((px/k.lepton_energy+px/k.recoil_energy)**2+(pz/k.lepton_energy-pnz/k.recoil_energy)**2)
        native_delta=np.sqrt(1+(1-c*c)*(gamma*gamma-1))*k.momentum**2/vel
        np.testing.assert_allclose(native_delta,k.momentum*k.lepton_energy*k.recoil_energy/k.sqrt_s,rtol=2e-15)
        np.testing.assert_allclose(k.lepton_energy**2-px**2-pz**2,ml**2,rtol=2e-14)
        np.testing.assert_allclose(k.recoil_energy**2-px**2-pnz**2,mf**2,rtol=2e-14)
        np.testing.assert_allclose(jax.grad(lambda x:com_kinematics(e,x,mi,mf,ml).q2)(c),-k.abs_dq2_dcosine,rtol=1e-15)
        np.testing.assert_allclose(com_differential(P,e,c,probe_pdg=16,hit_pdg=2112),full_dq2(P,e,k.q2,probe_pdg=16,hit_pdg=2112)*k.abs_dq2_dcosine/(2*np.pi),rtol=2e-15)


@pytest.mark.parametrize('probe',[12,-12,14,-14,16,-16])
def test_full_contraction_recovers_old_density_only_in_equal_mass_limit(probe):
    op=dict(probe_pdg=probe,hit_pdg=2112 if probe>0 else 2212,initial_mass=.939,final_mass=.939)
    np.testing.assert_allclose(full_dq2(P,5.,.3,**op),llewellyn_smith_cc(P,5.,.3,**op),rtol=2e-14)
    actual=opts(probe)
    assert abs(float(full_dq2(P,5.,.3,**actual)/llewellyn_smith_cc(P,5.,.3,**actual))-1)>1e-6


@pytest.mark.parametrize('probe',[14,-14,16,-16])
def test_log_q2_and_com_angle_totals_and_live_boundaries(probe):
    op=opts(probe)
    a=com_total(P,20.,order=128,**op)
    b=com_total(P,20.,order=512,coordinate='linear_cosine',**op)
    np.testing.assert_allclose(a,b,rtol=2e-6,atol=1e-24)
    fn=lambda energy:com_total(P,energy,order=96,**op)
    ad=jax.grad(fn)(5.);h=1e-4
    np.testing.assert_allclose(ad,(fn(5+h)-fn(5-h))/(2*h),rtol=2e-5,atol=1e-18)
    edge=lambda high:com_total(P,5.,q2_lower=.2,q2_upper=high,**op)
    np.testing.assert_allclose(jax.grad(edge)(.6),full_dq2(P,5.,.6,**op),rtol=2e-12)


def test_below_threshold_values_derivatives_and_invalid_input():
    op=opts(16)
    for coordinate in ('log_q2','linear_cosine'):
        fn=lambda energy:com_total(P,energy,coordinate=coordinate,**op)
        for e in (.1,.5,3.):
            assert fn(e)==0 and jax.grad(fn)(e)==0
        for bad in (np.nan,np.inf,-1.,0.):
            assert np.isnan(com_total(P,.1,coordinate=coordinate,pion_mass=bad,**op))
    for bad in (np.nan,np.inf,-1.1,1.1):assert np.isnan(com_differential(P,5.,bad,**op))
    assert np.isnan(com_total(dict(P,**{'AnomMagnMoment-P':0.}),.1,**op))
    assert np.isnan(com_total(P,np.inf,**op))
    assert np.isnan(com_total(P,5.,q2_upper=np.inf,**op))
    with pytest.raises(ValueError):com_total(P,5.,probe_pdg=14,hit_pdg=2212)


def test_native_support_split_total_fixtures():
    for row in DATA['totals']:
        np.testing.assert_allclose(com_total(P,row['energy'],**opts(row['probe'])),row['value'],rtol=2e-8,atol=1e-23)


def test_total_jvp_vjp_remain_live():
    names=('BBA07-Gep-a1','QEL-Ma','QEL-CC-XSecScale')
    x=jnp.array([P[k] for k in names]);direction=jnp.array([.1,-.2,.3])
    def fn(v):
        p=dict(P);p.update(zip(names,v))
        return jnp.stack([com_total(p,e,**opts(14)) for e in (1.,5.)])
    jac=jax.jacfwd(fn)(x);_,jvp=jax.jvp(fn,(x,),(direction,))
    _,pullback=jax.vjp(fn,x);cotangent=jnp.array([.4,.8])
    np.testing.assert_allclose(jvp,jac@direction,rtol=3e-14)
    np.testing.assert_allclose(pullback(cotangent)[0],cotangent@jac,rtol=3e-14)
