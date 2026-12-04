import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import photon_coherent_integrals as m
from genie_diff_scanner.models import photon_coherent as d
from genie_diff_scanner.models.high_energy_born import Constants as BornConstants
from genie_diff_scanner.core import Target,Status
C=d.Constants(BornConstants(1.16639e-5,80.385,91.1876,2.085,2.4952),.938272,.939565,.000511,.105658,1.77686,5.06773)
T=Target(1000060120,12,6)

def test_exact_chart_measure_and_moments():
    x,w,valid=m.nodes(orders=(3,4,5))
    assert valid
    np.testing.assert_allclose(jnp.sum(w),2.,rtol=3e-15)
    np.testing.assert_allclose(jnp.sum(w*x[:,0]**2*x[:,1]*x[:,2]**2),1/9,rtol=3e-15)
    assert np.all(np.asarray(x)>np.asarray([-1,0,0])) and np.all(np.asarray(x)<1)

def test_live_bin_endpoints_include_weight_derivative():
    b=jnp.asarray([[-.5,.4],[.1,.3],[.1,.2]])
    def volume(b):return jnp.sum(m.nodes(b,orders=(2,2,2))[1])
    expected=np.array([[-.02,.02],[-.09,.09],[-.18,.18]])
    np.testing.assert_allclose(jax.jacfwd(volume)(b),expected,rtol=3e-15)

def test_domain_rejection_and_empty_bin():
    for b in (((-1.1,1),(0,1),(0,1)),((0,0),(0,.5),(0,.5))):
        p=m.prediction({},1e5,target=T,probe_pdg=14,constants=C,bounds=b,orders=(2,2,2))
        assert int(p.value_status[0])==(Status.INVALID_INPUT if b[0][0]<-1 else Status.PHYSICAL_ZERO)
    with pytest.raises(ValueError):m.nodes(orders=(1,2,2))
    with pytest.raises(ValueError):m.prediction({'scale':1},1e5,target=T,probe_pdg=14,constants=C)

def test_massive_threshold_and_low_energy_undefined_branch():
    mass=T.Z*C.proton_mass+(T.A-T.Z)*C.neutron_mass;ml=C.muon_mass+C.born.mass_w
    e=ml**2/(2*mass)
    p=m.prediction({},e,target=T,probe_pdg=14,constants=C,orders=(2,2,2))
    assert int(p.value_status[0])==Status.PHYSICAL_ZERO and p.values[0]==0
    # Native delta becomes positive again below the lower root; this is not
    # license to continue the unphysical logarithmic chart as a physical zero.
    p=m.prediction({},1.,target=T,probe_pdg=14,constants=C,orders=(2,2,2))
    assert int(p.value_status[0])==Status.UNQUALIFIED and np.isnan(p.values[0])


def test_finite_children_overflow_is_nonconverged(monkeypatch):
    from genie_diff_scanner.core.contracts import Prediction
    def huge(*args,**kwargs):
        return Prediction(jnp.array([1e308]),jnp.array([Status.OK]),jnp.array([Status.UNQUALIFIED]),jnp.array([jnp.nan]))
    monkeypatch.setattr(m.density,'prediction',huge)
    p=m.prediction({},1e5,target=T,probe_pdg=14,constants=C,orders=(2,2,2))
    assert int(p.value_status[0])==Status.NONCONVERGED and np.isnan(p.values[0])


def test_exact_hyperbolic_rewrite_and_overflow_derivative():
    from genie_diff_scanner.models import photon_coherent_stable as stable
    r=1.126*C.fermi_unit*T.A**(1/3);a=.523*C.fermi_unit
    q=jnp.asarray([.01,.1,1.,10.,80.])
    np.testing.assert_allclose(stable.woods_saxon_squared(q,r,a),d.woods_saxon_squared(q,r,a),rtol=3e-12,atol=0)
    for q in (150.,1000.):
        v,g=jax.value_and_grad(lambda q:stable.woods_saxon_squared(q,r,a))(q)
        assert v==0 and g==0 and np.isfinite(g)
    assert np.isnan(stable.woods_saxon_squared(0.,r,a))

def test_stable_density_bridge_in_accepted_neighborhood():
    from genie_diff_scanner.models import photon_coherent_stable as stable
    for point in ((.2,.1,.1),(-.6,.3,.15),(.7,.5,.2)):
        old=d.prediction({},1e5,*point,target=T,probe_pdg=14,constants=C)
        new=stable.prediction({},1e5,*point,target=T,probe_pdg=14,constants=C)
        np.testing.assert_allclose(new.values,old.values,rtol=3e-12)
        np.testing.assert_array_equal(new.value_status,old.value_status)


def test_log_propagator_measure_moments_and_live_energy_cancellation():
    def moments(loge):
        xyz,w,valid,supported=m.propagator_nodes(1e5*jnp.exp(loge),target=T,probe_pdg=14,constants=C,orders=(48,2,2))
        return jnp.stack([jnp.sum(w*xyz[:,0]**k) for k in range(3)])
    xyz,w,valid,supported=m.propagator_nodes(1e5,target=T,probe_pdg=14,constants=C,orders=(48,2,2))
    assert valid and supported and np.all(np.asarray(xyz[:,0])>-1) and np.all(np.asarray(xyz[:,0])<1)
    np.testing.assert_allclose(moments(0.),[2.,0.,2/3],rtol=2e-12,atol=2e-12)
    ad=jax.jacfwd(moments)(0.)
    np.testing.assert_allclose(ad,0.,rtol=0,atol=2e-11)
    for h in (.001,.00025):
        fd=(moments(-2*h)-8*moments(-h)+8*moments(h)-moments(2*h))/(12*h)
        np.testing.assert_allclose(fd,ad,rtol=0,atol=2e-8)


def test_log_rule_preserves_threshold_invalid_and_empty_status():
    mass=T.Z*C.proton_mass+(T.A-T.Z)*C.neutron_mass;ml=C.muon_mass+C.born.mass_w
    for e,status in ((ml**2/(2*mass),Status.PHYSICAL_ZERO),(1.,Status.UNQUALIFIED),(-1.,Status.INVALID_INPUT)):
        p=m.prediction({},e,target=T,probe_pdg=14,constants=C,orders=(2,2,2),rule='log-propagator')
        assert int(p.value_status[0])==status
    p=m.prediction({},1e5,target=T,probe_pdg=14,constants=C,orders=(2,2,2),rule='log-propagator',bounds=((0.,0.),(0.,1.),(0.,1.)))
    assert int(p.value_status[0])==Status.PHYSICAL_ZERO


def test_piecewise_rule_preserves_volume_and_every_panel():
    panels=((0.,.01,.03,.07,.15,.3,.5,1.),(0.,.1,.25,.5,1.))
    x,w,valid=m.nodes(orders=(2,2,2),panels=panels)
    assert valid and x.shape==(2*14*8,3)
    np.testing.assert_allclose(jnp.sum(w),2.,rtol=3e-15)
    for lo2,hi2 in zip(panels[0][:-1],panels[0][1:]):
        for lo3,hi3 in zip(panels[1][:-1],panels[1][1:]):
            mask=(x[:,1]>lo2)&(x[:,1]<hi2)&(x[:,2]>lo3)&(x[:,2]<hi3)
            assert int(jnp.sum(mask))==8
            np.testing.assert_allclose(jnp.sum(jnp.where(mask,w,0.)),2*(hi2-lo2)*(hi3-lo3),rtol=4e-15)
    with pytest.raises(ValueError):m.nodes(panels=((0.,.5,.5,1.),(0.,1.)))
    with pytest.raises(ValueError):m.nodes(panels=((.01,1.),(0.,1.)))


def test_squared_first_panel_exact_measure_and_polynomial_moments():
    panels=((0.,.01,.03,.07,.15,.3,.5,1.),(0.,.1,.25,.5,1.))
    x,w,valid=m.nodes(orders=(4,4,4),panels=panels,threshold_map=True)
    assert valid and np.all(np.asarray(x)>np.array([-1.,0.,0.])) and np.all(np.asarray(x)<1)
    for k in range(3):np.testing.assert_allclose(jnp.sum(w*x[:,1]**k),2/(k+1),rtol=4e-15,atol=1e-16)
    first=x[:,1]<.01
    np.testing.assert_allclose(jnp.sum(jnp.where(first,w,0.)),.02,rtol=4e-15)
    # Every later panel remains an ordinary Gaussian panel; none is removed.
    old,ow,_=m.nodes(orders=(4,4,4),panels=panels)
    np.testing.assert_array_equal(np.asarray(x)[~np.asarray(first)],np.asarray(old)[~np.asarray(first)])
    np.testing.assert_array_equal(np.asarray(w)[~np.asarray(first)],np.asarray(ow)[~np.asarray(first)])


def test_positive_complement_exact_algebra_and_conditioned_bridge():
    from fractions import Fraction as F
    for a,b,s,q in ((4,1,9,1),(4,1,30,7),(9,4,25,3),(25,1,100,2)):
        a,b,s,q=map(F,(a,b,s,q));c=b-a+(s+q)*(1+a/s-b/s)/2
        bsq=(s+q)**2/4*(1+a*a/s**2+b*b/s**2-2*a/s-2*b/s-2*a*b/s**2)
        numerator=b*s+q/s*((a+b)*(s-a-b)+4*a*b+a*q)
        assert c*c-bsq==numerator and numerator>0
    from decimal import Decimal,localcontext
    for s in (7000.,1e5,1e6):
        q=.01;ml=C.muon_mass;mw=C.born.mass_w
        # macOS/arm64 longdouble has the same precision as float64.
        # Decimal supplies an independent actual 60-digit subtraction check.
        with localcontext() as ctx:
            ctx.prec=60
            ss,qq,mm,ww=map(Decimal.from_float,(s,q,ml,mw));a=ww*ww;b=mm*mm
            lam=1+a*a/ss**2+b*b/ss**2-2*a/ss-2*b/ss-2*a*b/ss**2
            cc=b-a+(ss+qq)/2*(1+a/ss-b/ss);bb=(ss+qq)/2*lam.sqrt()
            expected=float(cc-bb)
        value=m.propagator_complement(s,q,ml,mw,float(cc),float(bb))
        assert value>0
        np.testing.assert_allclose(value,expected,rtol=3e-14,atol=0)
