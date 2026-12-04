import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad
from genie_diff_scanner.models import strange_kaon as density, strange_kaon_reaction_integrals as model
from genie_diff_scanner.core import Prediction, Status, Target

C = density.Constants(1.16639e-5, .939565413, .938272081, .493677, .497611,
                      1.197449, 1.192642, 1.115683, .547862, .134977, .13957)

def args(reaction):
    return dict(reaction=reaction, hit_mass=C.proton_mass if reaction=='PP' else C.neutron_mass,
                lepton_mass=.105658, constants=C)

@pytest.mark.parametrize('reaction',['NP','PP'])
def test_geometry_native_recoil_threshold_and_veto(reaction):
    kw=args(reaction);ml=kw['lepton_mass'];m=C.proton_mass if reaction=='PP' else C.neutron_mass
    mk=C.kaon_neutral_mass if reaction=='NP' else C.kaon_charged_mass
    for e in (.8,2.,4.):
        b=model.support(e,**kw)
        assert b.valid and b.nonempty and b.supported
        def w2(p,ct):
            el=np.hypot(p,ml)
            return m*m+ml*ml+2*m*e-2*(e+m)*el+2*e*p*ct
        np.testing.assert_allclose(w2(b.momentum_upper,1.),(m+mk)**2,atol=7e-15)
        if b.momentum_backward>0:
            np.testing.assert_allclose(w2(b.momentum_backward,-1.),(m+mk)**2,atol=7e-15)
        else:
            np.testing.assert_allclose(w2(b.momentum_lower,1.),(m+mk)**2,atol=7e-15)
        points,weights,_=model.rule(e,**kw,momentum_order=5,angular_order=5,kaon_order=5)
        for (tl,tk,ct),wt in zip(points,weights):
            if wt==0:continue
            context,threshold,early,feasible=density.geometry(e,tl,tk,ct,**kw)
            assert not early and feasible and abs(context['angkq'])<1
            assert context['am']==m and context['amk']==mk
            assert tk<=e-mk-ml-tl
    # Hit mass affects the independent native global gate, not event geometry.
    threshold=((C.proton_mass+ml+mk)**2-kw['hit_mass']**2)/(2*kw['hit_mass'])
    assert not model.support(threshold,**kw).nonempty
    assert model.support(threshold,**kw).valid

@pytest.mark.parametrize('reaction',['NP','PP'])
def test_independent_ordinary_measure_quadratic_oracle(reaction):
    kw=args(reaction);e=2.;ml=kw['lepton_mass'];m=C.proton_mass if reaction=='PP' else C.neutron_mass
    mk=C.kaon_neutral_mass if reaction=='NP' else C.kaon_charged_mass
    # Independent energy limits from forward two-body quadratic, not support().
    s=m*m+2*m*e;r=m+mk
    elmax=((e+m)*(s+ml*ml-r*r)+e*np.sqrt((s-(r+ml)**2)*(s-(r-ml)**2)))/(2*s)
    def outer(el):
        p=np.sqrt(el*el-ml*ml)
        cl=max(-1.,(r*r-m*m-ml*ml-2*m*e+2*(e+m)*el)/(2*e*p))
        def inner(ct):
            q2=p*p+e*e-2*e*p*ct;h=e-el+m;w2=h*h-q2
            d=w2+mk*mk-m*m
            qa,qb,qc=w2,-h*d,(d*d+4*q2*mk*mk)/4
            disc=max(0.,qb*qb-4*qa*qc)
            hi=(-qb+np.sqrt(disc))/(2*qa);lo=qc/(qa*hi)
            return max(0.,min(hi-mk,e-el-mk)-max(0.,lo-mk))
        return quad(inner,cl,1.,epsabs=1e-12,epsrel=2e-10)[0]
    # Break at backward W edge derived independently by a scalar root solve.
    from scipy.optimize import brentq
    wback=lambda el:m*m+ml*ml+2*m*e-2*(e+m)*el-2*e*np.sqrt(el*el-ml*ml)-r*r
    back=brentq(wback,ml,elmax)
    reference=quad(outer,ml,elmax,points=[back],epsabs=2e-10,epsrel=2e-9)[0]
    _,weights,_=model.rule(e,**kw,momentum_order=64,angular_order=64,kaon_order=2)
    np.testing.assert_allclose(jnp.sum(weights),reference,rtol=3e-8)

@pytest.mark.parametrize('reaction',['NP','PP'])
def test_parameter_derivatives_species_and_status(monkeypatch,reaction):
    def polynomial(parameters,energy,tl,tk,ct,**kwargs):
        p=jnp.asarray([parameters[k] for k in density.KEYS])
        count=kwargs['target'].Z if reaction=='PP' else kwargs['target'].A-kwargs['target'].Z
        value=count*jnp.sum(p*p*jnp.arange(1,7))
        return Prediction(value[None],jnp.asarray([Status.OK]),jnp.asarray([Status.UNQUALIFIED]),jnp.asarray([jnp.nan]))
    monkeypatch.setattr(model.azimuth,'azimuth',polynomial)
    p=jnp.asarray([.2,.1,.8,.4,2.7,-1.9]);kw=args(reaction)
    opts=dict(**kw,target=Target(1000080180,18,8),probe_pdg=14,momentum_order=4,angular_order=4,kaon_order=2)
    fn=lambda v:model.prediction(dict(zip(density.KEYS,v)),2.,**opts).values[0]
    _,w,_=model.rule(2.,**kw,momentum_order=4,angular_order=4,kaon_order=2)
    count=8 if reaction=='PP' else 10
    np.testing.assert_allclose(jax.jacfwd(fn)(p),2*count*jnp.sum(w)*p*jnp.arange(1,7))
    assert not model.support(float('nan'),**kw).valid
    with pytest.raises(NotImplementedError):model.prediction(dict(zip(density.KEYS,p)),2.,**dict(opts,probe_pdg=-14))
    with pytest.raises(ValueError):model.rule(2.,**kw,momentum_order=1)
