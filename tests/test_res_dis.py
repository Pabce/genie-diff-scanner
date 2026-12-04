"""Elementary controls independent of a GENIE installation or external PDFs."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.assets.grv98 import Grid,evaluate,diagonal_crossings
from genie_diff_scanner.models import res_em,dis_em
from genie_diff_scanner.models.inelastic_common import Common
from genie_diff_scanner.models.inelastic_parameters import binding,replace
from genie_diff_scanner.models.tensor_em import INVALID,NONSMOOTH
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
from genie_diff_scanner.observables.inelastic_w import Parameters,integral


def grid():
    x=jnp.array([.001,.1,.5,1.]);q=jnp.array([.8,1.,3.])
    xx,qq=jnp.meshgrid(jnp.log(x),jnp.log(q),indexing='ij')
    # Curved vertex data makes the two triangulations observably different.
    a=2+.01*xx*qq
    return Grid(x,q,jnp.array([[1,0],[0,1],[1,0]]),jnp.repeat(a[:,:,None],6,axis=2))


def test_pdf_triangle_interpolation_is_barycentric_not_bilinear():
    g=grid();u,v=.2,.7;i,j=1,0
    x=float(g.x[i])**(1-u)*float(g.x[i+1])**u
    q=float(g.q2[j])**(1-v)*float(g.q2[j+1])**v
    a=np.asarray(g.coefficients)
    expected=((1-u-v)*a[i,j]+u*a[i+1,j]+v*a[i,j+1])[0]
    uv=float(evaluate(g,x,q)[0])
    np.testing.assert_allclose(uv,expected*(1-x)**3*np.sqrt(x),rtol=1e-13)
    assert abs(expected-((1-u)*(1-v)*a[i,j]+u*(1-v)*a[i+1,j]+(1-u)*v*a[i,j+1]+u*v*a[i+1,j+1])[0])>1e-5


def test_pdf_floor_has_a_real_jump_and_is_flagged():
    g=grid();a=evaluate(g,.23,.8);b=evaluate(g,.23,.8+1e-10)
    assert np.max(abs(np.asarray(a-b)))>1e-8
    p=dis_em.Parameters();r,gp=dis_em.value_and_jacobian(g,p,Common(),3.,1.61,.37,False)
    assert r.status==NONSMOOTH
    assert np.isnan(gp.pdf_q2_min).all()


def test_all_resonances_norms_and_physical_zeros():
    p=res_em.Parameters();c=Common();r=gauss_legendre(256)
    a=np.array(res_em.normalizations(p,c,r));b=np.array(res_em.normalizations(p,c,gauss_legendre(512)))
    assert np.all(a>0);np.testing.assert_allclose(a,b,rtol=1e-11)
    for n in (False,True):
        prediction=jax.jit(res_em.density)(p,c,3.,1.61,.37,n,r)
        assert prediction.channels.shape==(18,) and np.isfinite(prediction.channels).all()
        assert np.all(prediction.channels>=0)
    # Moorhouse zero proton amplitudes are model selection rules, not missing rows.
    vals=res_em.density(p,c,3.,1.61,.37,False,r).channels
    np.testing.assert_array_equal(vals[jnp.array([3,4,5,17])],0.)
    np.testing.assert_array_equal(res_em.density(p,c,3.,1.701,.37,False,r).channels,0.)
    np.testing.assert_array_equal(res_em.density(p,c,3.,1.61,.01,False,r).channels,0.)


def test_bw_normalization_mass_derivative_is_not_detached():
    p=res_em.Parameters();c=Common();rule=gauss_legendre(256)
    def fn(m):return res_em.normalizations(p._replace(masses=p.masses[:1]+(m,)+p.masses[2:]),c,rule)[1]
    m=p.masses[1];ad=float(jax.grad(fn)(m));h=1e-5
    fd=float((fn(m+h)-fn(m-h))/(2*h))
    assert abs(ad)>1e-3;np.testing.assert_allclose(ad,fd,rtol=1e-7)


def test_kno_normalization_and_multiplicity_jump():
    p=dis_em.Parameters();c=Common()
    np.testing.assert_allclose(dis_em.multiplicity_suppression(p,c,1.15,False),.1,rtol=1e-14)
    boundary=c.neutron_mass+2*c.charged_pion_mass
    before=float(dis_em.multiplicity_suppression(p,c,boundary-1e-8,False))
    after=float(dis_em.multiplicity_suppression(p,c,boundary+1e-8,False))
    assert after>before+.01
    one=p._replace(mult2=(1.,1.),mult3=(1.,1.))
    for w in (1.3,1.6,2.):np.testing.assert_allclose(dis_em.multiplicity_suppression(one,c,w,False),1.,rtol=1e-14)


def test_wcut_leibniz_term_and_refinement_on_physical_kernels():
    g=grid();p=Parameters();p=replace(p,'PDF-Q2min',.9)
    e,q,lo,hi=4.,.43,1.12,2.18;nr=gauss_legendre(256)
    def with_rule(rule):return jax.jit(lambda cut:integral(g,replace(p,'Wcut',cut),e,q,False,lo,hi,rule,nr))
    a=with_rule(gauss_legendre(12));b=with_rule(gauss_legendre(24));cut=p.common.wcut
    np.testing.assert_allclose(a(cut),b(cut),rtol=2e-8)
    ad=np.array(jax.jacfwd(b)(cut));h=1e-5
    fd=np.array((b(cut+h)-b(cut-h))/(2*h));np.testing.assert_allclose(ad,fd,rtol=1e-7)
    norms=res_em.normalizations(p.res,p.common,nr)
    res=float(jnp.sum(res_em.raw_channels(p.res,p.common._replace(wcut=cut+1e-10),e,cut,q,False,norms)))
    bare=float(dis_em.bare(g,p.dis,p.common,e,cut,q,False))
    suppression=float(dis_em.multiplicity_suppression(p.dis,p.common,cut,False))*p.dis.nrb_scale
    np.testing.assert_allclose(ad,[res,bare*(suppression-1)],rtol=2e-8,atol=1e-8)
    assert ad[0]>0 and ad[1]<0


def test_invalid_inputs_and_unsupported_parameters():
    r=res_em.density(res_em.Parameters(mv=-1),Common(),3.,1.3,.4,False,gauss_legendre(16))
    assert r.status==INVALID and np.isnan(r.channels).all()
    r=dis_em.density(grid(),dis_em.Parameters(scale=-1),Common(),3.,1.3,.4,False)
    assert r.status==INVALID and np.isnan(r.channels).all()
    for name in ['RES-Ma','KNO-EM-Alpha-vp','Use2016Corrections','tensor_internal_parameters','RFG-NucRemovalE@Pdg=1000060120']:
        with pytest.raises(NotImplementedError):binding(name)


def test_common_wcut_is_stored_once():
    p=replace(Parameters(),'Wcut',1.81)
    assert p.common.wcut==1.81
    assert not hasattr(p.res,'wcut') and not hasattr(p.dis,'wcut')


def test_full_integral_gradient_convergence_and_floor_rejection():
    from genie_diff_scanner.observables.inelastic_w import checked_integral
    from genie_diff_scanner.models.tensor_em import OK
    f=jax.jit(checked_integral);p=replace(Parameters(),'PDF-Q2min',.9)
    args=(4.,.43,False,1.12,2.18,gauss_legendre(32),gauss_legendre(64),gauss_legendre(128),gauss_legendre(256))
    # A RES width cap equals the upper endpoint but is inactive above Wcut.
    r=f(grid(),p,*args)
    assert r.status==OK
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(r.jacobian))
    r=f(grid(),replace(p,'PDF-Q2min',.8),*args)
    assert r.status==NONSMOOTH
    assert all(np.isnan(x).all() for x in jax.tree.leaves(r.jacobian))


def test_selected_fit_derivatives_do_not_vary_fixed_pdf_floor():
    from genie_diff_scanner.observables.inelastic_w import checked_integral
    from genie_diff_scanner.models.tensor_em import OK
    names=('RES-EM-XSecScale','RES-Mv','RES-Omega','DIS-EM-XSecScale','NRB-EM-XSecScale','Wcut')
    r=jax.jit(checked_integral,static_argnames=('parameter_names',))(grid(),Parameters(),4.,.43,False,1.12,2.18,
        gauss_legendre(32),gauss_legendre(64),gauss_legendre(128),gauss_legendre(256),parameter_names=names)
    assert r.status==OK and r.jacobian.shape==(2,6)
    assert np.isfinite(r.jacobian).all()
    np.testing.assert_allclose(r.jacobian[:,0],[r.value[0],0],rtol=1e-12,atol=1e-10)
    np.testing.assert_allclose(r.jacobian[:,3],[0,r.value[1]],rtol=1e-12,atol=1e-10)


def test_coincident_inactive_caps_do_not_create_dis_mass_derivative():
    p=replace(Parameters(),'PDF-Q2min',.9);g=grid();rule=gauss_legendre(32);nr=gauss_legendre(256)
    # F15(1680) and P11(1710) both have a width cap at W=1.93 > Wcut.
    def fn(m):
        masses=p.res.masses[:11]+(m,)+p.res.masses[12:]
        pp=p._replace(res=p.res._replace(masses=masses))
        return integral(g,pp,4.,.43,False,1.12,2.18,rule,nr)
    f=jax.jit(fn);m=p.res.masses[11];ad=np.array(jax.jacfwd(f)(m));h=1e-5
    fd=np.array((f(m+h)-f(m-h))/(2*h))
    np.testing.assert_allclose(ad,fd,rtol=1e-6,atol=1e-7)
    np.testing.assert_allclose(ad[1],0.,atol=1e-9)
