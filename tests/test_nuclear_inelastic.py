"""Offline measure, binding, support, spline and moving-boundary regressions."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import nuclear_c12 as n,inelastic_bound as b,res_em,dis_join
from genie_diff_scanner.models.tensor_em import INVALID,NONCONVERGED
from genie_diff_scanner.observables import inelastic_c12 as f
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
from test_res_dis import grid


def test_histogram_radial_marginal_against_independent_midpoint_sum():
    p=n.Parameters();w,atom=n.momentum_weights(p)
    assert float(w.min())>=0
    np.testing.assert_allclose(w.sum()+atom,1.,atol=2e-15)
    # An independent fine radial mesh, then exact native integer histogram mass.
    dr=3*p.r0*12**(1/3)/200000;r=(np.arange(200000)+.5)*dr;u=(r/p.density_a)**2
    rho=(1+p.density_alpha*u)*np.exp(-u)/((5.568+8.353*p.density_alpha)*p.density_a**3)
    weight=r*r*rho;weight/=sum(weight)
    count=np.minimum(np.floor((18*np.pi**2*rho)**(1/3)*p.hbarc*999).astype(int),998)
    denom=count*(count+1)*(2*count+1)/6
    for i in [1,19,80,190,250,268]:
        expected=np.sum(weight*np.where(count>=i,i*i/np.maximum(denom,1),0.))
        np.testing.assert_allclose(w[i-1],expected,rtol=6e-4,atol=1e-8)
    np.testing.assert_allclose(atom,weight[count==0].sum(),rtol=3e-4)


@pytest.mark.parametrize('field',['density_a','density_alpha','r0','hbarc'])
def test_radial_shell_motion_derivatives(field):
    p=n.Parameters();x=getattr(p,field)
    fn=jax.jit(lambda v:n.momentum_weights(p._replace(**{field:v}))[0][jnp.array([1,60,150,250])])
    ad=jax.jacfwd(fn)(x);h=1e-6*max(abs(x),.1)
    fd=(fn(x+h)-fn(x-h))/(2*h)
    np.testing.assert_allclose(ad,fd,rtol=5e-5,atol=1e-10)


def test_mho_two_roots_are_retained():
    p=n.Parameters();center=n.fermi_momentum(p,0.)
    peak=n.fermi_momentum(p,p.density_a*jnp.sqrt(1-1/p.density_alpha))
    k=(center+peak)/2
    a=float(n.radial_survival(p,k))
    assert 0<a<.02
    # Increasing the threshold removes both sides of the nonzero-radius peak.
    ad=jax.grad(lambda x:n.radial_survival(p,x))(k);h=1e-7
    fd=(n.radial_survival(p,k+h)-n.radial_survival(p,k-h))/(2*h)
    assert ad<0;np.testing.assert_allclose(ad,fd,rtol=2e-7)


def test_binding_masses_and_unsupported_branch_rejection():
    p=n.Parameters();pn=.2
    for s in [False,True]:
        en=n.bound_energy(p,pn,s)
        np.testing.assert_allclose(p.target_mass-en,np.sqrt(p.remnant_masses[int(s)]**2+pn**2),rtol=1e-14)
        np.testing.assert_allclose(jax.grad(lambda ma:n.bound_energy(p._replace(target_mass=ma),pn,s))(p.target_mass),1.)
    for name in ['SRC-Fraction','LFG-MomentumMax','MomentumDependentErmv','tensor_internal_parameters']:
        with pytest.raises(NotImplementedError):n.require_parameters([name])


def test_all_continuous_inputs_are_selectable_without_losing_other_sections():
    from genie_diff_scanner.models.nuclear_parameters import items,get,replace
    p=f.Parameters();entries=items(p)
    assert len(entries)==97 and len(set(k for k,_ in entries))==97
    for name,value in entries:
        pp=replace(p,name,value+.001)
        assert get(pp,name)==value+.001
    assert get(replace(p,'C12-density-a',1.72),'nuclear.density_a')==1.72
    with pytest.raises(NotImplementedError):get(p,'SRC-Fraction')


def test_dis_physical_pion_floor_survives_offshell_reconstruction():
    g=grid();p=f.Parameters();norms=res_em.normalizations(p.res,p.common,gauss_legendre(128))
    v=jnp.array([-.10507774,-.1621851,.0462612])
    val=b.state(g,p,p.nuclear,p.nuclear_dis,.56,.3,.809016994375,v,False,norms)
    assert val[1]==0 # Wo is above pion threshold, physical W is below it.


def test_spline_knots_and_parameter_derivatives():
    p=f.Parameters();s=dis_join.build(p.dis,p.common,False)
    np.testing.assert_allclose(jax.vmap(lambda w:dis_join.evaluate(s,w))(s.x),s.y,rtol=2e-14,atol=2e-14)
    fn=lambda cut:dis_join.evaluate(dis_join.build(p.dis,p.common._replace(wcut=cut),False),1.57)
    ad=jax.grad(fn)(1.7);h=1e-6
    np.testing.assert_allclose(ad,(fn(1.7+h)-fn(1.7-h))/(2*h),rtol=2e-5,atol=1e-7)
    assert jnp.isfinite(ad)


def test_nuclear_moving_boundaries_refine_and_match_fd():
    g=grid();p=f.Parameters();r=f.rules(2,4,4);rr=f.rules(4,8,6)
    def calculate(cut,rule):return f.integral(g,p._replace(common=p.common._replace(wcut=cut)),2.222,1.1,.9,rule,'direct')
    fn=jax.jit(calculate);jac=jax.jit(jax.jacfwd(calculate))
    a=jac(1.7,r);v=jac(1.7,rr)
    np.testing.assert_allclose(a,v,rtol=4e-4,atol=1e-4)
    h=1e-6;fd=(fn(1.7+h,rr)-fn(1.7-h,rr))/(2*h)
    np.testing.assert_allclose(v,fd,rtol=2e-5,atol=1e-4)
    assert v[0]>0 and v[1]<0


def test_invalid_and_physical_zero_are_distinct():
    g=grid();p=f.Parameters();r=f.rules(2,2,2,32)
    check=jax.jit(f.checked_density)
    bad=check(g,p._replace(nuclear=p.nuclear._replace(target_mass=-1)),2.222,1.2,.9,r,r)
    assert bad.prediction.status==INVALID and np.isnan(bad.prediction.channels).all()
    zero=check(g,p,2.222,2.1,.999,r,r)
    assert zero.prediction.status==0;np.testing.assert_array_equal(zero.prediction.channels,0.)
    with pytest.raises(ValueError):f.join_valid(p,'typo')
    assert not f.join_valid(p._replace(dis=p.dis._replace(mult2=(0.,.3))),'scanner_cached')
