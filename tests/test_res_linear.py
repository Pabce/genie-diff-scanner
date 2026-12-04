import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import res_linear as m,res_weak as rs,res_bskln as brs


def parameters(current='CC'):
    common=dict(zip(rs.WIDTH_KEYS,(6.,4.,2.)))
    p={'RES-Zeta':.762,'RES-Omega':1.05,'RES-Ma':1.12,'RES-Mv':.84,'Wcut':1.7}
    p['RES-CC-XSecScale' if current=='CC' else 'RES-NC-XSecScale']=1.
    if current=='CC':p['CKM-Vud']=.97417
    b=p|{'GVCAL-Cv3':2.13,'GVCAL-Cv4':1.51,'GVCAL-Cv51':.48,'GVCAL-Cv52':.776,'RES-CA50':1.2}
    out=dict(coefficients=jnp.array([.7,1.3]),normalization_widths=common,rs=p,brs=b)
    if current=='NC':out['helicity']={'WeinbergAngle':.49}
    return out


def test_physical_children_order_normalisation_and_coefficient_jvp():
    p=parameters();pr,pb=m.child_parameters(p,current='CC');counts=rs.normalization_counts(pr)
    opts=dict(current='CC',probe=14,hit=2112,resonance=0,counts=counts)
    children=jnp.array([rs.density(pr,5.,1.23,.2,**opts),brs.density(pb,5.,1.23,.2,profile=m.BRS_PROFILE,**opts)])
    result=m.density(p,5.,1.23,.2,normalise=True,**opts)
    np.testing.assert_allclose(result.total,jnp.dot(p['coefficients'],children)/jnp.sum(p['coefficients']),rtol=2e-15)
    assert result.values.shape==(1,) and result.value_status[0]==Status.OK and result.gradient_status[0]==Status.UNQUALIFIED
    fn=lambda v:m.density(p|dict(coefficients=v),5.,1.23,.2,**opts).total
    np.testing.assert_allclose(jax.jit(jax.grad(fn))(p['coefficients']),children,rtol=2e-14)


def test_invalid_child_is_not_hidden_by_zero_weight_or_empty_support():
    p=parameters();pr,_=m.child_parameters(p,current='CC');counts=rs.normalization_counts(pr);opts=dict(current='CC',probe=14,hit=2112,resonance=0,counts=counts)
    bad=p|dict(coefficients=jnp.array([1.,0.]),brs=p['brs']|{'RES-Ma':jnp.nan})
    for e in (.01,5.):
        r=m.density(bad,e,1.23,.2,**opts);assert r.value_status[0]==Status.INVALID_INPUT and np.isnan(r.total)
    wrong=tuple(n+2 for n in counts);r=m.density(p,.01,1.23,.2,**(opts|dict(counts=wrong)))
    # The native outer ValidKinematics mask excludes both children here.
    assert r.value_status[0]==Status.PHYSICAL_ZERO and r.total==0.
    r=m.density(p,5.,1.23,.2,**(opts|dict(counts=wrong)));assert r.value_status[0]>=Status.UNQUALIFIED and np.isnan(r.total)


def test_nc_factory_angle_and_width_binding_are_explicit():
    p=parameters('NC');pr,pb=m.child_parameters(p,current='NC');assert pr['WeinbergAngle']==pb['WeinbergAngle']==p['helicity']['WeinbergAngle']
    counts=rs.normalization_counts(pr);r=m.density(p,5.,jnp.array([1.23,1.4]),.2,current='NC',probe=-14,hit=2212,resonance=0,counts=counts)
    assert r.values.shape==(1,2) and r.total.shape==(2,) and np.isfinite(r.total).all()
    import pytest
    with pytest.raises(ValueError):m.child_parameters(p|dict(brs=p['brs']|{rs.WIDTH_KEYS[0]:7.}),current='NC')
