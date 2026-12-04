import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import res_linear_integrals as m,res_linear as composition,res_weak as rs,res_bskln as brs
from genie_diff_scanner.core.contracts import Status


def parameters():
    # Exact consumer schema; an explicit cap below the delta width cap avoids
    # an accidental physical cutoff tie in this raw algebra test.
    own={'RES-Zeta':.76338,'RES-Omega':1.05,'RES-Ma':1.12,'RES-Mv':.84,'Wcut':1.65,
         'RES-CC-XSecScale':1.,'CKM-Vud':.97417}
    return dict(coefficients=jnp.array([.7,1.3]),normalization_widths=dict(zip(rs.WIDTH_KEYS,(6.,4.,2.))),
        rs=own,brs=own|{'GVCAL-Cv3':2.13,'GVCAL-Cv4':1.51,'GVCAL-Cv51':.48,'GVCAL-Cv52':.766,'RES-CA50':1.2})


def test_raw_total_combines_both_live_child_measures():
    p=parameters();pr,pb=composition.child_parameters(p,current='CC');counts=rs.normalization_counts(pr)
    opts=dict(current='CC',probe=14,hit=2112,resonance=0,counts=counts,w_order=8,q_order=8)
    children=jnp.array([rs.integral(pr,1.5,**opts),brs.integral(pb,1.5,profile=composition.BRS_PROFILE,**opts)])
    result=m.integral(p,1.5,normalise=True,**opts)
    np.testing.assert_allclose(result.total,jnp.dot(p['coefficients'],children)/jnp.sum(p['coefficients']),rtol=2e-15)
    assert result.values.shape==(1,) and result.gradient_status[0]==Status.UNQUALIFIED and np.isnan(result.errors[0])
    fn=lambda x:m.integral(p|dict(coefficients=x),1.5,normalise=False,**opts).total
    np.testing.assert_allclose(jax.grad(fn)(p['coefficients']),children,rtol=2e-14)


def test_total_does_not_hide_invalid_zero_weight_child_or_empty_support():
    p=parameters();pr,_=composition.child_parameters(p,current='CC');counts=rs.normalization_counts(pr)
    opts=dict(current='CC',probe=14,hit=2112,resonance=0,counts=counts,w_order=4,q_order=4)
    for energy in (.01,1.5):
        bad=p|dict(coefficients=jnp.array([1.,0.]),brs=p['brs']|{'RES-Ma':jnp.nan})
        result=m.integral(bad,energy,**opts);assert result.value_status[0]==Status.INVALID_INPUT and np.isnan(result.total)
    result=m.integral(p,.01,**opts);assert result.total==0 and result.value_status[0]==Status.PHYSICAL_ZERO
    bad_counts=tuple(n+2 for n in counts)
    result=m.integral(p,.01,**(opts|dict(counts=bad_counts)))
    assert result.value_status[0]>=Status.UNQUALIFIED and np.isnan(result.total)
