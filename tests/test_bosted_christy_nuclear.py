"""Independent source identities for developing nuclear Bosted dependencies."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import bosted_christy as r,bosted_christy_nuclear as n
from test_bosted_christy_free import fixture


def test_A_map_first_lexical_alias_lower_bound_fallback_and_live_clip():
    prefix='BostedChristy-SeparationE@Pdg='
    p={prefix+'1000060120':.02,prefix+'1000050120':-.01,prefix+'1000080160':.03}
    assert n.selected_map(p,prefix,12,positive_clip=True)==0
    assert n.selected_map(p,prefix,13,positive_clip=True)==.03
    assert n.selected_map(p,prefix,100,positive_clip=True)==.03
    assert jax.grad(lambda x:n.selected_map(p|{prefix+'1000050120':x},prefix,12,positive_clip=True))(-.01)==0
    assert jax.grad(lambda x:n.selected_map(p|{prefix+'1000080160':x},prefix,13,positive_clip=True))(.03)==1


def test_emc_polynomial_and_clamped_derivative():
    p={r.PREFIX+'EMCc':jnp.array([.2,.3,.1]),r.PREFIX+'EMCalpha':jnp.arange(9.)/100}
    for x in (.001,.2,.9):
        xx=np.clip(x,.0085,.7);expected=np.exp(.2+.3*np.log(xx)+.1*np.log(xx)**2)*12**sum(i/100*xx**i for i in range(9))
        np.testing.assert_allclose(n.emc(p,x,12),expected,rtol=2e-15)
    assert n.emc(p,.2,2)==1
    assert jax.grad(lambda x:n.emc(p,x,12))(.9)==0


def test_smear_a_keeps_literal_weight_normalization(monkeypatch):
    p,c=fixture();p[r.PREFIX+'PM']=.94;p[r.PREFIX+'MP']=.93
    monkeypatch.setattr(n,'_transverse',lambda p,q,w,c,deuterium=False:jnp.ones_like(w+q)*(3 if deuterium else 2))
    monkeypatch.setattr(n,'_longitudinal',lambda p,q,w,c:jnp.ones_like(w+q))
    tables=n.SmearingTables(jnp.ones(99),jnp.linspace(-3,3,99),jnp.ones(20),jnp.zeros(20),jnp.zeros(20),jnp.ones(200),jnp.zeros(200))
    value=n.smear_a(p,.3,1.6,0.,0.,constants=c.response,tables=tables,alpha=c.alpha)
    scale=(1.6**2-.93**2)/(8*np.pi**2*c.alpha)
    np.testing.assert_allclose(value,[.99*2*scale,.99*3*scale,.99*2,.99],rtol=3e-15)


def test_mec2009_native_cut_and_A_inactivity():
    p={r.PREFIX+'AM':.94,r.PREFIX+'MEC2009':jnp.array([1.,1.2,.1,.4,2.,.5,.1,.2]),'BostedChristy-p18@Pdg=1000060120':3.}
    q,w=.2,1.3;nu=(w*w-.94**2+q)/(2*.94);x=q/(2*.94*nu)
    expected=np.exp(-(w-1.2)**2/.1)/(1+.3/.4)**2*nu**.5*(1+3*12**(.1+.2*x))
    np.testing.assert_allclose(n.mec2009(p,12,q,w),expected,rtol=2e-15)
    assert n.mec2009(p,2,q,w)==0
    assert n.mec2009(p|{r.PREFIX+'MEC2009':p[r.PREFIX+'MEC2009'].at[0].set(1e-20)},12,q,w)==0


def test_batched_nuclear_smearing_controls_keep_node_axis(monkeypatch):
    p,c=fixture()
    monkeypatch.setattr(n,'_transverse',lambda p,q,w,c,deuterium=False:jnp.ones_like(w+q))
    monkeypatch.setattr(n,'_longitudinal',lambda p,q,w,c:jnp.ones_like(w+q))
    tables=n.SmearingTables(jnp.ones(99),jnp.linspace(-3,3,99),jnp.ones(20),jnp.zeros(20),jnp.zeros(20),jnp.ones(200),jnp.zeros(200))
    result=n.smear_a(p,jnp.array([.2,.3]),jnp.array([1.5,1.6]),jnp.array([0.,.01]),jnp.array([0.,.02]),constants=c.response,tables=tables,alpha=c.alpha)
    assert result.f1p.shape==(2,) and jnp.isfinite(result.f1p).all()
    separate=[n.smear_a(p,q,w,pf,er,constants=c.response,tables=tables,alpha=c.alpha).f1p for q,w,pf,er in ((.2,1.5,0.,0.),(.3,1.6,.01,.02))]
    np.testing.assert_allclose(result.f1p,separate,rtol=2e-15)


def test_A_map_rejects_negative_ion_schema_before_selection():
    import pytest
    for prefix in ('BostedChristy-SeparationE@Pdg=', 'BostedChristy-FermiMomentum@Pdg=', 'BostedChristy-p18@Pdg='):
        parameters={prefix+'-1000060120':7.,prefix+'1000060120':.02}
        for a in (12,100):
            with pytest.raises(ValueError,match='Negative ion keys'):
                n.selected_map(parameters,prefix,a,positive_clip=True)
        assert n.selected_map({prefix+'0':7.,prefix+'1000060120':.02},prefix,100,positive_clip=False)==.02
