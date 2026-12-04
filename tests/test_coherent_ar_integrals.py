"""Independent finite-bin measure/status checks with an analytic child."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import coherent_ar_integrals as model,coherent_ar_projection as child
from genie_diff_scanner.models import coherent_ar_current as current,coherent_ar_eikonal as optical
from genie_diff_scanner.models import coherent_ar_nucleus as nucleus,coherent_ar_wrapper as wrapper,coherent_ar
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
from genie_diff_scanner.core.contracts import Status


def options():
    c=current.Constants(optical.Constants(.19733,4.75811456443521,.7072932650889372,
        6.243348705214615,.17,2.13),1.,.84,1.28,.73,1.267,-1.21,2.,.093/.19733,.47717921300065247)
    return dict(mass_number=12,charge=6,current='NC',probe_sign=1,target_mass=11.18,
        lepton_mass=0.,direct_lepton_mass=0.,pion_mass=.1349768/.19733,geometry=nucleus.native_geometry(12),
        constants=c,electroweak=coherent_ar.Electroweak(.001,.97,1e12),
        wrapper_constants=wrapper.Constants(.938918747,.13957,.1349768,1e-8,2.568e27),
        normalization_rule=gauss_legendre(4),polar_rule=gauss_legendre(4))


def analytic_child(e,el,cosine,**kwargs):
    return child.Result(2+e*el+cosine,jnp.asarray(Status.OK),jnp.asarray(Status.UNQUALIFIED),jnp.asarray(jnp.nan))


def test_live_bin_measure_and_component_axis(monkeypatch):
    monkeypatch.setattr(model.projection,'outgoing_density',analytic_child);opts=options();rule=gauss_legendre(3)
    def fn(v):return model.integral(*v,rule,**opts).total
    def exact(v):
        e,lo,hi,cl,ch=v
        return (2*(hi-lo)+e*(hi*hi-lo*lo)/2)*(ch-cl)+(hi-lo)*(ch*ch-cl*cl)/2
    x=jnp.asarray([1.,.64,.66,.990,.995]);r=model.integral(*x,rule,**opts)
    assert r.values.shape==(1,) and r.value_status[0]==Status.OK and r.gradient_status[0]==Status.UNQUALIFIED
    assert np.isnan(r.errors[0])
    np.testing.assert_allclose(jax.jit(fn)(x),exact(x),rtol=3e-14)
    np.testing.assert_allclose(jax.jacfwd(fn)(x),jax.jacfwd(exact)(x),rtol=3e-14,atol=1e-17)
    np.testing.assert_allclose(jax.jacrev(fn)(x),jax.jacfwd(exact)(x),rtol=3e-14,atol=1e-17)


def test_invalid_inputs_survive_empty_and_unsupported_boxes(monkeypatch):
    monkeypatch.setattr(model.projection,'outgoing_density',analytic_child);opts=options();rule=gauss_legendre(2)
    for lo,hi in [(.64,.64),(.64,.66)]:
        r=model.integral(1.,lo,hi,.99,.995,rule,**(opts|{'target_mass':jnp.nan}))
        assert r.value_status[0]==Status.INVALID_INPUT and np.isnan(r.total)
    empty=model.integral(1.,.64,.64,.99,.995,rule,**opts)
    assert empty.value_status[0]==Status.PHYSICAL_ZERO and empty.total==0
    unsupported=model.integral(1.,.64,.66,-.1,.995,rule,**opts)
    assert unsupported.value_status[0]==Status.UNQUALIFIED and np.isnan(unsupported.total)
    bad=model.integral(1.,-.1,-.1,.99,.995,rule,**opts)
    assert bad.value_status[0]==Status.INVALID_INPUT


def test_child_failure_and_bad_rules_are_explicit(monkeypatch):
    opts=options();rule=gauss_legendre(2)
    monkeypatch.setattr(model.projection,'outgoing_density',lambda *a,**k:child.Result(jnp.nan,jnp.asarray(Status.INVALID_INPUT),jnp.asarray(Status.INVALID_INPUT),jnp.nan))
    r=model.integral(1.,.64,.66,.99,.995,rule,**opts)
    assert r.value_status[0]==Status.INVALID_INPUT and np.isnan(r.total)
    with pytest.raises(ValueError):model.integral(1.,.64,.66,.99,.995,(jnp.array([]),jnp.array([])),**opts)


def test_forward_box_lower_q2_bound_uses_internal_minimum():
    opts=options()|{'current':'CC','lepton_mass':.1056583745,'direct_lepton_mass':.1056583745/.19733,'pion_mass':.13957/.19733}
    assert model.supported_forward_box(1.,.64,.66,.990,.995,**opts)
    assert not model.supported_forward_box(1.,.64,.90,.990,.995,**opts)
