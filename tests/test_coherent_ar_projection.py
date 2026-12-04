"""Independent angular measure checks with a constant supplied contraction."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import coherent_ar_projection as model,coherent_ar_current as current
from genie_diff_scanner.models import coherent_ar_eikonal as optical,coherent_ar_nucleus as nucleus,coherent_ar_wrapper as wrapper,coherent_ar
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
from genie_diff_scanner.core.contracts import Status

def fixture(monkeypatch):
    c=current.Constants(optical.Constants(.19733,4.75811456443521,.7072932650889372,
        6.243348705214615,.17,2.13),1.,.84,1.28,.73,1.267,-1.21,2.,.093/.19733,.47717921300065247)
    monkeypatch.setattr(model.prepared,'prepare',lambda *a,**k:None)
    monkeypatch.setattr(model.prepared,'hadronic_current',lambda *a,**k:jnp.ones(4,dtype=jnp.complex128))
    monkeypatch.setattr(model,'_contract',lambda *a,**k:jnp.asarray(1.))
    return dict(mass_number=12,charge=6,current='NC',probe_sign=1,target_mass=11.18,
        lepton_mass=0.,direct_lepton_mass=0.,pion_mass=.1349768/.19733,geometry=nucleus.native_geometry(12),
        constants=c,electroweak=coherent_ar.Electroweak(.001,.97,1e12),
        wrapper_constants=wrapper.Constants(.938918747,.13957,.1349768,1e-8,2.568e27),
        normalization_rule=gauss_legendre(4),polar_rule=gauss_legendre(4))

def test_constant_contraction_has_pion_solid_angle_and_common_azimuth(monkeypatch):
    options=fixture(monkeypatch)
    def expected(energy):
        hb=options['constants'].optical.hbar;e=energy/hb;el=.65/hb
        pion=jnp.sqrt((e-el)**2-options['pion_mass']**2);ew=options['electroweak']
        direct=.5*ew.gf_fermi_units**2/8*el*pion/e/(32*jnp.pi**5)*ew.cm38_conversion/hb
        return direct*(4*jnp.pi)*(2*jnp.pi)*1e-38*options['wrapper_constants'].cm2
    fn=lambda e:model.outgoing_density(e,.65,np.cos(.12),**options).value
    np.testing.assert_allclose(jax.jit(fn)(1.),expected(1.),rtol=3e-15)
    np.testing.assert_allclose(jax.grad(fn)(1.),jax.grad(expected)(1.),rtol=3e-14)
    result=model.outgoing_density(1.,.65,np.cos(.12),**options)
    assert result.value_status==Status.OK and result.gradient_status==Status.UNQUALIFIED
    assert np.isnan(result.numerical_error)

def test_invalid_input_does_not_become_a_threshold_zero(monkeypatch):
    options=fixture(monkeypatch)
    result=model.outgoing_density(.1,.05,.9,**(options|{'target_mass':jnp.nan}))
    assert result.value_status==Status.INVALID_INPUT and np.isnan(result.value)
    zero=model.outgoing_density(.1,.05,.9,**options)
    assert zero.value_status==Status.PHYSICAL_ZERO and zero.value==0

def test_negative_quadrature_weights_are_invalid(monkeypatch):
    options=fixture(monkeypatch)
    nodes,weights=options['polar_rule'];options['polar_rule']=(nodes,-weights)
    result=model.outgoing_density(1.,.65,np.cos(.12),**options)
    assert result.value_status==Status.INVALID_INPUT and np.isnan(result.value)


def test_empty_quadrature_rule_is_not_a_physical_zero(monkeypatch):
    options=fixture(monkeypatch)
    for name in ('polar_rule','normalization_rule'):
        bad=options|{name:(jnp.asarray([]),jnp.asarray([]))}
        with pytest.raises(ValueError):model.outgoing_density(1.,.65,np.cos(.12),**bad)
