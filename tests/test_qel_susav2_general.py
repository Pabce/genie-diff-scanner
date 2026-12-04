"""Analytic conventions for the raw named SuSAv2 QE consumer."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import pytest
from genie_diff_scanner.models import qel_susav2_general as m
from genie_diff_scanner.models.nuclear_general import Target
from genie_diff_scanner.assets.tensors import Tensor
from genie_diff_scanner.core.contracts import Status


def parameters(profile):
 p={profile.scale_key:1.,m.CARBON:.025,m.removal_key(profile.target.a):.035,
    'EM-Q2-min':.02,'CKM-Vud':.974,m.kf_key('SuSA',1000060120):.228,m.kf_key('SuSA',1000180400):.241,
    'QvalueShiftDefault':.1}
 return {k:p[k] for k in m.parameter_keys(profile,p)}


def tensor():
 return Tensor(jnp.array([0.,1.]),jnp.array([0.,2.]),jnp.tile(jnp.array([1.,0.,1.,0.,1.]),(2,2,1)))


def test_distinct_qe_species_and_inverse_kf_scaling():
 for probe,hit,species in ((14,2112,22),(-14,2212,18),(11,2212,9),(11,2112,11)):
  profile=m.Profile(Target(40,18),probe,hit,kf_target_pdg=1000180400)
  p=parameters(profile)
  assert m.target_scale(profile,p)==pytest.approx(species*.228/.241)
  assert m.energy_shift(profile,p)==pytest.approx(.01)
  dp=jax.grad(lambda x:m.target_scale(profile,p|{m.kf_key('SuSA',1000180400):x}))(.241)
  assert dp==pytest.approx(-species*.228/.241**2)


def test_removal_shared_identity_and_optional_shifter():
 profile=m.Profile(Target(12,6),14,2112,qvalue_shifter=True,reference_q_value=.017)
 p=parameters(profile);assert m.energy_shift(profile,p)==pytest.approx(.0017)
 assert jax.grad(lambda eb:m.energy_shift(profile,p|{m.CARBON:eb}))(.025)==0.
 profile=m.Profile(Target(40,18),14,2112,kf_target_pdg=1000180400,qvalue_shifter=True,reference_q_value=.017)
 p=parameters(profile);assert m.energy_shift(profile,p)==pytest.approx(.0127)
 assert jax.grad(lambda eb:m.energy_shift(profile,p|{m.CARBON:eb}))(.025)==pytest.approx(-1.1)


def test_component_axis_signed_scale_and_input_priority():
 profile=m.Profile(Target(12,6),11,2212);p=parameters(profile)
 fn=lambda pp,tl:m.differential(tensor(),profile,pp,1.,tl,.8,incident_mass=.000511,final_mass=.000511)
 r=jax.jit(fn)(p,.7)
 assert r.values.shape==(1,) and float(r.total)>0 and int(r.gradient_status[0])==Status.UNQUALIFIED
 negative=fn(p|{profile.scale_key:-1.},.7)
 assert negative.total==pytest.approx(-r.total) and int(negative.value_status[0])==Status.OK
 bad=fn(p|{m.CARBON:float('nan')},-.1)
 assert int(bad.value_status[0])==Status.INVALID_INPUT and jnp.isnan(bad.total)
 zero=fn(p,-.1);assert zero.total==0 and int(zero.value_status[0])==Status.PHYSICAL_ZERO
 assert int(m.differential(None,profile,p,1.,.7,.8,incident_mass=0.,final_mass=0.).value_status[0])==Status.MISSING_ASSET


def test_strict_active_parameters_and_process_selection():
 profile=m.Profile(Target(12,6),14,2112);p=parameters(profile)
 with pytest.raises(ValueError):m.differential(tensor(),profile,p|{'QEL-NC-XSecScale':1.},1.,.7,.8,incident_mass=0.,final_mass=.105)
 with pytest.raises(ValueError):m.Profile(Target(12,6),14,2212)
 with pytest.raises(NotImplementedError):m.Profile(Target(12,6),-11,2212)


def test_kf_lookup_uses_proton_even_for_neutron_conditioned_target():
 table={1000060120:(.228,.229),1000180400:(.241,.260)}
 target=Target(40,18,neutron=True)
 profile,values=m.profile_from_table(target,14,2112,table)
 assert profile.kf_target_pdg==1000180400
 assert values[m.kf_key('SuSA',1000180400)]==.241
 assert values[m.kf_key('SuSA',1000060120)]==.228
