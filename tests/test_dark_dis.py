"""Structural guards for the developing native dark DIS composition."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import dark_dis as d


def params():
 p={k:1. for k in d.KEYS};p.update(DarkLeftCharge=.7,DarkRightCharge=-.3,DarkScalarCharge=.8,ZpCoupling=.2);return p


def test_free_scalar_contraction_and_inactive_own_scales():
 p=params();f=jnp.array([0.,2.,0.,0.,0.,0.]);kw=dict(dark_mass=.1,mediator_mass=.3,hit_mass=.94,probe_pdg=2000010000,velocity_mode=2)
 v=d.contract(p,f,2.,.3,.2,**kw)
 q2=2*.94*2*.3*.2;front=.2**4/(q2+.3**2)**2*.94*2/(64*np.pi)*4/(4-.1**2)
 assert np.isclose(float(v),front*2*.8**2*(.2-2)**2*2,rtol=3e-15)
 changed=dict(p);changed.update({'DIS-CC-XSecScale':4.,'DIS-NC-XSecScale':5.,'DIS-EM-XSecScale':6.,'WeinbergAngle':.2})
 assert float(d.contract(changed,f,2.,.3,.2,**kw))==float(v)


def test_dark_antiparticle_only_changes_supplied_f3_sign():
 p=params();f=jnp.array([0.,0.,1.,0.,0.,0.]);kw=dict(dark_mass=.1,mediator_mass=.3,hit_mass=.94,velocity_mode=0)
 assert d.contract(p,f,2.,.3,.2,probe_pdg=2000010000,**kw)>0
 assert d.contract(p,f,2.,.3,.2,probe_pdg=-2000010000,**kw)==0
 # The real native dark SF F3 is zero; this checks only contraction wiring.


def test_native_support_empty_sentinel_and_moving_upper_bound():
 kw=dict(hit_mass=.94,dark_mass=.1,neutron_mass=.939565413,photon_test_mass=.001,epsilon=1e-10)
 lo,hi,ql,qh=d.support_limits(2.,1.2,**kw);assert lo<1.2<hi and 0<=ql<qh
 low=d.support_limits(.01,1.2,**kw);assert float(low[0])==float(low[1])==-1
 slope=jax.grad(lambda e:d.support_limits(e,1.2,**kw)[1])(2.);assert slope>0


def test_unresolved_provider_and_selector_rejected():
 with pytest.raises(NotImplementedError):d.structure_functions(None,{},.3,1.,target=None,hit_pdg=2212,probe_pdg=2000010000,pdf_model='unknown')
 with pytest.raises(NotImplementedError):d.contract(params(),jnp.ones(6),2.,.3,.2,dark_mass=.1,mediator_mass=.3,hit_mass=.94,probe_pdg=2000010000,velocity_mode=1)


def test_inactive_native_sf_branches_skip_singular_pdf_arithmetic():
 from genie_diff_scanner.core import Target
 from genie_diff_scanner.models.dis_structure import BASE_KEYS,BY_KEYS,PDF_KEYS
 structure={k:1. for k in BASE_KEYS+BY_KEYS};pdf={k:1. for k in PDF_KEYS};structure['BY-CsU']=-1.
 for probe,target,hit in ((-2000010000,Target(1000060120,12,6),2212),(2000010000,Target(1000000010,1,0),2212)):
  def fn(cs):
   p={'structure':dict(structure,**{'BY-CsU':cs}),'pdf':pdf}
   return d.structure_functions(None,p,.3,1.,target=target,hit_pdg=hit,probe_pdg=probe)
  np.testing.assert_array_equal(fn(-1.),np.zeros(6))
  np.testing.assert_array_equal(jax.jit(fn)(-1.),np.zeros(6))
  np.testing.assert_array_equal(jax.jacfwd(fn)(-1.),np.zeros(6))
  assert float(jax.grad(lambda cs:jnp.sum(fn(cs)))(-1.))==0.
