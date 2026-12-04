"""NLO positive-ratio, signed-LO sum and failure-propagation contracts."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import hedis_lo,hedis_lo_xsec,hedis_nlo_xsec as model
from genie_diff_scanner.core import Target
from genie_diff_scanner.core.contracts import Status

P={k:1. for k in model.KEYS};P.update(MassW=80.4,MassZ=91.1876,Rho=.03,Sin2ThW=.23)
P.update({'XGrid-Min':1e-6,'Q2Grid-Min':1.,'Q2Grid-Max':1e4,'Xsec-Wmin':2.})
CHANNELS=hedis_lo.channels('CC',12,2212)
OPTIONS=dict(target=Target(1000060120,12,6),lepton_mass=.00051099895,mass_terms=False,assume_free_nucleon=True)


def tables(coefficients,higher):
    x=jnp.array([.01,.9]);q2=jnp.array([1.,1e4]);v=jnp.zeros((len(CHANNELS),2,2,3))
    for i,c in enumerate(coefficients):v=v.at[i,:,:,1].set(c)
    lo=hedis_lo.Tables(x,q2,v,jnp.asarray(True));total=jnp.sum(v,axis=0,keepdims=True)
    high=jnp.zeros((1,2,2,3)).at[:,:,:,1].set(higher)
    return model.Tables(lo,hedis_lo.Tables(x,q2,total,jnp.asarray(True)),hedis_lo.Tables(x,q2,high,jnp.asarray(True)),jnp.asarray(Status.OK),jnp.asarray(Status.UNQUALIFIED))


def test_ratio_uses_sum_of_structure_functions_before_channel_clipping():
    t=tables([4.,-1.,2.],10.)
    base=hedis_lo_xsec.from_tables(P,t.quark_lo,CHANNELS[0],1e4,.1,200.,**OPTIONS)
    r=model.from_tables(P,t,CHANNELS,0,1e4,.1,200.,**OPTIONS)
    np.testing.assert_allclose(r.values[0],2*base,rtol=3e-15)
    negative=model.from_tables(P,t,CHANNELS,1,1e4,.1,200.,**OPTIONS)
    assert negative.values[0]==0 and negative.value_status[0]==Status.PHYSICAL_ZERO


def test_zero_nucleon_lo_retains_positive_channel_without_division():
    t=tables([1.,-1.],10.)
    base=hedis_lo_xsec.from_tables(P,t.quark_lo,CHANNELS[0],1e4,.1,200.,**OPTIONS)
    r=jax.jit(lambda:model.from_tables(P,t,CHANNELS,0,1e4,.1,200.,**OPTIONS))()
    np.testing.assert_allclose(r.values[0],base,rtol=3e-15)
    assert np.isfinite(r.values).all()


def test_failed_construction_not_hidden_by_zero_point_support():
    t=tables([1.],2.)
    for status in (Status.UNSUPPORTED,Status.NONCONVERGED):
        bad=t._replace(value_status=jnp.asarray(status),nucleon_nlo=t.nucleon_nlo._replace(defined=False))
        r=model.from_tables(P,bad,CHANNELS,0,1.,.1,200.,**OPTIONS)
        assert r.value_status[0]==status and np.isnan(r.values[0])
    bad=t._replace(nucleon_nlo=t.nucleon_nlo._replace(defined=False))
    r=model.from_tables(P,bad,CHANNELS,0,1.,.1,200.,**OPTIONS)
    assert r.value_status[0]==Status.INVALID_INPUT and np.isnan(r.values[0])
