import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import hedis_lo as lo,hedis_nlo_xsec as xs,hedis_nlo_integrals as model
from genie_diff_scanner.core.contracts import Status,Target

P={k:1. for k in xs.KEYS};P.update(MassW=80.4,MassZ=91.1876,Rho=.03,Sin2ThW=.23)
P.update({'XGrid-Min':1e-6,'Q2Grid-Min':1.,'Q2Grid-Max':1e4,'Xsec-Wmin':2.})
CHANNELS=lo.channels('CC',12,2212)
OPTIONS=dict(w_bounds=(2.,3.),q2_bounds=(.2,1.),order=2,target=Target(1000060120,12,6),lepton_mass=.1056583745,mass_terms=True)


def tables():
    x=jnp.array([.01,.8]);q=jnp.array([.1,10.]);v=jnp.ones((len(CHANNELS),2,2,3));total=jnp.sum(v,axis=0,keepdims=True)
    a=lo.Tables(x,q,v,jnp.asarray(True));b=lo.Tables(x,q,total,jnp.asarray(True))
    return xs.Tables(a,b,b,jnp.asarray(Status.OK),jnp.asarray(Status.UNQUALIFIED))


def test_failed_construction_cannot_become_empty_physical_zero():
    t=tables()._replace(value_status=jnp.asarray(Status.UNSUPPORTED))
    r=model.from_tables(dict(P,**{'Xsec-Wmin':4.}),t,CHANNELS,0,1e4,**OPTIONS)
    assert r.value_status[0]==Status.UNSUPPORTED and np.isnan(r.values[0])


def test_valid_empty_bin_is_physical_zero():
    r=jax.jit(lambda:model.from_tables(dict(P,**{'Xsec-Wmin':4.}),tables(),CHANNELS,0,1e4,**OPTIONS))()
    assert r.value_status[0]==Status.PHYSICAL_ZERO and r.values[0]==0


def test_noncontained_rectangle_is_explicitly_unsupported():
    r=model.from_tables(P,tables(),CHANNELS,0,.1,**OPTIONS)
    assert r.value_status[0]==Status.UNSUPPORTED and np.isnan(r.values[0])


@pytest.mark.parametrize('wmin',[2.,4.])
@pytest.mark.parametrize('bad',[float('nan'),0.,-1.])
def test_invalid_boson_mass_precedes_empty_or_nonempty_bin(wmin,bad):
    p=dict(P,MassW=bad,**{'Xsec-Wmin':wmin})
    r=jax.jit(lambda:model.from_tables(p,tables(),CHANNELS,0,1e4,**OPTIONS))()
    assert r.value_status[0]==Status.INVALID_INPUT and np.isnan(r.values[0])
