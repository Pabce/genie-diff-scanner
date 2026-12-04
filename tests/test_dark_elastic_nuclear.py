import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import dark_elastic_nuclear as model,nuclear_general as nuclear,dark_elastic
from genie_diff_scanner.core import Status
P=dict(zip(dark_elastic.KEYS,(.2,.7,1.3,.8,.4,1.2,.9,.3,.6,1.1,.99,.84,.938,.135,.548,2.793,-1.913,.84,-.43,-.09)))
T=nuclear.Target(40,18,True)

def call(**kw):
    args=dict(target=T,probe_pdg=2000010000,dark_mass=.1,mediator_mass=.3,hit_mass=.939565,local_branch=False,hbarc=.1973269804,table={T.pdg:(.24,.25)})
    args.update(kw);return model.prediction(P,2.,.02,**args)

def test_exact_row_and_closest_z_same_species_live_cell():
    table={1000060120:(.2,.21),1000080160:(.22,.23)}
    t=nuclear.Target(14,7,True)
    r=model.resolve(t,float('nan'),local_branch=False,hbarc=float('nan'),table=table)
    assert r.selected_table_key==1000060120 and r.fermi_momentum==.21
    slope=jax.grad(lambda k:model.resolve(t,0.,local_branch=False,hbarc=1.,table={1000060120:(.2,k),1000080160:(.22,.23)}).fermi_momentum)(.21)
    assert slope==1

def test_assume_free_bypasses_provider_and_count():
    result=call(assume_free_nucleon=True,table=None)
    free=dark_elastic.free_prediction(P,2.,.02,hit_pdg=2112,probe_pdg=2000010000,dark_mass=.1,mediator_mass=.3,hit_mass=.939565)
    np.testing.assert_array_equal(result.values,free.values)

def test_local_branch_consumes_radius_but_ignores_table():
    r=model.resolve(T,1.,local_branch=True,hbarc=.1973269804,table=None)
    np.testing.assert_allclose(r.fermi_momentum,nuclear.local_fermi_momentum(1.,T),rtol=2e-15)
    assert r.selected_table_key==0 and r.valid
    assert jax.grad(lambda radius:model.resolve(T,radius,local_branch=True,hbarc=.1973269804).fermi_momentum)(1.)<0

def test_missing_invalid_and_deuterium_are_explicit():
    with pytest.raises(ValueError,match='Default Fermi'):call(table=None)
    assert call(table={T.pdg:(.24,float('nan'))}).value_status[0]==Status.INVALID_INPUT
    with pytest.raises(NotImplementedError,match='Deuterium'):call(target=nuclear.Target(2,1))


def test_interior_zero_amplitude_does_not_bypass_invalid_provider():
    pars={**P,'ZpCoupling':0.}
    result=model.prediction(pars,2.,.02,target=T,probe_pdg=2000010000,dark_mass=.1,mediator_mass=.3,hit_mass=.939565,local_branch=False,hbarc=.1973269804,table={T.pdg:(.24,float('nan'))})
    assert result.value_status[0]==Status.INVALID_INPUT and np.isnan(result.values[0])


def test_suppression_join_preserves_undefined_derivative_status():
    kf=.25;mass=.939565;momentum=2*kf
    q2=2*mass*(np.sqrt(mass*mass+momentum*momentum)-mass)
    result=model.prediction(P,2.,q2,target=T,probe_pdg=2000010000,dark_mass=.1,mediator_mass=.3,hit_mass=mass,local_branch=False,hbarc=.1973269804,table={T.pdg:(kf,kf)})
    assert result.gradient_status[0]==Status.UNDEFINED_DERIVATIVE
