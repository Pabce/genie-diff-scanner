import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import dark_neutrino as model
from genie_diff_scanner.core import Target,Status
P={'Dark-KineticMixing':1.66e-4,'Dark-Alpha':.25,'Dark-NeutrinoMass':.42,'Dark-MediatorMass':.03,'Dark-Mixings2':jnp.asarray([1e-4,9e-4,2e-4,.7])}
OPTS=dict(target=Target(1000060120,12,6),target_mass=11.174862,pdg_dark_mass=.42,probe_pdg=14,force_unitarity=True,alpha_em=1/137.035999,fm_unit=5.0677307)


def test_signed_probe_scaling_and_mixing_consumers():
    fn=lambda p:model.prediction(p,2.,1.99,**OPTS).values[0]
    v=fn(P);assert float(v)>0
    np.testing.assert_array_equal(v,model.prediction(P,2.,1.99,**(OPTS|{'probe_pdg':-14})).values[0])
    np.testing.assert_allclose(fn(P|{'Dark-KineticMixing':2*P['Dark-KineticMixing']}),4*v,rtol=2e-15)
    np.testing.assert_allclose(fn(P|{'Dark-Alpha':2*P['Dark-Alpha']}),2*v,rtol=2e-15)
    jac=jax.jacfwd(fn)(P);assert float(jac['Dark-Mixings2'][3])==0
    jac2=jax.jacfwd(lambda p:model.prediction(p,2.,1.99,**(OPTS|{'force_unitarity':False})).values[0])(P)
    assert float(jac2['Dark-Mixings2'][3])>0
    assert float(jac2['Dark-Mixings2'][0])==0 and float(jac2['Dark-Mixings2'][2])==0


def test_native_zero_unsupported_and_signed_diagnostics():
    r=model.prediction(P,.42,.42,**OPTS);assert int(r.value_status[0])==Status.PHYSICAL_ZERO and float(r.values[0])==0
    bad=P|{'Dark-Alpha':-.25};r=model.prediction(bad,2.,1.99,**OPTS);assert int(r.value_status[0])==Status.UNQUALIFIED and float(r.values[0])<0
    zero_mass=P|{'Dark-NeutrinoMass':0.};r=model.prediction(zero_mass,2.,2.,**(OPTS|{'pdg_dark_mass':0.}));assert int(r.value_status[0])==Status.UNSUPPORTED
    r=model.prediction(P,2.,1.99,**(OPTS|{'target':Target(1000020040,4,2)}));assert int(r.value_status[0])==Status.UNSUPPORTED
    with pytest.raises(ValueError):model.prediction(P|{'Dark-Mixings2':jnp.ones(3)},2.,1.99,**OPTS)


def test_live_native_energy_bounds_and_cap():
    lo,hi=model.outgoing_energy_bounds(2.,target_mass=11.174862,integrator_mass=.42)
    assert .42<float(lo)<float(hi)<2
    np.testing.assert_allclose(2*11.174862*(2-float(lo)),1.,rtol=1e-13)
    # The upper endpoint lies at cos(theta)=+1 in two-body kinematics.
    left=hi*(11.174862+2)-2*11.174862-.5*.42**2
    right=2*jnp.sqrt(hi*hi-.42**2)
    np.testing.assert_allclose(left,right,rtol=2e-12)
    derivative=jax.jit(jax.grad(lambda e:model.outgoing_energy_bounds(e,target_mass=11.174862,integrator_mass=.42)[0]))(2.)
    np.testing.assert_allclose(derivative,1.,rtol=2e-14)
