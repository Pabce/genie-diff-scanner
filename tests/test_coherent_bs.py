"""Analytic response branches and active XML/domain contracts for non-FM BS."""
from pathlib import Path
import json
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import coherent_bs as m
from genie_diff_scanner.core.contracts import Status

@pytest.fixture
def profile():
    root=Path(__file__).resolve().parents[1]
    data=json.loads((root/'src/genie_diff_scanner/assets/coherent_bs_pion_inputs.json').read_text())
    fit=m.PionNucleonFit(**{k:jnp.asarray(v,dtype=jnp.float64) for k,v in data['fit'].items()})
    table=m.PionNucleusTable(**{k:jnp.asarray(v,dtype=jnp.float64) for k,v in data['nucleus_table'].items()})
    c=m.Constants(1.16639e-5,.938272081,.9389187473,.13957018,.1349766,5.067730716156395,2.568189461147501,1e-6)
    p={k:jnp.asarray(v,dtype=jnp.float64) for k,v in {'COH-Ma':1.,'COH-Ro':1.,'CabibboAngle':.23}.items()}
    return p,dict(mass_number=12,target_mass=11.174863,lepton_mass=.1056583745,current='CC',use_rs_pion_xsec=False,fit=fit,nucleus_table=table,constants=c)

@pytest.mark.parametrize('current',['CC','NC'])
def test_high_pion_momentum_has_exact_native_closed_form(profile,current):
    _,o=profile;c=o['constants'];fit=o['fit'];mpi=c.pion_mass if current=='CC' else c.neutral_pion_mass
    for energy in (3.,10.):
        p=np.sqrt(energy*energy-mpi*mpi)
        expected=np.asarray([.5*(20.1+21.64+(15.4+17.29)/np.sqrt(p)),.5*(2.38+3.4+(17.55+11.35)/p)])*c.millibarn
        actual=jnp.asarray(m.pion_nucleon_cross_sections(energy,current=current,fit=fit,constants=c))
        np.testing.assert_allclose(actual,expected,rtol=3e-15)
        derivative=jax.jacfwd(lambda e:jnp.asarray(m.pion_nucleon_cross_sections(e,current=current,fit=fit,constants=c)))(energy)
        expected_d=np.asarray([-.25*(15.4+17.29)*energy/p**2.5,-.5*(17.55+11.35)*energy/p**3])*c.millibarn
        np.testing.assert_allclose(derivative,expected_d,rtol=3e-15)


def test_low_carbon_response_ro_inactive_and_cc_cabibbo_live(profile):
    p,o=profile;fn=jax.jit(jax.value_and_grad(lambda pp:m.density(pp,1.,.02,.3,**o).value));value,gradient=fn(p)
    assert value>0 and gradient['COH-Ro']==0
    np.testing.assert_allclose(gradient['CabibboAngle'],-2*np.tan(float(p['CabibboAngle']))*value,rtol=2e-14)
    rs=jax.jit(jax.grad(lambda pp:m.density(pp,1.,.02,.3,**(o|{'use_rs_pion_xsec':True})).value))(p)
    assert rs['COH-Ro']!=0


def test_nc_cabibbo_inactive_and_zero_energy_gradient(profile):
    p,o=profile;nc=o|{'current':'NC','lepton_mass':0.}
    grad=jax.jit(jax.grad(lambda pp:m.density(pp,3.,.02,.3,**nc).value))(p)
    assert grad['CabibboAngle']==0
    result=m.density(p,0.,.02,.3,**o);assert result.value_status==Status.PHYSICAL_ZERO and result.value==0
    zero=jax.jit(jax.grad(lambda pp:m.density(pp,0.,.02,.3,**o).value))(p)
    assert all(float(x)==0 for x in zero.values())


def test_invalid_missing_and_raw_gradient_status(profile):
    p,o=profile
    invalid=m.density(p|{'COH-Ma':jnp.nan},0.,.02,.3,**o)
    assert invalid.value_status==Status.INVALID_INPUT and np.isnan(invalid.value)
    missing=m.density(p,1.,.02,.3,**(o|{'nucleus_table':None}))
    assert missing.value_status==Status.MISSING_ASSET
    ordinary=m.density(p,1.,.02,.3,**o)
    assert ordinary.value>0 and ordinary.gradient_status==Status.UNQUALIFIED
