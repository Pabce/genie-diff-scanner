"""Finite-target-mass point domains and analytic active-control checks."""
from pathlib import Path
import json
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import coherent_bs_fm as m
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

def test_carbon_radius_inactive_cc_cabibbo_live(profile):
    p,o=profile;value,grad=jax.jit(jax.value_and_grad(lambda pp:m.density(pp,1.,.02,.3,.05,**o).value))(p)
    assert value>0 and grad['COH-Ro']==0
    np.testing.assert_allclose(grad['CabibboAngle'],-2*np.tan(float(p['CabibboAngle']))*value,rtol=2e-14)
    rs=jax.jit(jax.grad(lambda pp:m.density(pp,1.,.02,.3,.05,**(o|{'use_rs_pion_xsec':True})).value))(p)
    assert rs['COH-Ro']!=0

def test_nc_cabibbo_inactive_and_zero_energy(profile):
    p,o=profile;nc=o|{'current':'NC','lepton_mass':0.}
    grad=jax.jit(jax.grad(lambda pp:m.density(pp,3.,.1,.4,.05,**nc).value))(p)
    assert grad['CabibboAngle']==0
    value,zero=jax.jit(jax.value_and_grad(lambda pp:m.density(pp,0.,.1,.4,.05,**nc).value))(p)
    assert value==0 and all(float(v)==0 for v in zero.values())

def test_missing_invalid_and_explicit_t_support(profile):
    p,o=profile
    assert m.density(p,1.,.02,.3,.05,**(o|{'nucleus_table':None})).value_status==Status.MISSING_ASSET
    for t in (-1.,jnp.nan):
        r=m.density(p,0.,.02,.3,t,**o);assert r.value_status==Status.INVALID_INPUT and np.isnan(r.value)
    outside=m.density(p,3.,.1,.4,1e-8,**o);assert outside.value==0 and outside.value_status==Status.PHYSICAL_ZERO
    degenerate=m.density(p,3.,.1,.4,0.,**o);assert np.isnan(degenerate.value) and degenerate.value_status==Status.UNQUALIFIED
    ordinary=m.density(p,3.,.1,.4,.05,**o);assert ordinary.value>0 and ordinary.gradient_status==Status.UNQUALIFIED and np.isnan(ordinary.numerical_error)
