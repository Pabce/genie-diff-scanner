import json
from pathlib import Path

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.core import Current, Status, Target
from genie_diff_scanner.models import qel_strange_form_factors as ff, strange_pais as pais
from genie_diff_scanner.models.elastic_form_factors import elastic_parameter_keys, axial_parameter_keys

ROOT = Path(__file__).resolve().parents[1]
FLAT = json.loads((ROOT/'audit/full-port-execution-2026-10-31/qel-form-factors/qualified-v1/fixtures.json').read_text())['parameters']['LwlynSmithCC']
P = {'elastic': {k: FLAT[k] for k in elastic_parameter_keys('BBA07')},
     'axial': {k: FLAT[k] for k in axial_parameter_keys('Dipole')},
     'strange': {'SU3-D': .804, 'SU3-F': .463}}
ARGS = dict(target=Target(1000060120,12,6),hit_pdg=2212,probe_pdg=-14,
            current=Current.CC,hyperon_pdg=3122,hit_mass=.938272081,
            hyperon_mass=1.115683,lepton_mass=.1056583745,gf=1.1663787e-5)


def test_su3_channel_relations_and_initial_mass_pseudoscalar():
    # Sigma0 and Sigma− have the same vector/axial ratios at equal initial mass.
    q=jnp.array([.01,.2,1.])
    a=ff.form_factors(P,q,.939,hyperon_pdg=3112)
    b=ff.form_factors(P,q,.939,hyperon_pdg=3212)
    np.testing.assert_allclose(b,a/jnp.sqrt(2),rtol=3e-15)
    np.testing.assert_allclose(a[:,3]/a[:,2],2*.939**2/(.13957018**2+q),rtol=3e-15)
    bad={**P,'strange':{'SU3-D':.4,'SU3-F':-.4}}
    assert jnp.isnan(ff.form_factors(bad,.2,.939,hyperon_pdg=3122)).all()


def test_moving_threshold_species_and_native_unrestricted_q2():
    p={'CabibboAngle':.227,'form_factors':P}
    threshold=((ARGS['hyperon_mass']+ARGS['lepton_mass'])**2-ARGS['hit_mass']**2)/(2*ARGS['hit_mass'])
    assert pais.prediction(p,threshold,.2,**ARGS).value_status[0]==Status.PHYSICAL_ZERO
    full=pais.prediction(p,4.,.2,**ARGS)
    free=pais.prediction(p,4.,.2,**ARGS,assume_free_nucleon=True)
    assert full.value_status[0]==Status.OK
    np.testing.assert_allclose(full.values,6*free.values,rtol=1e-15)
    bare=pais.prediction(p,4.,.2,**{**ARGS,'target':Target(2212,1,1,'nucleon')})
    assert bare.value_status[0]==Status.PHYSICAL_ZERO
    wrong=pais.prediction(p,4.,.2,**{**ARGS,'hit_pdg':2112})
    assert wrong.value_status[0]==Status.PHYSICAL_ZERO
    assert pais.prediction(p,4.,-.1,**ARGS).value_status[0]==Status.UNSUPPORTED
    bad={**p,'CabibboAngle':jnp.nan}
    assert pais.prediction(bad,threshold/2,.2,**ARGS).value_status[0]==Status.INVALID_INPUT


def test_running_axial_requires_and_uses_energy_and_target():
    p={**P,'axial':{**P['axial'],'QEL-E0':.3}}
    with pytest.raises(ValueError,match='explicit'):
        ff.form_factors(p,.2,.939,hyperon_pdg=3122,axial_model='MArun')
    f=lambda energy:ff.form_factors(p,.2,.939,hyperon_pdg=3122,axial_model='MArun',energy=energy,target_a=12)[2]
    assert jax.grad(f)(2.)!=0
    h=lambda energy:ff.form_factors(p,.2,.939,hyperon_pdg=3122,axial_model='MArun',energy=energy,target_a=1)[2]
    assert jax.grad(h)(2.)==0


def test_live_su3_cabibbo_energy_and_q2_operators():
    def f(v):
        p={'CabibboAngle':v[0],'form_factors':{**P,'strange':{'SU3-D':v[1],'SU3-F':v[2]}}}
        return pais.prediction(p,v[3],v[4],**ARGS).values
    v=jnp.array([.227,.804,.463,4.,.2]);direction=jnp.arange(1.,6.)*.01
    y,jvp=jax.jvp(f,(v,),(direction,));_,pull=jax.vjp(f,v)
    np.testing.assert_allclose(jvp,jnp.dot(direction,pull(jnp.ones_like(y))[0])[None],rtol=3e-14)
    h=1e-4;fd=(f(v+h*direction)-f(v-h*direction))/(2*h)
    np.testing.assert_allclose(jvp,fd,rtol=2e-8)
