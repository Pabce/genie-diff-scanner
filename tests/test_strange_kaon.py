import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
import pytest
from genie_diff_scanner.models import strange_kaon as model
from genie_diff_scanner.core import Target
C=model.Constants(1.16639e-5,.939565413,.938272081,.493677,.497611,1.197449,1.192642,1.115683,.547862,.134977,.13957)

def setup(reaction='NN',**kw):
    args=dict(energy=2.,lepton_kinetic=.7,kaon_kinetic=.2,costheta=.9,reaction=reaction,hit_mass=C.neutron_mass,lepton_mass=.105658,constants=C);args.update(kw)
    return model.geometry(**args)

def test_recoil_energy_and_momentum_close_at_interior_state():
    c,threshold,early,feasible=setup();assert not early and feasible
    recoil_energy=c['aq0']+c['am']-c['Ekaon']
    recoil_p2=c['aqvec']**2+c['pkvec']**2-2*c['aqvec']*c['pkvec']*c['angkq']
    np.testing.assert_allclose(recoil_energy**2-recoil_p2,C.neutron_mass**2,rtol=2e-14)

def test_np_threshold_and_event_mass_are_distinct_consumers():
    c,threshold,_,_=setup('NP');assert c['am']==C.neutron_mass
    np.testing.assert_allclose(threshold,((C.proton_mass+.105658+C.kaon_neutral_mass)**2-C.neutron_mass**2)/(2*C.neutron_mass),rtol=2e-14)
    c,_,_,_=setup('PP',hit_mass=C.proton_mass);assert c['am']==C.proton_mass

def test_energy_veto_and_zero_kaon_momentum_remain_distinct():
    _,_,early,feasible=setup(kaon_kinetic=2.);assert early and not feasible
    c,_,early,feasible=setup(kaon_kinetic=0.);assert not early and not feasible and c['pkvec']==0

def test_explicit_xml_and_reaction_schema():
    with pytest.raises(ValueError,match='reaction'):setup('bad')
    with pytest.raises(ValueError,match='six owning'):
        model.prediction({},2.,.7,.2,.9,.5,reaction='NN',target=Target(1000060120,12,6),probe_pdg=14,hit_mass=C.neutron_mass,lepton_mass=.105658,constants=C)


def test_rounded_positive_kinetic_endpoint_keeps_native_nonfinite_status():
    from genie_diff_scanner.core import Status
    p={'CKM-Vus':.225,'PionDecayConstant':.093,'SU3-D':.8,'SU3-F':.46,'AnomMagnMoment-P':2.793,'AnomMagnMoment-N':-1.913}
    c,_,early,feasible=setup(lepton_kinetic=1e-20)
    assert c['alepvec']==0 and not early and not feasible
    # The inactive matrix branch is not compiled/evaluated for this status test.
    with jax.disable_jit():
        r=model.prediction(p,2.,1e-20,.2,.9,.5,reaction='NN',target=Target(1000060120,12,6),probe_pdg=14,hit_mass=C.neutron_mass,lepton_mass=.105658,constants=C)
    assert r.value_status[0]==Status.UNQUALIFIED and np.isnan(r.values[0])
