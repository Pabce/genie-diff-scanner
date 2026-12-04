"""Source-defined historical held outgoing projections."""
import copy
import hashlib
import numpy as np
from genie_diff_scanner.core import Current,Interaction,Target,compile_model
from genie_diff_scanner.core.compiled import Numerics
from genie_diff_scanner.core.contracts import Status


def fixture(tmp_path):
    from genie_diff_scanner.core.free_ccqe import CONSTANTS
    path = tmp_path/'fermi.xml'
    path.write_text('<fermi_momentum_const><kf_table name="Default">'
        '<kf nucleus_pdgc="1000060120"><p>.22</p><n>.23</n></kf></kf_table></fermi_momentum_const>')
    verified = {'path':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    child = {'name':'genie::FGMBodekRitchie','config':'Default'}
    native_keys = {'MomentumMax':.2505,'RFG-MomentumCutOff':.25,'RFG-NucRemovalE@Pdg=1000060120':.02}
    bindings = {key:'BR.'+key for key in native_keys}
    data = {'schema_version':1,'integral':{'algorithm':child,'registry':{'FermiMomentumTable':'Default',
        'RFG-UseParametrization':False,**native_keys},'children':[],'bindings':bindings},
        'global':{'algorithm':child,'registry':{},'children':[],'bindings':{}},'fermi_table_default':'Default',
        'pauli_fermi_table':'Default','fermi_tables':{'Default':verified},'spectral_assets':{}}
    data['table_bindings'] = [
        {'coordinate':'default_neutron_kf','table':'Default','pdg':1000060120,'species':'n'},
        {'coordinate':'default_proton_kf','table':'Default','pdg':1000060120,'species':'p'}]
    parameters = {'CabibboAngle':.227,'QEL-CC-XSecScale':1.,'elastic::EL-Mv':.84,'elastic::Galster-Gen-p':5.6,
        'elastic::AnomMagnMoment-P':2.793,'elastic::AnomMagnMoment-N':-1.913,
        'axial::QEL-Ma':1.03,'axial::QEL-FA0':-1.267,'NUCL-R0':1.4,'default_neutron_kf':.23,'default_proton_kf':.22,'IntegralNuclearInfluenceCutoffEnergy':10.,
        **{bindings[key]:value for key,value in native_keys.items()}}
    constants = dict(zip(CONSTANTS,(.938272081,.939565413,.0005109989461,.1056583745,1.77686,
                                   .13957018,1.16639e-5,1e-4)))
    constants['hbarc'] = .1973269804
    selectors = {'NuclearSuppression':'table','form_factor_layout':'grouped',
        'IntegralAverageOverNucleonMomentum':True,'vertex_method':'uniform_volume',
        'XSec-Integrator':'genie::QELXSec/Default','FormFactorsAlg':'genie::LwlynSmithFFCC/Dipole',
        'ElasticFormFactorsModel':'genie::GalsterELFormFactorsModel/Default','isIsoscalarNucleon':True,
        'AxialFormFactorModel':'genie::DipoleAxialFormFactorModel/Default','UseElFFTransverseEnhancement':False}
    order = {'radius_order':2,'momentum_order':3,'direction_order':4,'q2_order':12}
    manifest = {'schema_version':1,'algorithm':'genie::LwlynSmithQELCCPXSec','configuration':'DipoleAndOldIntegrator',
        'reference_profile':'explicit legacy portable fixture','assets':[],'parameters':parameters,'selectors':selectors,
        'constants':constants,'medium':{'nucleus_mass':11.1748631,'remnant_mass':10.2540193},'nuclear_input':data,
        'coarse_rule':order,'fine_rule':{**order,'q2_order':24}}
    reaction = Interaction(14,Current.CC,Target(1000060120,12,6),'QEL',2112)
    options = {'interaction':reaction,'asset_root':tmp_path,'free_parameters':('axial::QEL-Ma',),
               'numerics':Numerics(order=12,relative_tolerance=4e-5,absolute_tolerance=1e-25)}
    return manifest,parameters,options


def test_historical_stationary_energy_pushforward_and_full_bin(tmp_path):
    manifest,p,options=fixture(tmp_path)
    mi=manifest['constants']['neutron_mass_GeV'];mf=manifest['constants']['proton_mass_GeV']
    base=[1.2,0.,0.,0.,mi,.6];q=.24;outgoing=1.2+(mi*mi-mf*mf-q)/(2*mi)
    density=compile_model(manifest,observable='legacy_qel_fixed_state_dSigma_dEprime',**options)
    old=compile_model(manifest,observable='legacy_qel_fixed_state_dSigma_dQ2',**options)
    np.testing.assert_allclose(density.evaluate(p,[base+[outgoing]]).total,
        2*mi*old.evaluate(p,[base+[q]]).total,rtol=3e-13)
    energy=compile_model(manifest,observable='legacy_qel_fixed_state_lepton_energy_bin',**options)
    held=copy.deepcopy(manifest);held['parameters']['IntegralNuclearInfluenceCutoffEnergy']=.01
    total=compile_model(held,observable='legacy_qel_nuclear_expectation',**options)
    np.testing.assert_allclose(energy.evaluate(p,[base+[0.,3.]]).total,
        total.evaluate(held['parameters'],[base]).total,rtol=3e-12)


def test_historical_moving_energy_products_and_two_fd_steps(tmp_path):
    manifest,p,options=fixture(tmp_path);name='axial::QEL-Ma'
    for suffix,coords in [('dSigma_dEprime',[.95]),('lepton_energy_angle_bin',[.4,1.05,-.6,.95])]:
        model=compile_model(manifest,observable='legacy_qel_fixed_state_'+suffix,**options)
        rows=[[1.2,.10,.03,-.08,.91,.6,*coords]]
        matrix=np.asarray(model.jacobian(p,rows));assert np.isfinite(matrix).all() and matrix[0,0]!=0.
        np.testing.assert_allclose(model.jvp(p,rows,[.3])[1],matrix@np.array([.3]),rtol=2e-11)
        np.testing.assert_allclose(model.vjp(p,rows,[.4])[1],np.array([.4])@matrix,rtol=2e-11)
        for step in [1e-5,3e-6]:
            low=model.evaluate({**p,name:p[name]-step},rows).total
            high=model.evaluate({**p,name:p[name]+step},rows).total
            np.testing.assert_allclose((high-low)/(2*step),matrix[:,0],rtol=3e-7)


def test_historical_held_projection_zero_invalid_and_delta(tmp_path):
    manifest,p,options=fixture(tmp_path);base=[1.2,.10,.03,-.08,.91,.6]
    energy=compile_model(manifest,observable='legacy_qel_fixed_state_lepton_energy_angle_bin',**options)
    for coords,status in [([.5,.5,-1.,1.],Status.PHYSICAL_ZERO),([.4,1.,.8,.8],Status.PHYSICAL_ZERO),
                          ([.8,.4,-1.,1.],Status.INVALID_INPUT),([.4,1.,-1.01,1.],Status.INVALID_INPUT)]:
        assert int(energy.evaluate(p,[base+coords]).value_status[0,0])==status
    density=compile_model(manifest,observable='legacy_qel_fixed_state_dSigma_dEprime',**options)
    assert int(density.evaluate(p,[base+[-1.]]).value_status[0,0])==Status.INVALID_INPUT
    # Structurally stationary total laboratory momentum gives a delta in Eprime.
    assert int(density.evaluate(p,[[1.2,0.,0.,-1.2,1.5,.6,.9]]).value_status[0,0])==Status.UNSUPPORTED
    below = density.evaluate(p, [[.01, 0., 0., -.01, .94, .6, .01]])
    assert below.value_status[0, 0] == Status.PHYSICAL_ZERO
    assert below.total[0] == 0.
