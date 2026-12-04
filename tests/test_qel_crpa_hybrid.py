import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import pytest
from genie_diff_scanner.models import qel_crpa_hybrid as m
from genie_diff_scanner.models.nuclear_general import Target
from genie_diff_scanner.assets.tensors import Tensor
from genie_diff_scanner.core.contracts import Status


def tensor(value):return Tensor(jnp.array([0.,2.]),jnp.array([0.,2.]),jnp.full((2,2,5),float(value)))
def parameters(profile):
 p={'CKM-Vud':.97,'QEL-CC-XSecScale':1.,m.susa.removal_key(profile.target.a):.02,m.susa.removal_key(profile.reference.a):.02,'q-Blend-ref':.6,'q-Blend-del':.1,'q0-Blend-Start':.05,'q0-Blend-End':.2}
 if profile.target.pdg!=profile.reference.pdg:p|={m.susa.kf_key(profile.table_name,profile.kf_reference_pdg):.2,m.susa.kf_key(profile.table_name,profile.kf_target_pdg):.25}
 if profile.qvalue_shifter:p['QvalueShiftDefault']=.1
 return {k:p[k] for k in m.parameter_keys(profile,p)}

def test_reference_mapping_keeps_exact_argon_exception():
 assert m.reference_target(Target(13,6)).pdg==1000060120
 assert m.reference_target(Target(16,8)).pdg==1000080160
 assert m.reference_target(Target(40,18)).pdg==1000180400
 assert m.reference_target(Target(40,20)).pdg==1000080160
 assert m.reference_target(Target(208,82)).pdg==1000080160


def test_per_atom_species_before_kf_scaling():
 p=m.Profile(Target(40,20),14,2112,'CRPA',kf_target_pdg=1000200400,kf_reference_pdg=1000080160)
 assert m.per_atom_scale(p,parameters(p))==pytest.approx(20/8*.2/.25)
 assert m.per_atom_scale(m.Profile(Target(40,18),14,2112,'CRPA'),parameters(m.Profile(Target(40,18),14,2112,'CRPA')))==1.
 assert m.per_atom_scale(m.Profile(Target(40,18),-14,2212,'CRPA'),parameters(m.Profile(Target(40,18),-14,2212,'CRPA')))==1.


def test_unshifted_q0_selects_bank_and_missing_is_explicit(monkeypatch):
 monkeypatch.setattr(m,'rosenbluth_contraction',lambda t,*a,**k:t.values[0,0,0])
 p=m.Profile(Target(12,6),14,2112,'CRPA');pars=parameters(p);bank=m.Tensors(tensor(1),tensor(2),tensor(3))
 def evaluate(q0,bank=bank):return m.differential(bank,p,pars,1.,1.-q0-.105,.8,incident_mass=0.,final_mass=.105)
 for q0,want in ((.059,1.),(.061,2.),(.149,2.),(.151,3.)):
  r=jax.jit(evaluate)(q0);assert float(r.total)==want;assert r.values.shape==(1,);assert int(r.gradient_status[0])==Status.UNQUALIFIED
 missing=m.Tensors(tensor(1),tensor(2),None)
 assert float(evaluate(.059,missing).total)==1
 assert int(evaluate(.151,missing).value_status[0])==Status.MISSING_ASSET


def test_blending_uses_live_unshifted_coordinates_and_selected_controls():
 linear=m.Profile(Target(12,6),14,2112,'CRPASuSAv2Hybrid',blend_mode=1)
 p=parameters(linear)
 assert set(p)&{'q-Blend-ref','q-Blend-del'}==set()
 assert float(m.blend_fraction(linear,p,.125,.8))==pytest.approx(.5)
 assert float(jax.grad(lambda start:m.blend_fraction(linear,p|{'q0-Blend-Start':start},.125,.8))(.05))==pytest.approx(-10/3)
 expo=m.Profile(Target(12,6),14,2112,'CRPASuSAv2Hybrid',blend_mode=2)
 assert float(m.blend_fraction(expo,parameters(expo),.125,.6))==pytest.approx(.5)
 assert float(jax.grad(lambda reference:m.blend_fraction(expo,parameters(expo)|{'q-Blend-ref':reference},.125,.6))(.6))==pytest.approx(-jnp.pi/(8*.1))


def test_invalid_parameter_not_masked_by_empty_support_or_missing_asset():
 p=m.Profile(Target(12,6),14,2112,'CRPA');pars=parameters(p)|{'CKM-Vud':jnp.nan}
 r=m.differential(m.Tensors(),p,pars,1.,2.,.8,incident_mass=0.,final_mass=.105)
 assert int(r.value_status[0])==Status.INVALID_INPUT and jnp.isnan(r.total)


def test_signed_argon_and_microscopic_asset_identities():
 p=m.Profile(Target(40,18),-14,2212,'CRPAPWSuSAv2Hybrid')
 assert m.tensor_keys(p)==('QE_CRPAPW_anu_Low@Pdg=1000180400','QE_CRPAPW_anu_Medium@Pdg=1000180400','QE_CRPAPW_anu_High@Pdg=1000180400','QE_SuSABlend_anu@Pdg=1000180400')
 with pytest.raises(NotImplementedError):m.Profile(Target(12,6),11,2212,'CRPA')


def test_negative_blend_width_is_live_zero_width_explicitly_unsupported(monkeypatch):
 monkeypatch.setattr(m,'rosenbluth_contraction',lambda t,*a,**k:t.values[0,0,0])
 p=m.Profile(Target(12,6),14,2112,'CRPASuSAv2Hybrid');pars=parameters(p)|{'q-Blend-del':-.1};bank=m.Tensors(tensor(1),tensor(2),tensor(3),tensor(10))
 r=m.differential(bank,p,pars,1.,.7,.8,incident_mass=0.,final_mass=.105)
 assert int(r.value_status[0])==Status.OK and jnp.isfinite(r.total)
 r=m.differential(bank,p,pars|{'q-Blend-del':0.},1.,.7,.8,incident_mass=0.,final_mass=.105)
 assert int(r.value_status[0])==Status.UNSUPPORTED


def test_compiled_microscopic_shared_proton_cell_is_inactive(monkeypatch):
    from genie_diff_scanner.core import Current, Interaction, Target as CoreTarget, compile_model
    from genie_diff_scanner.core import microscopic_qe

    ion, reference = 1000080170, 1000080160
    profile = m.Profile(Target(17,8),14,2112,'CRPA',kf_target_pdg=reference,
                        kf_reference_pdg=reference,blend_mode=0)
    cell = m.susa.kf_key('SuSA',reference)
    values = parameters(profile)
    bank = m.Tensors(tensor(1),tensor(2),tensor(3))
    monkeypatch.setattr(microscopic_qe,'_load',lambda spec,profile,asset_root:bank)
    spec = {'schema_version':1,'algorithm':'genie::SuSAv2QELPXSec','configuration':'CRPA',
        'reference_profile':'O17 with an O16 target/reference table-cell tie','parameters':values,'assets':[],
        'selectors':{'Model-Config':m.CONFIGS['CRPA'],'Blend-Mode':0,'FermiMomentumTable':'SuSA',
                     'QvalueShifterAlg':None},
        'constants':{'final_mass':.1056583745,'alpha':1/137.03599976,'fermi_constant':1.16639e-5},
        'profile':{'target_pdg':ion,'reference_pdg':reference,'kf_target_pdg':reference,
                   'kf_reference_pdg':reference,'reference_q_value':None}}
    reaction = Interaction(14,Current.CC,CoreTarget(ion,17,8),'QEL',2112)
    observable = 'd2Sigma_dTl_dcostheta'
    model = compile_model(spec,interaction=reaction,observable=observable)
    assert cell in model.parameter_names
    assert cell in model.inactive_parameters and cell not in model.free_parameters
    with pytest.raises(ValueError,match='active continuous'):
        compile_model(spec,interaction=reaction,observable=observable,free_parameters=(cell,))
    for kf in (.18,.28):
        assert m.per_atom_scale(profile,{**values,cell:kf}) == 9/8
