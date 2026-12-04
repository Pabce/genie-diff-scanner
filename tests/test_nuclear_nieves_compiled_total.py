from pathlib import Path
import json

import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.core.compiled import compile_model
from genie_diff_scanner.core.contracts import Current, Interaction, Status, Target
from genie_diff_scanner.models import free_weak


def test_common_nieves_free_owning_rate_and_lab_bin():
    fixture=Path(__file__).resolve().parents[1]/(
        'audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/'
        'nieves-owning-native-v2/native.jsonl')
    if not fixture.is_file():
        pytest.skip('Linked free-owning fixture not staged')
    native,*rows=map(json.loads,fixture.read_text().splitlines())
    row=rows[0]
    keys=free_weak.cc_parameter_keys()
    p={k:v['value'] for folder in ('model_registry','elastic_registry','axial_registry')
       for k,v in native[folder].items() if k in keys}
    spec=dict(schema_version=1,algorithm='genie::NievesQELCCPXSec',configuration='DipoleNoRPA',
      reference_profile='native-free-owning-split-angle',parameters=p,assets=[],
      selectors={'XSec-Integrator':'genie::NewQELXSec/Default','axial_model':'Dipole',
        'IntegralNucleonBindingMode':'OnShell','DoPauliBlocking':True,'AverageOverNucleons':True,
        'RPA':False,'Coulomb':False,'PrintDebugData':False,'LindhardLocal':False,
        'PauliLocal':True,'VertexMethod':'density','RmaxMode':'VertexGenerator'},
      constants={'alpha':1/137.03599976,'hbarc':.1973269804,
        **{k:native[k] for k in ('gf','pion_mass','q2_min')},
        **{k:row[k] for k in ('initial_mass','final_mass','lepton_mass')}},
      state=dict(momentum=[0.,0.,0.],removal=0.,nucleus_mass=row['nucleus_mass'],
        remnant_mass=0.,isobar_mass=0.,kf_initial=0.,kf_final=0.,pauli_kf=0.,radius=0.),
      control_keys={k:None for k in ('vertex_r0','coulomb_r0','coulomb_scale','influence_cutoff','qvalue_shift')},
      rules={'coarse':dict(cosine=32,azimuth=4,cosine_scan=16),
             'fine':dict(cosine=64,azimuth=4,cosine_scan=32)})
    interaction=Interaction(14,Current.CC,Target(2112,1,0,'nucleon'),'QEL',2112)
    rate='QEL-CC-XSecScale'
    model=compile_model(spec,interaction=interaction,observable='nieves_owning_total',
                        free_parameters=(rate,))
    x=jnp.array([[row['energy']]])
    value=model.evaluate(p,x)
    np.testing.assert_allclose(value.values[0],[row['matched_fine']],rtol=5e-9)
    assert value.value_status[0,0] == Status.OK
    assert value.gradient_status[0,0] == Status.OK
    jac=model.jacobian(p,x)
    np.testing.assert_allclose(jac,[[row['matched_fine']/p[rate]]],rtol=5e-9)
    _,jvp=model.jvp(p,x,jnp.asarray([.4]))
    _,vjp=model.vjp(p,x,jnp.asarray([-.3]))
    np.testing.assert_allclose(jvp,.4*jac[:,0],rtol=2e-12)
    np.testing.assert_allclose(vjp,-.3*jac[0],rtol=2e-12)
    cut=compile_model(spec,interaction=interaction,observable='nieves_owning_lepton_bin')
    selected=cut.evaluate(p,jnp.array([[row['energy'],0.,row['energy']+1.,-1.,1.]]))
    np.testing.assert_allclose(selected.values,value.values,rtol=1e-12)


def test_common_nieves_owning_binds_native_br_and_independent_pauli_source():
    from hashlib import sha256
    from genie_diff_scanner.core.nuclear_input import resolve_nuclear
    from genie_diff_scanner.models import nuclear_general as nuclear

    root=Path(__file__).resolve().parents[1]
    fixture=root/'audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/nieves-owning-native-v2/native.jsonl'
    asset=root.parent/'genie-dev/config/FermiMomentumTables.xml'
    if not fixture.is_file() or not asset.is_file():
        pytest.skip('Native stationary fixture or Fermi table not staged')
    native,*rows=map(json.loads,fixture.read_text().splitlines())
    row=rows[2]
    keys=free_weak.cc_parameter_keys()
    p={k:v['value'] for folder in ('model_registry','elastic_registry','axial_registry')
       for k,v in native[folder].items() if k in keys}
    registry={k:v['value'] for k,v in native['nuclear_registry'].items()}
    bindings={'MomentumMax':'BR-MomentumMax','RFG-MomentumCutOff':'BR-MomentumCutOff',
              'RFG-NucRemovalE@Pdg=1000060120':'BR-C12-Removal'}
    fermi='SuSA'
    model_graph=dict(schema_version=1,fermi_table_default=fermi,pauli_fermi_table=fermi,
        fermi_tables={fermi:{'path':asset.name,'sha256':sha256(asset.read_bytes()).hexdigest()}},
        spectral_assets={},integral=dict(algorithm={'name':'genie::FGMBodekRitchie','config':'Default'},
            registry=registry,children=[],bindings=bindings),
        **{'global':dict(algorithm={'name':'genie::LocalFGM','config':'Default'},registry={},
                        children=[],bindings={})})
    target=nuclear.Target(12,6,True)
    sources=resolve_nuclear(model_graph,target=target,base_dir=asset.parent)
    p.update(sources.parameter_defaults)
    tables=[]
    for species,value in zip(('p','n'),sources.table[target.pdg]):
        key='kf-'+species
        p[key]=value
        tables.append(dict(table=fermi,pdg=target.pdg,species=species,coordinate=key))
    model_graph['table_bindings']=tables
    p['cutoff']=.5
    p['R0']=1.4
    spec=dict(schema_version=1,algorithm='genie::NievesQELCCPXSec',configuration='DipoleNoRPA',
        reference_profile='native-BR-origin-stationary',parameters=p,assets=[],
        nuclear_inputs=model_graph,
        selectors={'XSec-Integrator':'genie::NewQELXSec/Default','axial_model':'Dipole',
          'IntegralNucleonBindingMode':'UseNuclearModel','DoPauliBlocking':True,'AverageOverNucleons':True,
          'RPA':False,'Coulomb':False,'PrintDebugData':False,'LindhardLocal':False,
          'LindhardFermiMomentumTable':fermi,'PauliLocal':True,'VertexMethod':'density','RmaxMode':'VertexGenerator'},
        constants={'alpha':1/137.03599976,'hbarc':.1973269804,
            **{k:native[k] for k in ('gf','pion_mass','q2_min')},
            **{k:row[k] for k in ('initial_mass','final_mass','lepton_mass')}},
        state=dict(momentum=[0.,0.,0.],removal=0.,nucleus_mass=row['nucleus_mass'],
            remnant_mass=0.,isobar_mass=0.,kf_initial=0.,kf_final=0.,pauli_kf=0.,radius=0.),
        control_keys=dict(vertex_r0='R0',coulomb_r0=None,coulomb_scale=None,
                          influence_cutoff='cutoff',qvalue_shift=None),
        rules={'coarse':dict(cosine=32,azimuth=4,cosine_scan=16,momentum=2),
               'fine':dict(cosine=64,azimuth=4,cosine_scan=32,momentum=2)})
    interaction=Interaction(14,Current.CC,Target(target.pdg,12,6),'QEL',2112)
    runtime=compile_model(spec,interaction=interaction,observable='nieves_owning_total',
                          asset_root=asset.parent)
    prediction=runtime.evaluate(p,jnp.asarray([[8.]]))
    assert prediction.value_status[0,0]==Status.OK
    assert prediction.gradient_status[0,0]==Status.UNQUALIFIED
    np.testing.assert_allclose(prediction.values[0],[row['matched_fine']],rtol=2e-11)

    from dataclasses import replace
    zero_controls = replace(runtime, free_parameters=('cutoff','R0'))
    energy = jnp.asarray([[8.]])
    np.testing.assert_array_equal(zero_controls.jacobian(p,energy),[[0.,0.]])
    cutoff_parameters = dict(p,cutoff=8.)
    raw = zero_controls.prediction_kernel(cutoff_parameters,energy)
    assert raw.gradient_status[0,0] == Status.UNDEFINED_DERIVATIVE
    at_cutoff = zero_controls.evaluate(cutoff_parameters,energy)
    if at_cutoff.value_status[0,0] > Status.PHYSICAL_ZERO:
        assert at_cutoff.gradient_status[0,0] == at_cutoff.value_status[0,0]
    else:
        assert at_cutoff.gradient_status[0,0] == Status.UNDEFINED_DERIVATIVE


def test_checked_held_nieves_qvalue_jvp_and_vjp_match_native_steps():
    from hashlib import sha256
    from itertools import islice

    from genie_diff_scanner.core.compiled import Numerics
    from genie_diff_scanner.core.nuclear_input import resolve_nuclear
    from genie_diff_scanner.models import nuclear_general, nuclear_qel_com

    root = Path(__file__).resolve().parents[1]
    audit = root/'audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves'
    fixture = audit/'nieves-moving-total-resolved-v1/order-16/native.jsonl'
    stencil = audit/'nieves-moving-total-native-fd-v1/summary.json'
    asset = root.parent/'genie-dev/config/FermiMomentumTables.xml'
    if any(not path.is_file() for path in (fixture, stencil, asset)):
        pytest.skip('Linked held-state finite-difference evidence or Fermi table unavailable')
    with fixture.open() as stream:
        meta, row = map(json.loads, islice(stream, 2))
    nucleus = nuclear_general.Target(row['a'], row['z'], row['probe'] > 0)
    keys = free_weak.cc_parameter_keys()
    p = {key: item['value'] for group in ('registry','elastic_registry','axial_registry')
         for key, item in meta[group].items() if key in keys}
    table_names = ('Default','SuSA')
    selection = {
        'schema_version': 1,
        'fermi_table_default': 'Default',
        'pauli_fermi_table': 'Default',
        'fermi_tables': {name: {'path': asset.name,'sha256': sha256(asset.read_bytes()).hexdigest()}
                         for name in table_names},
        'spectral_assets': {},
        'integral': {
            'algorithm': {'name': 'genie::FGMBodekRitchie','config': 'Default'},
            'registry': {key:item['value'] for key, item in meta['nuclear_registry'].items()},
            'children': [],
            'bindings': {'MomentumMax': 'BR-pmax','RFG-MomentumCutOff': 'BR-cutoff',
                         f'RFG-NucRemovalE@Pdg={nucleus.pdg}': 'BR-removal'},
        },
        'global': {'algorithm': {'name': 'genie::LocalFGM','config': 'Default'},
                   'registry': {},'children': [],'bindings': {}},
        'table_bindings': [{'coordinate': f'KF-{species}', 'table': 'Default',
                            'pdg': nucleus.pdg, 'species': species} for species in ('p','n')],
    }
    resolved = resolve_nuclear(selection, target=nucleus, base_dir=asset.parent)
    p.update(resolved.parameter_defaults)
    shift = 'QvalueShiftDefault'
    p[shift] = row['selected_shift']
    state = {key:row['removal_input' if key == 'removal' else key]
             for key in nuclear_qel_com.State._fields}
    state['radius'] = row['radius']
    spec = dict(
        schema_version=1, algorithm='genie::NievesQELCCPXSec', configuration='DipoleNoRPA',
        reference_profile='linked-Ar40-held-QvalueShift', parameters=p, assets=[],
        nuclear_inputs=selection, state=state,
        selectors={'XSec-Integrator': 'genie::NewQELXSec/Default','axial_model': 'Dipole',
                   'IntegralNucleonBindingMode': row['binding_mode'],'DoPauliBlocking': True,
                   'AverageOverNucleons': False,'RPA': False,'Coulomb': False,
                   'PrintDebugData': False,'LindhardLocal': False,'PauliLocal': True,
                   'LindhardFermiMomentumTable': 'Default','VertexMethod': 'density',
                   'RmaxMode': 'VertexGenerator'},
        constants={**{key:meta[key] for key in ('alpha','gf','pion_mass','q2_min')},
                   'hbarc':meta['pauli_hbarc'],'initial_mass':meta['masses']['2112'],
                   'final_mass':meta['masses']['2212'],'lepton_mass':meta['masses']['13']},
        control_keys=dict(vertex_r0=None,coulomb_r0=None,coulomb_scale=None,
                          influence_cutoff=None,qvalue_shift=shift),
        rules={'coarse':dict(cosine=48,azimuth=24,cosine_scan=24),
               'fine':dict(cosine=64,azimuth=32,cosine_scan=32)},
    )
    interaction = Interaction(row['probe'],Current.CC,Target(nucleus.pdg,nucleus.a,nucleus.z),
                              'QEL',2112)
    model = compile_model(spec, interaction=interaction, observable='nieves_owning_total',
                          free_parameters=(shift,), asset_root=asset.parent,
                          numerics=Numerics(relative_tolerance=3e-6))
    points = jnp.asarray([[row['energy']]])
    result = model.evaluate(p, points)
    assert result.gradient_status[0,0] == Status.OK
    jacobian = model.jacobian(p, points)
    native_steps = [check['derivative'] for check in json.loads(stencil.read_text())['checks']
                    if check['key'] == shift]
    assert len(native_steps) == 2
    np.testing.assert_allclose(native_steps, jacobian[0,0], rtol=2e-7)
    _, tangent = model.jvp(p, points, jnp.asarray([.4]))
    _, cotangent = model.vjp(p, points, jnp.asarray([-.3]))
    np.testing.assert_allclose(tangent[0]/.4, native_steps, rtol=2e-7)
    np.testing.assert_allclose(cotangent[0]/-.3, native_steps, rtol=2e-7)
    at_boundary = model.evaluate(dict(p, **{shift:-1.}), points)
    assert at_boundary.gradient_status[0,0] == Status.UNDEFINED_DERIVATIVE


def test_grouped_bba03_nieves_total_splits_live_effective_transfer_cut():
    from genie_diff_scanner.models import nuclear_nieves_provider, nuclear_nieves_total, nuclear_qel_com
    from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
    from test_elastic_form_factors import params

    elastic = dict(params('elastic','BBA03'),**{'BBA03-Q2Max':.37})
    axial = params('axial','Dipole')
    rate = {'CabibboAngle':.22778,'QEL-CC-XSecScale':1.}
    p = {**rate,**{f'elastic::{key}':value for key,value in elastic.items()},
                **{f'axial::{key}':value for key,value in axial.items()}}
    energy = 1.
    initial,final = free_weak.NEUTRON_MASS,free_weak.PROTON_MASS
    lepton = free_weak.LEPTON_MASSES[14]
    fixed = dict(momentum=[0.,0.,0.],removal=0.,nucleus_mass=initial,
                 remnant_mass=0.,isobar_mass=0.,kf_initial=0.,kf_final=0.,pauli_kf=0.)
    manifest = dict(
        schema_version=1,algorithm='genie::NievesQELCCPXSec',configuration='DipoleNoRPA',
        reference_profile='grouped physical tensor with BBA03 transfer switch',parameters=p,assets=[],
        selectors={'XSec-Integrator':'genie::NewQELXSec/Default',
                   'IntegralNucleonBindingMode':'OnShell','DoPauliBlocking':False,
                   'AverageOverNucleons':True,'RPA':False,'Coulomb':False,
                   'PrintDebugData':False,'LindhardLocal':False,'PauliLocal':False,
                   'VertexMethod':'density','RmaxMode':'VertexGenerator'},
        form_factor_inputs={'FormFactorsAlg':'genie::LwlynSmithFFCC/Dipole',
            'ElasticFormFactorsModel':'genie::BBA03ELFormFactorsModel/Default',
            'AxialFormFactorModel':'genie::DipoleAxialFormFactorModel/Default',
            'UseElFFTransverseEnhancement':False},
        constants={'alpha':1/137.03599976,'hbarc':.1973269804,'gf':free_weak.FERMI_CONSTANT,
                   'pion_mass':free_weak.CHARGED_PION_MASS,'q2_min':free_weak.NATIVE_Q2_MIN,
                   'initial_mass':initial,'final_mass':final,'lepton_mass':lepton},
        state={**fixed,'radius':0.},
        control_keys={key:None for key in ('vertex_r0','coulomb_r0','coulomb_scale',
                                         'influence_cutoff','qvalue_shift')},
        rules={'coarse':dict(cosine=24,azimuth=4,cosine_scan=16),
               'fine':dict(cosine=48,azimuth=6,cosine_scan=32)},
    )
    interaction = Interaction(14,Current.CC,Target(2112,1,0,'nucleon'),'QEL',2112)
    compiled = compile_model(manifest,interaction=interaction,observable='nieves_owning_total',
                             free_parameters=('QEL-CC-XSecScale',))

    state = nuclear_qel_com.State(**fixed)
    profile = nuclear_qel_com.Spec(nuclear_nieves_total.FreeTarget(True),14,'OnShell',False)
    backward = nuclear_qel_com.kinematics(state,profile,energy,-1.,0.)
    forward = nuclear_qel_com.kinematics(state,profile,energy,1.,0.)
    to_cosine = lambda q: -1.+2*(backward.q2-q)/(backward.q2-forward.q2)
    last = to_cosine(forward.q2_low)

    def point(c, cut):
        ff = dict(elastic,**{'BBA03-Q2Max':cut})
        return nuclear_nieves_provider.differential_at_potential(
            {**rate,**ff,**axial},state,profile,energy,c,.7,radius=0.,potential=0.,
            do_rpa=False,do_coulomb=False,elastic_model='BBA03',
        ).values[0]

    rule = gauss_legendre(64)
    for cut in (.37,.42):
        join = to_cosine(cut)
        expected = 0.
        for lo,hi in ((-1.,join),(join,last)):
            values = jax.vmap(lambda c:point(c,cut))(lo+(hi-lo)*rule.nodes)
            expected += 2*jnp.pi*(hi-lo)*(rule.weights@values)
        current = dict(p,**{'elastic::BBA03-Q2Max':cut})
        result = compiled.evaluate(current,[[energy]])
        assert result.value_status[0,0] == Status.OK
        np.testing.assert_allclose(result.values[0,0],expected,rtol=2e-11)


@pytest.mark.parametrize('operator',('value','jacobian','jvp','vjp'))
def test_checked_joint_vertex_coulomb_radius_follows_linked_native_stencils(operator):
    from hashlib import sha256
    from genie_diff_scanner.core.compiled import Numerics
    from genie_diff_scanner.core.nuclear_input import resolve_nuclear
    from genie_diff_scanner.models import nuclear_general, nuclear_map

    root = Path(__file__).resolve().parents[1]
    audit = root/'audit/heading-closure-6-7-8-2026-11-15'
    evidence = audit/'heading07-smith-moniz-nieves/nieves-joint-r0-native-v1'
    law_path = audit/'heading06-general-nuclear/general-histogram-v1/br-c12-coarse.jsonl'
    asset = root.parent/'genie-dev/config/FermiMomentumTables.xml'
    if not (evidence/'summary.json').exists() or not law_path.exists() or not asset.exists():
        pytest.skip('Linked joint-R0 stencil and verified input assets are not staged')
    proof = json.loads((evidence/'summary.json').read_text())
    assert proof['passed']
    law = json.loads(law_path.open().readline())
    medium_path = evidence/'nominal/batch-000/geometry/native.jsonl'
    medium = json.loads(medium_path.open().readline())
    registry = {key:item['value'] for key,item in law['nuclear_registry'].items()}
    target = nuclear_general.Target(12,6,True)
    algorithm = nuclear_map.Algorithm('genie::FGMBodekRitchie','Default')
    selection = nuclear_map.Selection(algorithm,'IntegralNuclearModel')
    child = nuclear_map.resolve_child(selection,registry,target)
    bindings = {key:key for key in child.keys.values() if key}
    table = child.fermi_table
    inputs = dict(schema_version=1,fermi_table_default=table,pauli_fermi_table=table,
        fermi_tables={table:dict(path=asset.name,sha256=sha256(asset.read_bytes()).hexdigest())},
        spectral_assets={},integral=dict(algorithm=dict(name=algorithm.name,config=algorithm.config),
            registry=registry,children=[],bindings=bindings))
    inputs['global'] = dict(inputs['integral'],bindings={})
    inputs['table_bindings'] = [dict(coordinate='KF-'+species,table=table,pdg=target.pdg,
                                 species=species) for species in ('p','n')]
    source = resolve_nuclear(inputs,target=target,base_dir=asset.parent)
    keys = free_weak.cc_parameter_keys()
    p = {key:item['value'] for group in ('registry','elastic_registry','axial_registry')
         for key,item in medium[group].items() if key in keys}
    p.update(source.parameter_defaults)
    p.update({'NUCL-R0':1.25,'CoulombScale':1.,'cutoff':10.})
    def rule(radial):
        return dict(radius=radial,momentum=law['porder'],orientation=2,cosine=48,azimuth=8,
                    cosine_scan=32,coulomb=64)
    spec = dict(schema_version=1,algorithm='genie::NievesQELCCPXSec',configuration='DipoleNoRPA',
        reference_profile='native-BR-joint-vertex-coulomb-R0',parameters=p,assets=[],
        nuclear_inputs=inputs,selectors={
            'XSec-Integrator':'genie::NewQELXSec/Default','axial_model':'Dipole',
            'IntegralNucleonBindingMode':'UseNuclearModel','DoPauliBlocking':False,
            'AverageOverNucleons':True,'RPA':False,'Coulomb':True,'PrintDebugData':False,
            'LindhardLocal':False,'LindhardFermiMomentumTable':table,'PauliLocal':False,
            'VertexMethod':'uniform_volume','RmaxMode':'VertexGenerator'},
        state=dict(momentum=[0.,0.,0.],removal=0.,nucleus_mass=law['nucleus_mass'],
            remnant_mass=law['remnant_mass'],isobar_mass=law['isobar_mass'],
            kf_initial=0.,kf_final=0.,pauli_kf=0.,radius=0.),
        constants=dict(alpha=medium['alpha'],hbarc=medium['pauli_hbarc'],
            initial_mass=law['mi'],final_mass=law['mf'],lepton_mass=law['ml'],
            **{key:law[key] for key in ('q2_min','pion_mass','gf')}),
        control_keys=dict(vertex_r0='NUCL-R0',coulomb_r0='NUCL-R0',coulomb_scale='CoulombScale',
                          influence_cutoff='cutoff',qvalue_shift=None),
        rules=dict(coarse=rule(4),fine=rule(8)))
    interaction = Interaction(14,Current.CC,Target(target.pdg,12,6),'QEL',2112)
    model = compile_model(spec,interaction=interaction,observable='nieves_owning_total',
        free_parameters=('NUCL-R0',),asset_root=asset.parent,
        numerics=Numerics(relative_tolerance=3e-6,absolute_tolerance=3e-6*proof['native']/p['NUCL-R0']))
    points = jnp.asarray([[law['energy']]])
    if operator=='value':
        value = model.evaluate(p,points)
        assert value.value_status[0,0]==Status.OK
        assert value.gradient_status[0,0]==Status.OK
        assert abs(value.values[0,0]/proof['native']-1.)<3e-6
        return
    if operator=='jacobian':
        column = model.jacobian(p,points)[0,0]
    elif operator=='jvp':
        _, tangent = model.jvp(p,points,jnp.asarray([.37]))
        column = tangent[0]/.37
    else:
        _, transpose = model.vjp(p,points,jnp.asarray([-.24]))
        column = transpose[0]/-.24
    for check in proof['checks']:
        assert abs(column-check['native'])*p['NUCL-R0']/proof['native']<3e-6


def finite_sf1d_owner_fixture(branch):
    from hashlib import sha256

    from genie_diff_scanner.core.nuclear_input import resolve_nuclear
    from genie_diff_scanner.models import nuclear_general, nuclear_map

    root = Path(__file__).resolve().parents[1]
    audit = root/'audit/heading-closure-6-7-8-2026-11-15'
    ordinary=branch=='ordinary'
    work = audit/'heading07-smith-moniz-nieves'/(
        'nieves-sf1d-finite-ordinary-split-native-v1' if ordinary else 'nieves-sf1d-finite-above-v1')
    law = audit/'heading06-general-nuclear'/(
        'sf1d-finite-mean-v1/ordinary-fine.jsonl' if ordinary else 'sf1d-finite-mean-v2/above-fine.jsonl')
    genie = root.parent/'genie-dev'
    material = genie/'data/evgen/nucl/spectral_functions'
    table_input = genie/'config/FermiMomentumTables.xml'
    if not all(path.is_file() for path in (work/'summary.json',law,table_input)):
        pytest.skip('Linked finite Nieves receipt or verified nuclear inputs unavailable')
    evidence=json.loads((work/'summary.json').read_text())
    assert evidence['passed'] and all(item['error']<3e-6 for item in evidence['checks'])
    native_value = (evidence['nominal'] if ordinary else
                    json.loads((work/'above-fine/summary.json').read_text())['value'])
    with law.open() as stream:
        source = json.loads(next(stream))
    target = nuclear_general.Target(12,6,True)

    def asset(path):
        return dict(path=str(path.relative_to(genie)),sha256=sha256(path.read_bytes()).hexdigest())

    registry={key:item['value'] for key,item in source['nuclear_registry'].items()}
    algorithm=nuclear_map.Algorithm('genie::SpectralFunc1d','Default')
    child=nuclear_map.resolve_child(nuclear_map.Selection(algorithm,'IntegralNuclearModel'),registry,target)
    inputs=dict(schema_version=1,fermi_table_default='SuSA',pauli_fermi_table='SuSA',
        fermi_tables={'SuSA':asset(table_input)},spectral_assets={'SpectralFunc1d:Z=6':{
            'momentum':asset(material/'benhar-sf1dk-12c.data'),
            'removal':asset(material/'benhar-sf1dw-12c.data')}},
        integral=dict(algorithm=dict(name=algorithm.name,config=algorithm.config),
            registry=registry,children=[],bindings={key:key for key in child.keys.values() if key}),
        table_bindings=[dict(coordinate='KF-'+species,table='SuSA',pdg=target.pdg,
                             species=species) for species in ('p','n')])
    inputs['global']=dict(algorithm=dict(name='genie::FGMBodekRitchie',config='Default'),
                          registry={'FermiMomentumTable':'SuSA'},children=[],bindings={})
    resolved=resolve_nuclear(inputs,target=target,base_dir=genie)
    params={key:item['value'] for tag in ('registry','elastic_registry','axial_registry')
            for key,item in source[tag].items() if key in free_weak.cc_parameter_keys()}
    params.update(resolved.parameter_defaults)
    params.update({'NUCL-R0':1.4,'IntegralNuclearInfluenceCutoffEnergy':10. if ordinary else .5})
    fields = ('RFG-MomentumCutOff','QEL-Ma')
    medium = dict(momentum=[0.,0.,0.],removal=0.,kf_initial=0.,kf_final=0.,pauli_kf=0.,radius=0.,
                  **{k:source[k] for k in ('nucleus_mass','remnant_mass','isobar_mass')})
    if ordinary:
        def rule(orientation):
            return dict(radius=2,momentum=8,orientation=orientation,cosine=64,azimuth=16,
                        coulomb=32,cosine_scan=32,split_orientation=True)
        rules=dict(coarse=rule(24),fine=rule(48))
    else:
        def rule(state,angle):
            return dict(radius=2,momentum=state,orientation=2,cosine=angle,azimuth=4,
                        coulomb=32,cosine_scan=32)
        rules=dict(coarse=rule(4,32),fine=rule(6,64))
    manifest=dict(schema_version=1,algorithm='genie::NievesQELCCPXSec',configuration='DipoleNoRPA',
        reference_profile=f'linked positive SF1d finite owner {branch} cutoff profile',
        parameters=params,assets=[],nuclear_inputs=inputs,state=medium,
        prior_nuclear_state=dict(momentum=[.15,-.04,.12],removal=.041),
        selectors={
            'XSec-Integrator':'genie::NewQELXSec/Default','axial_model':'Dipole',
            'sampling_policy':'finite_native_estimator','num_nucleon_throws':8,
            'IntegralNucleonBindingMode':'UseNuclearModel','DoPauliBlocking':False,
            'AverageOverNucleons':True,'RPA':False,'Coulomb':False,'PrintDebugData':False,
            'LindhardLocal':False,'LindhardFermiMomentumTable':'SuSA','PauliLocal':False,
            'VertexMethod':'density','RmaxMode':'VertexGenerator'},
        constants=dict(alpha=1/137.03599976,hbarc=source['local_hbarc'],
                       initial_mass=source['mi'],final_mass=source['mf'],lepton_mass=source['ml'],
                       **{key:source[key] for key in ('gf','pion_mass','q2_min')}),
        control_keys=dict(vertex_r0='NUCL-R0',coulomb_r0=None,coulomb_scale=None,qvalue_shift=None,
                          influence_cutoff='IntegralNuclearInfluenceCutoffEnergy'),
        rules=rules)
    reaction=Interaction(14,Current.CC,Target(target.pdg,12,6),'QEL',2112)
    expected=np.array([[row['native'] for row in evidence['checks'] if row['coordinate']==name]
                       for name in ('cutoff','mass')]).T
    assert expected.shape==(2,2)
    return manifest, reaction, fields, native_value, expected, genie, work/'summary.json'


@pytest.mark.parametrize('operator',('value','jacobian','jvp','vjp'))
@pytest.mark.parametrize('branch',('above','ordinary'))
def test_checked_finite_sf1d_uses_linked_history_stencils(operator,branch):
    from genie_diff_scanner.core.compiled import Numerics

    manifest,reaction,fields,native_value,expected,genie,_ = finite_sf1d_owner_fixture(branch)
    model=compile_model(manifest,interaction=reaction,observable='nieves_owning_total',
        asset_root=genie,free_parameters=fields,numerics=Numerics(relative_tolerance=3e-6))
    points=jnp.asarray([[.8]])
    params=manifest['parameters']
    result=model.evaluate(params,points)
    assert result.value_status[0,0]==result.gradient_status[0,0]==Status.OK
    np.testing.assert_allclose(result.values,[[native_value]],rtol=2e-8 if branch=='ordinary' else 3e-9)
    if operator=='value':
        return
    scales=np.maximum(np.abs([params[name] for name in fields]),.01)
    if operator=='jacobian':
        got=model.jacobian(params,points)[0]
        error=np.max(abs(got-expected)*scales)/native_value
    elif operator=='jvp':
        direction=scales*np.array([-.2,.3])
        got=model.jvp(params,points,direction)[1][0]
        error=np.max(abs(got-expected@direction))/native_value
    else:
        got=model.vjp(params,points,[-.3])[1]/-.3
        error=np.max(abs(got-expected)*scales)/native_value
    assert float(error)<3e-6


def test_compiled_joint_sf2d_keeps_p_reset_and_refuses_ordinary_bad_support():
    from hashlib import sha256
    from genie_diff_scanner.core.compiled import Numerics
    from genie_diff_scanner.core.nuclear_input import resolve_nuclear
    from genie_diff_scanner.models import nuclear_general, nuclear_map

    root = Path(__file__).resolve().parents[1]
    base = root.parent
    audit = root/'audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves'
    folder = audit/'nieves-sf2d-cutoff-removal-refinement-v2'
    law,receipt = folder/'law.jsonl',folder/'summary.json'
    if not law.is_file() or not receipt.is_file():
        pytest.skip('Linked SF2D atomic-momentum refinement fixture is unavailable')
    native=json.loads(receipt.read_text())
    assert native['passed']
    with law.open() as stream:
        source=json.loads(next(stream))
    assert source['zero_momentum'] and source['model']=='SpectralFunc'
    target=nuclear_general.Target(12,6,True)
    genie=base/'genie-dev'
    table_file=genie/'config/FermiMomentumTables.xml'
    density_file=genie/'data/evgen/nucl/spectral_functions/benhar-sf-12c.data'
    mesh=root/'audit/full-port-execution-2026-10-31/nuclear-spectral/qualification-v1/topology-12.json'

    def asset(path):
        return dict(path=str(path.relative_to(base)),sha256=sha256(path.read_bytes()).hexdigest())

    registry={key:cell['value'] for key,cell in source['nuclear_registry'].items()}
    algorithm=nuclear_map.Algorithm('genie::SpectralFunc','Default')
    child=nuclear_map.resolve_child(nuclear_map.Selection(algorithm,'IntegralNuclearModel'),registry,target)
    graph=dict(schema_version=1,fermi_table_default='SuSA',pauli_fermi_table='SuSA',
        fermi_tables={'SuSA':asset(table_file)},
        spectral_assets={'SpectralFunc:A=12;Z=6':dict(density=asset(density_file),topology=asset(mesh))},
        integral=dict(algorithm=dict(name=algorithm.name,config=algorithm.config),registry=registry,
                      children=[],bindings={key:key for key in child.keys.values() if key}),
        table_bindings=[dict(coordinate='KF-'+species,table='SuSA',pdg=target.pdg,
                             species=species) for species in ('p','n')])
    graph['global']=dict(algorithm=dict(name='genie::FGMBodekRitchie',config='Default'),
                          registry={'FermiMomentumTable':'SuSA'},children=[],bindings={})
    resolved=resolve_nuclear(graph,target=target,base_dir=base)
    params={key:cell['value'] for name in ('registry','elastic_registry','axial_registry')
            for key,cell in source[name].items() if key in free_weak.cc_parameter_keys()}
    params.update(resolved.parameter_defaults)
    params.update({'NUCL-R0':1.4,'IntegralNuclearInfluenceCutoffEnergy':6.})
    medium = dict(momentum=[0.,0.,0.],removal=0.,kf_initial=0.,kf_final=0.,pauli_kf=0.,radius=0.,
                  **{key:source[key] for key in ('nucleus_mass','remnant_mass','isobar_mass')})

    def rule(momentum):
        return dict(radius=2,momentum=momentum,orientation=2,cosine=64,
                    azimuth=4,coulomb=32,cosine_scan=48)

    manifest=dict(schema_version=1,algorithm='genie::NievesQELCCPXSec',configuration='DipoleNoRPA',
        reference_profile='linked SF2D retained removal above influence cutoff',
        parameters=params,assets=[],nuclear_inputs=graph,state=medium,
        selectors={
            'XSec-Integrator':'genie::NewQELXSec/Default','axial_model':'Dipole',
            'IntegralNucleonBindingMode':'UseNuclearModel','DoPauliBlocking':False,
            'AverageOverNucleons':True,'RPA':False,'Coulomb':False,'PrintDebugData':False,
            'LindhardLocal':False,'LindhardFermiMomentumTable':'SuSA','PauliLocal':False,
            'VertexMethod':'density','RmaxMode':'VertexGenerator'},
        constants=dict(alpha=1/137.03599976,hbarc=source['local_hbarc'],
                       initial_mass=source['mi'],final_mass=source['mf'],lepton_mass=source['ml'],
                       **{key:source[key] for key in ('gf','pion_mass','q2_min')}),
        control_keys=dict(vertex_r0='NUCL-R0',coulomb_r0=None,coulomb_scale=None,qvalue_shift=None,
                          influence_cutoff='IntegralNuclearInfluenceCutoffEnergy'),
        rules=dict(coarse=rule(48),fine=rule(96)))
    reaction=Interaction(14,Current.CC,Target(target.pdg,12,6),'QEL',2112)
    selector='QEL-CC-XSecScale'
    model=compile_model(manifest,interaction=reaction,observable='nieves_owning_total',
        asset_root=base,free_parameters=(selector,),numerics=Numerics(relative_tolerance=3e-6))
    prediction=model.evaluate(params,jnp.array([[6.],[12.]]))
    np.testing.assert_array_equal(prediction.value_status[0],[Status.INVALID_INPUT,Status.OK])
    expected=native['results'][-1]['native']
    np.testing.assert_allclose(prediction.total[1],expected,rtol=3e-9)
    _,gradient=model.jvp(params,jnp.array([[12.]]),jnp.array([1.]))
    np.testing.assert_allclose(gradient,[expected/params[selector]],rtol=3e-9)


@pytest.mark.parametrize('profile',('sf2d-reset','sf1d-reset'))
def test_finite_missing_target_spectral_reset_qualifies_positive_scale(profile):
    from genie_diff_scanner.core.compiled import Numerics

    root=Path(__file__).resolve().parents[1]
    audit=root/'audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves'
    fixture=json.loads((audit/'nieves-spectral-stationary-finite-v1'/(profile+'.json')).read_text())
    assert fixture['passed']
    params=fixture['manifest']['parameters']
    scale='QEL-CC-XSecScale'
    model=compile_model(fixture['manifest'],interaction=Interaction(14,Current.CC,Target(1000180400,40,18),'QEL',2112),
        observable='nieves_owning_total',asset_root=root.parent,free_parameters=(scale,),
        numerics=Numerics(relative_tolerance=3e-6))
    value=model.evaluate(params,[[.4]])
    assert value.gradient_status[0,0]==Status.OK
    _,column=model.jvp(params,[[.4]],[1.])
    np.testing.assert_allclose(column,[fixture['native'][0]/params[scale]],rtol=3e-6)
    with pytest.raises(ValueError):
        model.jacobian(dict(params,**{scale:0.}),[[.4]])
