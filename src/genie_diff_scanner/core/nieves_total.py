"""Common checked Nieves owning total and outgoing-lepton finite bin."""
from dataclasses import replace
import math

import jax
import jax.numpy as jnp

from .compiled import Numerics
from .contracts import Current, Interaction, Parameter, Status
from .prediction_adapter import compile_prediction
from .nieves_scaled_operators import with_yield_scaled_derivatives
from ..models import free_weak, nuclear_coulomb, nuclear_effective, nuclear_general, nuclear_map
from ..models import nuclear_binding_domain as binding_domain
from ..models import nuclear_nieves_total as total
from ..models import nuclear_nieves_history as history
from ..models import nuclear_nieves_provider as nieves_provider
from ..models import nuclear_qel_com as com
from ..models import nuclear_vertex_policy, nuclear_spectral1d_sampler as sf1d
from ..models import nuclear_spectral as spectral

TOTAL = 'nieves_owning_total'
LEPTON_BIN = 'nieves_owning_lepton_bin'
OBSERVABLES = (TOTAL, LEPTON_BIN)


def _finite(value):
    return type(value) in (int,float) and math.isfinite(value)


def _local_coulomb_rules(value):
    fields={'front_shells','piece_size','atom_rule','coarse','fine'}
    if not isinstance(value,dict) or set(value)!=fields:
        raise ValueError('Declare both Local Coulomb correction rules and their radial pieces')
    front,piece=value['front_shells'],value['piece_size']
    if type(front) is not int or front<0 or type(piece) is not int or piece<1:
        raise ValueError('Local Coulomb shell prefix and piece size must be static integers')
    atom=value['atom_rule']
    if not isinstance(atom,dict) or set(atom)!={'cosine','azimuth','cosine_scan'}:
        raise ValueError('Declare the separate stationary Local Coulomb atom rule')
    rule_fields={'radial_orders','momentum','transfer','potential'}
    orders=[]
    for name in ('coarse','fine'):
        rule=value[name]
        if not isinstance(rule,dict) or set(rule)!=rule_fields:
            raise ValueError('Declare all radial, incoming, outgoing and potential orders')
        radial,angular=rule['radial_orders'],rule['transfer']
        if not isinstance(radial,(tuple,list)) or not isinstance(angular,(tuple,list)):
            raise ValueError('Declare the radial and outgoing rule order arrays')
        if len(radial)!=2 or len(angular)!=3:
            raise ValueError('Expected two radial orders and three transfer orders')
        axes=(*radial,rule['momentum'],*angular,rule['potential'])
        if any(type(x) is not int for x in axes) or axes[0]<1 or min(axes[1:])<2:
            raise ValueError('Invalid Local Coulomb correction rule order')
        orders.append(axes)
    if orders[0]==orders[1] or any(a>b for a,b in zip(*orders,strict=True)):
        raise ValueError('Require a paired Local Coulomb refinement')
    return front,piece,total.Rule(**atom),tuple(orders)


def compile_nieves_total(spec, *, interaction, observable, numerics=None,
                         free_parameters=None, resolved_nuclear=None, asset_root=None):
    """Bind an explicit native profile and pre-resolved optional state law.

    For a generated nuclear branch, the common nuclear-input resolver passes
    the child's live parameter rebuilder and verified assets. Held and free
    profiles need no generated measure. Checked amplitude derivatives use
    paired rules. Held total medium controls and qualified generated-state
    radius columns use the corresponding support and refinement gates.
    A finite spectral history profile consumes an explicit fixed prior model state.
    """
    if free_parameters is not None:
        free_parameters = tuple(free_parameters)
    fields={'schema_version','algorithm','configuration','reference_profile',
            'parameters','assets','selectors','state','constants','control_keys','rules'}
    optional={'nuclear_inputs','form_factor_inputs','prior_nuclear_state','coulomb_correction','local_correlated_rule','local_correlated_vertex_rule','local_mb_reset_rule','local_signed_reset_rule','local_signed_moving_rule'}
    if set(spec)-optional!=fields or observable not in OBSERVABLES:
        raise ValueError('Explicit resolved Nieves owning or finite-bin manifest required')
    if 'local_correlated_vertex_rule' in spec and 'local_correlated_rule' not in spec:
        raise ValueError('Correlated vertex settings require the generated correlated source profile')
    if not isinstance(interaction,Interaction):
        raise TypeError('Typed CCQE Interaction required')
    target,probe,hit=interaction.target,interaction.probe_pdg,interaction.hit_pdg
    if (target.kind=='electron' or interaction.current!=Current.CC or interaction.process!='QEL'
            or abs(probe) not in free_weak.LEPTON_MASSES or hit!=(2112 if probe>0 else 2212)):
        raise ValueError('Native Nieves owning operator requires the physical signed CCQE hit')
    free=target.A==1
    nucleus=total.FreeTarget(probe>0) if free else nuclear_general.Target(target.A,target.Z,probe>0)
    if free and nucleus.z!=target.Z:
        raise ValueError('The struck species is absent from the free target')
    input_manifest=spec.get('nuclear_inputs')
    if resolved_nuclear is None and input_manifest is not None:
        if free:
            raise ValueError('The free owning route has no generated nuclear asset dependencies')
        from .nuclear_input import resolve_nuclear
        resolved_nuclear=resolve_nuclear(input_manifest,target=nucleus,base_dir=asset_root)
    if spec.get('assets') and resolved_nuclear is None:
        raise ValueError('Bind declared nuclear assets before evaluating the compiled model')
    selectors=dict(spec['selectors'])
    integrator=selectors.pop('XSec-Integrator',None)
    if integrator not in ('genie::NewQELXSec/Default','genie::NewQELXSec/ReweightShape'):
        raise ValueError('Native Nieves owning total delegates to NewQELXSec')
    sampling_policy=selectors.pop('sampling_policy','accepted_conditional_success')
    num_throws=selectors.pop('num_nucleon_throws',None)
    prior=spec.get('prior_nuclear_state')
    finite_history=sampling_policy=='finite_native_estimator'
    if finite_history:
        if type(num_throws) is not int or num_throws<=0:
            raise ValueError('Finite Nieves owner needs a positive native NumNucleonThrows')
        if not isinstance(prior,dict) or set(prior)!={'momentum','removal'}:
            raise ValueError('Finite Nieves owner needs explicit previous spectral model state')
        prior_vector=prior['momentum']
        if (not isinstance(prior_vector,(list,tuple)) or len(prior_vector)!=3
                or not all(_finite(v) for v in (*prior_vector,prior['removal']))):
            raise ValueError('Previous spectral momentum and removal must be finite')
        prior_momentum=tuple(prior_vector)
        prior_removal=prior['removal']
    elif (sampling_policy!='accepted_conditional_success' or num_throws is not None
          or 'prior_nuclear_state' in spec):
        raise ValueError('Prior spectral model state and throw count require the finite estimator')
    form_factor_inputs = spec.get('form_factor_inputs')
    axial,kmax,q4 = None,4,True
    if form_factor_inputs is None:
        axial=selectors.pop('axial_model',None)
        if axial not in ('Dipole','ZExp'):
            raise NotImplementedError('Select the actual resolved Nieves axial provider')
        kmax,q4=selectors.pop('QEL-Kmax',4),selectors.pop('QEL-Q4limit',True)
        if type(kmax) is not int or kmax<1 or type(q4) is not bool:
            raise ValueError('Explicit axial expansion order and Q4 selector required')
    lindhard_name=selectors.pop('LindhardFermiMomentumTable',None)
    qvalue_key=selectors.pop('QvalueShiftSourceKey', 'QvalueShiftDefault')
    binding=selectors.pop('IntegralNucleonBindingMode',None)
    do_pauli=selectors.pop('DoPauliBlocking',None)
    if binding not in com.BINDING_MODES or type(do_pauli) is not bool:
        raise ValueError('Resolved native binding and Pauli settings are required')
    flag_map={
        'AverageOverNucleons':'average_over_nucleons',
        'RPA':'do_rpa',
        'Coulomb':'do_coulomb',
        'PrintDebugData':'use_averaged_tensor',
        'LindhardLocal':'lindhard_local',
        'PauliLocal':'pauli_local',
        'VertexMethod':'vertex_method',
        'RmaxMode':'coulomb_rmax_mode',
    }
    if set(selectors)!=set(flag_map):
        raise ValueError('Explicit resolved Nieves provider and numerical selectors required')
    config=total.NativeConfig(**{key:selectors[name] for name,key in flag_map.items()})
    correction_options = spec.get('coulomb_correction', {})
    bin_edges = None
    if isinstance(correction_options, dict) and 'bin_radius_edges' in correction_options:
        correction_options = dict(correction_options)
        bin_edges = correction_options.pop('bin_radius_edges')
        if bin_edges is None:
            raise ValueError('Every original bin requires an explicit radial partition')
    correction_rules=(_local_coulomb_rules(correction_options)
                      if 'coulomb_correction' in spec else None)
    rate_config=replace(config,do_coulomb=False) if correction_rules is not None else config
    profile=com.Spec(nucleus,probe,binding,do_pauli)
    if qvalue_key not in ('QvalueShiftDefault',f'QvalueShift@Pdg={nucleus.pdg}'):
        raise ValueError('Select the configured Q-value default or exact target override')

    state=dict(spec['state'])
    if set(state)!=set(com.State._fields)|{'radius'}:
        raise ValueError('Required held state, binding masses and radius fields are missing')
    radius=state.pop('radius')
    vector=tuple(state.pop('momentum'))
    if len(vector)!=3 or not all(_finite(x) for x in (*vector,*state.values(),radius)) or radius<0:
        raise ValueError('Held state and radius must be finite')
    template=com.State(vector,**state)

    physics=dict(spec['constants'])
    constants={'alpha','hbarc','gf','pion_mass','q2_min','initial_mass','final_mass','lepton_mass'}
    if set(physics)!=constants or not all(_finite(v) and v>0 for v in physics.values()):
        raise ValueError('Positive finite resolved native constants and masses required')
    alpha,hbarc=physics.pop('alpha'),physics.pop('hbarc')
    grouped_owners = {}
    if form_factor_inputs is None:
        physics.update(axial_model=axial,kmax=kmax,q4_limit=q4)
        ff=free_weak.cc_parameter_keys(axial_model=axial,kmax=kmax)
        def apply_ff(p):
            return {name:p[name] for name in ff}
    else:
        from .free_ccqe import _grouped_provider
        ff_physics = {'pion_mass_GeV': physics['pion_mass'],
                      'neutron_mass_GeV': physics['initial_mass' if probe>0 else 'final_mass'],
                      'proton_mass_GeV': physics['final_mass' if probe>0 else 'initial_mass']}
        ff,apply_ff,grouped_owners,provider,_ = _grouped_provider(
            dict(form_factor_inputs),target,ff_physics,
            spec['algorithm']+'/'+spec['configuration'],
        )
        physics['form_factors'] = provider
    if spec['rules'].keys()!={'coarse','fine'}:
        raise ValueError('Explicit coarse and fine owning-total rules required')
    rules=[total.Rule(**spec['rules'][key]) for key in ('coarse','fine')]
    from dataclasses import astuple
    transfer_ring = rules[0].uses_transfer_ring
    if (any(a>b for a,b in zip(astuple(rules[0]),astuple(rules[1]))) or rules[0]==rules[1]
            or transfer_ring!=rules[1].uses_transfer_ring or rules[0].literal_coulomb!=rules[1].literal_coulomb):
        raise ValueError('Require at least one rule refinement within the same angular chart')

    need_child=config.average_over_nucleons and not free
    need_tables=not free and binding!='OnShell' and (
        not config.lindhard_local or (do_pauli and not config.pauli_local)
        or binding=='ValenciaStyleQValue'
    )
    if not free and binding!='OnShell' and not config.lindhard_local and not lindhard_name:
        raise ValueError('Declare the native Nieves owner FermiMomentumTable')
    if (need_child or need_tables) and resolved_nuclear is None:
        raise ValueError('Resolve the actual generated state or required table providers')
    child=resolved_nuclear.child if resolved_nuclear is not None else None
    if finite_history and (not need_child or child.selection.algorithm.name not in (
            'genie::SpectralFunc','genie::SpectralFunc1d')):
        raise ValueError('Finite Nieves owner requires an averaged spectral child')
    missing_spectral_target=child is not None and child.flags.get('native_missing_target_reset',False)
    external={}
    declared_tables={}
    if resolved_nuclear is not None:
        if child.target != nucleus:
            raise ValueError('The resolved nuclear graph has a different target')
        if config.lindhard_local != (resolved_nuclear.integral_empty_model_type==1):
            raise ValueError('Nieves Lindhard branch differs from the actual integral empty-target ModelType')
        if config.pauli_local != (resolved_nuclear.global_model_type==1):
            raise ValueError('Nieves Pauli branch differs from the actual global empty-target ModelType')
        declared_tables=resolved_nuclear.tables_by_name
        for item in resolved_nuclear.parameter_fields:
            algorithm=f'{item.algorithm.name}/{item.algorithm.config}'
            active=need_child and not missing_spectral_target
            field=item.field
            if child.selection.algorithm.name=='genie::LocalFGM':
                if field in ('src_removal_center','src_removal_sigma'):
                    active &= child.flags['use_mb'] and not child.flags['force_positive']
                if field=='removal' and binding!='UseNuclearModel':
                    active &= child.flags['momentum_dependent'] and (
                        child.flags['force_positive'] or child.flags['use_mb'])
            elif child.selection.algorithm.name=='genie::SpectralFunc1d':
                active &= ((field=='cutoff' and child.spec.use_rfg_cutoff) or
                           (field=='removal' and child.spec.use_rfg_removal and
                            binding=='UseNuclearModel'))
            elif child.selection.algorithm.name=='genie::EffectiveSF':
                active &= field not in ('fraction_1p1h','transverse_modifier')
                if field=='binding':
                    active &= binding=='UseNuclearModel'
            elif field=='removal':
                active &= binding=='UseNuclearModel'
            leaf=Parameter(algorithm,item.selection_key,item.coordinate,
                activity='active' if active else 'inactive',units=item.unit,source_read=item.xml_key)
            current=external.get(item.coordinate)
            if current is None or (current.activity=='inactive' and active):
                external[item.coordinate]=leaf
        for key,value in resolved_nuclear.parameter_defaults.items():
            if spec['parameters'].get(key)!=value:
                raise ValueError('Nuclear XML baseline differs from the resolved input: '+key)

    def selected_cell(table_name, neutron):
        table=declared_tables.get(table_name)
        if table is None:
            raise ValueError('Missing verified named Fermi table: '+str(table_name))
        _,key=nuclear_general.table_fermi_momentum(table,nucleus)
        return table_name,key,'n' if neutron else 'p'

    required=set()
    if resolved_nuclear is not None and not free:
        if binding!='OnShell' and not config.lindhard_local:
            required|={selected_cell(lindhard_name,s) for s in (False,True)}
        if binding!='OnShell' and do_pauli and not config.pauli_local:
            required.add(selected_cell(resolved_nuclear.pauli_table_name,not nucleus.neutron))
        br = child.selection.algorithm.name=='genie::FGMBodekRitchie'
        parameterized = br and child.flags['use_parametrization'] and nucleus.a>=6
        if binding=='ValenciaStyleQValue' and child.model_type!=1 and not parameterized:
            required|={selected_cell(resolved_nuclear.table_name,s) for s in (False,True)}
        if need_child and br and not parameterized:
            required.add(selected_cell(resolved_nuclear.table_name,nucleus.neutron))
    table_fields=() if resolved_nuclear is None else resolved_nuclear.table_fields
    bindings={(f.table,f.pdg,'n' if f.neutron else 'p'):f.coordinate for f in table_fields}
    if set(bindings)!=required:
        raise ValueError('Bind every active native Fermi-table cell exactly')
    for (name,pdg,species),coordinate in bindings.items():
        if coordinate not in external or external[coordinate].activity=='inactive':
            external[coordinate]=Parameter('genie::FermiMomentumTablePool','FermiMomentumTable/'+name,
                coordinate,activity='active',units='GeV',source_read=f'{species}@Pdg={pdg}')
    transfer_owner = ((nucleus.pdg==1000060120 and probe==14
                       and binding=='UseGroundStateRemnant') or
                      (nucleus.pdg==1000260560 and probe==-14
                       and binding=='ValenciaStyleQValue'))
    check_transfer_columns = (transfer_ring and transfer_owner and axial=='Dipole'
        and resolved_nuclear is not None
        and lindhard_name==resolved_nuclear.table_name and not missing_spectral_target)
    transfer_tables = tuple(bindings[selected_cell(lindhard_name,s)]
                            for s in (True,False)) if check_transfer_columns else ()
    controls=dict(spec['control_keys'])
    grouped_held = bool(grouped_owners and not need_child and not free
        and nucleus.pdg==1000060120 and probe==14 and binding=='UseNuclearModel'
        and not (config.average_over_nucleons or config.do_rpa or config.do_coulomb or do_pauli)
        and config.lindhard_local and observable==TOTAL and not any(vector)
        and template.removal==.025 and radius==1.3
        and (('elastic::BBA03-Q2Max' in ff) or ('elastic::Galster-Gen-p' in ff)))
    # All conventional form-factor leaves remain live. The normalized
    # nonlocal law is independent of the vertex radius; the influence cutoff
    # has zero derivative strictly inside the qualified ordinary branch.
    transfer_columns = set(ff) | set(transfer_tables) | {
        controls['vertex_r0'], controls['influence_cutoff']}
    local_transfer = total.local_transfer_profile(rules[0],child)
    if transfer_ring:
        if finite_history:
            raise ValueError('The transfer chart currently requires conditional-success sampling')
        total.validate_transfer_profile(rules[0],rate_config,profile,child,
            qvalue=controls.get('qvalue_shift') is not None,lepton_bin=observable==LEPTON_BIN)
    roles={'vertex_r0','coulomb_r0','coulomb_scale','influence_cutoff','qvalue_shift'}
    if set(controls)!=roles or any(value is not None and not isinstance(value,str)
                                    for value in controls.values()):
        raise ValueError('Provide explicit active or absent Nieves control keys')
    role_keys=set(k for k in controls.values() if k is not None)
    extra_keys=set(external)
    if set(ff)&(extra_keys|role_keys) or extra_keys&role_keys:
        raise ValueError('The resolved phase-one leaves must have unique scoped identities')
    if set(spec['parameters']) != set(ff)|extra_keys|role_keys:
        raise ValueError('Parameter tree must match all declared resolved dependencies')
    if need_child and controls['influence_cutoff'] is None:
        raise ValueError('The owning average requires its configured influence cutoff value')
    if need_child and controls['vertex_r0'] is None:
        raise ValueError('The owning average requires its configured vertex radius')
    if not free and config.do_coulomb and controls['coulomb_scale'] is None:
        raise ValueError('The active Coulomb branch requires its configured scale')
    if not free and config.do_coulomb and config.coulomb_rmax_mode=='VertexGenerator' and controls['coulomb_r0'] is None:
        raise ValueError('Vertex-matched Coulomb requires its configured radius')

    selected_r0 = controls['vertex_r0']
    endpoint_vertex = (need_child and not finite_history and free_parameters is not None
                       and selected_r0 in free_parameters)
    tied_coulomb_r0 = (config.do_coulomb and config.coulomb_rmax_mode=='VertexGenerator'
                       and selected_r0==controls['coulomb_r0'])
    checked_local_transfer = (local_transfer and nucleus.pdg==1000060120 and probe==14
                              and not grouped_owners and axial=='Dipole'
                              and config.vertex_method=='density')
    if correction_rules is not None:
        cc = controls['coulomb_scale']
        if (not checked_local_transfer or not config.do_coulomb or observable!=TOTAL
                or config.do_rpa or config.use_averaged_tensor or not config.average_over_nucleons
                or binding!='UseNuclearModel' or finite_history
                or not config.lindhard_local or not config.pauli_local or not do_pauli
                or controls['qvalue_shift'] is None or cc is None
                or sum(key==cc for key in controls.values())!=1):
            raise ValueError('Local Coulomb correction requires the resolved stock symmetric owner and an independent scale')
    local_inactive = set()
    local_shift = set()
    local_removal = set()
    local_shape = set()
    if checked_local_transfer:
        local_inactive.add(controls['influence_cutoff'])
        local_inactive.update(item.coordinate for item in resolved_nuclear.parameter_fields
            if item.field=='cutoff' and sum(f.coordinate==item.coordinate
                                            for f in resolved_nuclear.parameter_fields)==1)
        qkey=controls['qvalue_shift']
        if (qkey is not None and sum(key==qkey for key in controls.values())==1
                and rules[0].momentum>=3 and rules[0].transfer_energy>=64
                and rules[0].transfer_momentum>=64 and rules[1].transfer_momentum>=96
                and rules[1].transfer_momentum>rules[0].transfer_momentum
                and rules[0].transfer_scan>=12):
            local_shift.add(qkey)
        if (binding=='UseNuclearModel' and rules[0].momentum>=2 and rules[1].momentum>=3
                and rules[0].transfer_energy>=32 and rules[1].transfer_energy>=64
                and rules[0].transfer_momentum>=32 and rules[1].transfer_momentum>=64
                and rules[0].transfer_scan>=6 and rules[1].transfer_scan>=12):
            # The full constant-removal response includes every moving bin
            # and the finite-empty atom. Its measure is removal-independent;
            # the live bound-state energy and all response faces remain in AD.
            local_removal.update(item.coordinate for item in resolved_nuclear.parameter_fields
                if item.field=='removal' and item.coordinate not in controls.values()
                and item.coordinate not in ff and sum(f.coordinate==item.coordinate
                    for f in resolved_nuclear.parameter_fields)==1)
        if (not config.do_coulomb and not config.do_rpa and binding=='UseNuclearModel'
                and qkey is not None and sum(key==qkey for key in controls.values())==1):
            local_shape.update(item.coordinate for item in resolved_nuclear.parameter_fields
                if item.field=='pmax' and item.coordinate not in controls.values()
                and item.coordinate not in ff and sum(f.coordinate==item.coordinate
                    for f in resolved_nuclear.parameter_fields)==1)
    local_transfer_columns = set(ff)|{selected_r0}|local_inactive|local_shift|local_removal|local_shape
    grouped_br = (total.histogram_transfer_profile(rules[0],child)
        and child.selection.algorithm.name == 'genie::FGMBodekRitchie'
        and child.flags['use_parametrization'] and nucleus.pdg == 1000060120 and probe == 14
        and observable == TOTAL and not finite_history and binding == 'UseNuclearModel'
        and not config.do_coulomb and not config.do_rpa and not do_pauli and not config.lindhard_local
        and bool(grouped_owners) and form_factor_inputs.get('UseElFFTransverseEnhancement') is False
        and form_factor_inputs.get('AxialFormFactorModel','').split('/')[0] == 'genie::DipoleAxialFormFactorModel'
        and (('elastic::BBA03-Q2Max' in ff and form_factor_inputs['FormFactorsAlg'].split('/')[0] == 'genie::LwlynSmithFFCC')
             or ('elastic::Galster-Gen-p' in ff and form_factor_inputs['FormFactorsAlg'].split('/')[0] == 'genie::MKFFCC')))
    checked_effective_transfer = (total.histogram_transfer_profile(rules[0],child)
        and child.selection.algorithm.name=='genie::EffectiveSF'
        and nucleus.pdg==1000060120 and probe==14 and axial=='Dipole'
        and not grouped_owners and lindhard_name==resolved_nuclear.table_name)
    checked_br_transfer = (total.histogram_transfer_profile(rules[0],child)
        and child.selection.algorithm.name=='genie::FGMBodekRitchie'
        and nucleus.pdg==1000060120 and probe==14 and axial=='Dipole'
        and not grouped_owners
        and (lindhard_name==resolved_nuclear.table_name
             or (child.flags['use_parametrization'] and nucleus.a>=6
                 and binding=='UseNuclearModel' and not do_pauli)))
    refined_histogram_fermi = (rules[0].momentum>=6 and rules[1].momentum>=12
        and rules[1].momentum>rules[0].momentum
        and min(rules[0].transfer_energy,rules[0].transfer_momentum)>=32
        and rules[0].transfer_scan>=12)
    br_endpoint_columns = set()
    br_cutoff_columns = set()
    br_binding_columns = set()
    br_fermi = ()
    if checked_br_transfer:
        fields = resolved_nuclear.parameter_fields
        br_endpoint_columns = {item.coordinate for item in fields
            if item.field=='pmax' and sum(f.coordinate==item.coordinate for f in fields)==1}
        br_cutoff_columns = {item.coordinate for item in fields
            if item.field=='cutoff' and sum(f.coordinate==item.coordinate for f in fields)==1}
        checked_br_transfer = bool(br_endpoint_columns)
        if (checked_br_transfer and rules[1].momentum>=3
                and min(rules[1].transfer_energy,rules[1].transfer_momentum)>=32
                and rules[1].transfer_scan>=12):
            br_binding_columns = {item.coordinate for item in fields
                if item.field=='removal' and sum(f.coordinate==item.coordinate for f in fields)==1}
        if checked_br_transfer and refined_histogram_fermi:
            br_fermi = tuple(bindings[selected_cell(lindhard_name,s)] for s in (True,False))
    br_endpoint_selected = bool(br_endpoint_columns if free_parameters is None else
                                br_endpoint_columns.intersection(free_parameters))
    br_transfer_columns = br_endpoint_columns|br_cutoff_columns|br_binding_columns|set(ff)|set(br_fermi)|{
        selected_r0,controls['influence_cutoff']}
    effective_shape = {}
    effective_pmax = None
    effective_binding = set()
    if checked_effective_transfer:
        shape_fields = set(nuclear_effective.SHAPE_KEYS)|{'cutoff'}
        fields = resolved_nuclear.parameter_fields
        for item in fields:
            if sum(f.coordinate==item.coordinate for f in fields)!=1:
                continue
            if item.field in shape_fields:
                effective_shape[item.coordinate]=item.field
            if item.field=='pmax' and (free_parameters is None or item.coordinate in free_parameters):
                effective_pmax=item.coordinate
            if (item.field=='binding' and rules[1].momentum>=3
                    and min(rules[1].transfer_energy,rules[1].transfer_momentum)>=32
                    and rules[1].transfer_scan>=12):
                effective_binding.add(item.coordinate)
    effective_fields = dict(effective_shape)
    if effective_pmax is not None:
        effective_fields[effective_pmax]='pmax'
    effective_fermi = ()
    if checked_effective_transfer and refined_histogram_fermi:
        effective_fermi = tuple(bindings[selected_cell(lindhard_name,s)] for s in (True,False))
    effective_columns = set(effective_fields)|set(ff)|set(effective_fermi)|effective_binding|{
        selected_r0,controls['influence_cutoff']}

    # The linked joint stencil varies one live XML leaf through both the
    # normalized uniform vertex and Coulomb radius in this BR profile.
    joint_r0_supported = (need_child and child.selection.algorithm.name=='genie::FGMBodekRitchie'
        and config.vertex_method=='uniform_volume' and binding=='UseNuclearModel'
        and not config.do_rpa and not config.use_averaged_tensor and not do_pauli
        and not config.lindhard_local and observable==TOTAL)

    ordinary_binding_invalid=False
    if (need_child and not missing_spectral_target and binding=='UseNuclearModel' and
            child.selection.algorithm.name=='genie::SpectralFunc'):
        # Verified assets and masses are immutable manifest inputs. Avoid
        # tracing the unusable full joint law for valid p-reset predictions.
        support=spectral.remnant_binding_support(
            resolved_nuclear.assets,template.nucleus_mass,physics['initial_mass'])
        ordinary_binding_invalid=bool(support.valid & support.has_spacelike_support)

    def operator(rule):
        def point(p,row):
            def control(name,default):
                key=controls[name]
                return default if key is None else p[key]
            r0=control('vertex_r0',1.4)
            coulomb=nuclear_coulomb.Parameters(control('coulomb_r0',1.4),
                control('coulomb_scale',1.),alpha,hbarc)
            selected_controls=total.Controls(r0,control('influence_cutoff',10.),coulomb)
            law={}
            if resolved_nuclear is not None:
                tables=resolved_nuclear.rebind_tables(p)
                law=dict(child=resolved_nuclear.rebind(p),
                    assets=resolved_nuclear.assets if need_child else None,
                    state_table=tables[resolved_nuclear.table_name],
                    pauli_table=tables[resolved_nuclear.pauli_table_name],
                    lindhard_table=tables.get(lindhard_name))
            qvalue=None if controls['qvalue_shift'] is None else {
                qvalue_key:p[controls['qvalue_shift']]}
            bins=({'energy_bin':(row[1],row[2]),'cosine_bin':(row[3],row[4])}
                  if observable==LEPTON_BIN else {})
            options=dict(config=rate_config,controls=selected_controls,rule=rule,
                qvalue_parameters=qvalue,**physics,**bins,**law)
            if finite_history:
                expectation=history.spectral_finite_expectation(apply_ff(p),template,profile,row[0],
                    prior_momentum=prior_momentum,prior_removal=prior_removal,
                    num_throws=num_throws,_ordinary_binding_invalid=ordinary_binding_invalid,**options)
                result=expectation.prediction
                if check_finite_reset_scale:
                    # Missing-target false returns overwrite both sampled
                    # fields. The selected positive scale multiplies that
                    # entire checked reset response without changing support.
                    gradient = jnp.where(result.gradient_status == Status.UNQUALIFIED,
                                         result.value_status, result.gradient_status)
                    result = result._replace(gradient_status=gradient)
                if check_finite_history or check_finite_sf2d_onshell or check_finite_sf2d_above:
                    above = row[0]>selected_controls.influence_cutoff
                    mixed_ordinary = check_finite_ordinary & (expectation.mixture.stale>0.)
                    valid_side = ((~above) if check_finite_sf2d_onshell else (above|mixed_ordinary))
                    valid = valid_side & (expectation.mixture.accepted>0.)
                    status=jnp.where(valid&(result.gradient_status==Status.UNQUALIFIED),
                                     result.value_status,result.gradient_status)
                    result=result._replace(gradient_status=status)
                return result
            result=total.integral(apply_ff(p),template,profile,row[0],fixed_radius=radius,
                                  endpoint_vertex_derivative=endpoint_vertex and not checked_local_transfer,
                                  _ordinary_binding_invalid=ordinary_binding_invalid,
                                  _exact_histogram_momentum_endpoint=br_endpoint_selected or effective_pmax is not None,
                                  **options)
            if transfer_ring:
                result = total.require_transfer_refinement(result,*rules,row[0],
                    selected_controls.influence_cutoff,missing_spectral_target,local=local_transfer)
                if (check_transfer_columns or checked_local_transfer or checked_effective_transfer
                        or checked_br_transfer or grouped_br):
                    status=jnp.where(result.gradient_status==Status.UNQUALIFIED,
                                     result.value_status,result.gradient_status)
                    return result._replace(gradient_status=status)
                return result
            gradient=jnp.where(result.gradient_status==Status.UNQUALIFIED,
                               result.value_status,result.gradient_status)
            return result._replace(gradient_status=gradient)
        return point

    owner=spec['algorithm']+'/'+spec['configuration']
    axial_owner=f'genie::{axial}AxialFormFactorModel/Default'
    elastic_owner='genie::BBA07ELFormFactorsModel/Default'
    q_owner='genie::QvalueShifter/Default'
    vertex_owner='genie::VertexGenerator/Default'
    def parameter(name):
        if name in external:
            return external[name]
        if name in grouped_owners:
            from .smith_moniz import _ff_units
            own,source = grouped_owners[name]
            active = 'inactive' if source=='QEL-E0' and target.A<=2 else 'active'
            units = 'radians' if source=='CabibboAngle' else _ff_units(source)
            return Parameter(own,'resolved XML',name,activity=active,units=units,source_read=source)
        if name in ff:
            if name.startswith(('QEL-Z_A','QEL-T')) or name in ('QEL-FA0','QEL-Ma'):
                unit='GeV^2' if name in ('QEL-T0','QEL-Tcut') else ('GeV' if name=='QEL-Ma' else '1')
                return Parameter(axial_owner,'resolved XML',name,activity='active',units=unit)
            consumer=owner if name in ('CabibboAngle','QEL-CC-XSecScale') else elastic_owner
            unit='radians' if name=='CabibboAngle' else '1'
            return Parameter(consumer,'resolved XML',name,activity='active',units=unit)
        binding_roles={role for role in controls if controls[role]==name}
        active=(('vertex_r0' in binding_roles and need_child)
            or ('influence_cutoff' in binding_roles and need_child)
            or ('coulomb_r0' in binding_roles and config.do_coulomb and not free and
                 config.coulomb_rmax_mode=='VertexGenerator')
            or ('coulomb_scale' in binding_roles and config.do_coulomb and not free)
            or 'qvalue_shift' in binding_roles)
        activity='active' if active else 'inactive'
        unit='fm' if binding_roles&{'vertex_r0','coulomb_r0'} else (
            'GeV' if 'influence_cutoff' in binding_roles else '1')
        consumer=q_owner if 'qvalue_shift' in binding_roles else (
            vertex_owner if binding_roles=={'vertex_r0'} else owner)
        return Parameter(consumer,'resolved XML',name,activity=activity,units=unit,
                         source_read=qvalue_key if 'qvalue_shift' in binding_roles else '')

    coords=('energy_GeV','Eprime_lower_GeV','Eprime_upper_GeV','cosine_lower','cosine_upper') if observable==LEPTON_BIN else ('energy_GeV',)
    numerical=Numerics(relative_tolerance=1e-5) if numerics is None else numerics

    medium_keys = set()
    averaged_histogram = (config.use_averaged_tensor and transfer_ring
                          and (checked_br_transfer or checked_effective_transfer))
    medium_supported = (not free and (not config.use_averaged_tensor or averaged_histogram)
                   and observable == TOTAL and all(rule.cosine_scan for rule in rules))
    if medium_supported:
        medium_keys.update(controls[role] for role in ('coulomb_r0','coulomb_scale',
                                                            'qvalue_shift') if controls[role] is not None)
        if binding != 'OnShell' and not config.lindhard_local:
            medium_keys.update(
                bindings[selected_cell(lindhard_name, neutron)] for neutron in (False,True)
            )
    medium_table_keys = medium_keys & set(bindings.values())
    check_finite_history = (finite_history and medium_supported and nucleus.a==12 and nucleus.z==6
                          and probe==14 and axial=='Dipole' and binding=='UseNuclearModel'
                          and not (config.do_rpa or config.do_coulomb or config.lindhard_local or do_pauli)
                          and controls['qvalue_shift'] is None
                          and child.selection.algorithm.name=='genie::SpectralFunc1d'
                          and not missing_spectral_target
                          and child.spec.use_rfg_cutoff and not child.spec.use_rfg_removal)
    check_finite_sf2d_onshell = (finite_history and medium_supported and nucleus.pdg==1000060120
        and probe==16 and binding=='OnShell' and axial=='Dipole'
        and child.selection.algorithm.name=='genie::SpectralFunc' and not missing_spectral_target
        and not (config.do_rpa or config.do_coulomb or config.lindhard_local or do_pauli)
        and controls['qvalue_shift'] is None
        and all(rule.split_orientation and rule.split_momentum for rule in rules))
    check_finite_sf2d_above = (finite_history and medium_supported and nucleus.pdg==1000060120
        and probe==14 and binding=='UseNuclearModel' and axial=='Dipole'
        and child.selection.algorithm.name=='genie::SpectralFunc' and not missing_spectral_target
        and not (config.do_rpa or config.do_coulomb or config.lindhard_local or do_pauli)
        and controls['qvalue_shift'] is None)
    check_finite_reset_scale = (
        finite_history and medium_supported and missing_spectral_target
        and nucleus.pdg == 1000180400 and probe == 14 and axial == 'Dipole'
        and binding == 'UseNuclearModel'
        and child.selection.algorithm.name in ('genie::SpectralFunc1d', 'genie::SpectralFunc')
        and not (config.do_rpa or config.do_coulomb or config.lindhard_local or do_pauli)
        and controls['qvalue_shift'] is None
        and free_parameters == ('QEL-CC-XSecScale',)
    )
    # Below-cutoff linked columns use the split incoming support. An
    # unresolved unsplit directional derivative stays unqualified.
    check_finite_ordinary = check_finite_history and all(rule.split_orientation for rule in rules)
    finite_history_fields = ({field.coordinate for field in resolved_nuclear.parameter_fields
                            if field.field=='cutoff'} if check_finite_history else set())
    above_keys = set()
    removal_keys = set()
    histogram_fields={}
    if need_child and medium_supported:
        above_keys.update(controls[role] for role in ('vertex_r0','influence_cutoff'))
        family = child.selection.algorithm.name
        fixed_removal = (
            family in ('genie::FGMBodekRitchie','genie::EffectiveSF') or
            (family == 'genie::SpectralFunc1d' and child.spec.use_rfg_removal) or
            (family == 'genie::LocalFGM' and not child.flags['momentum_dependent']
             and not child.flags['use_mb'])
        )
        if fixed_removal and binding == 'UseNuclearModel':
            removal_keys.update(field.coordinate for field in resolved_nuclear.parameter_fields
                                if field.field in ('binding','removal'))
            above_keys |= removal_keys
        # Linked below-cutoff BR XML stencils hold the Fermi table and other
        # medium controls fixed. The paired angular rules are both active in
        # this radius-independent no-Coulomb response.
        varied_angular_rule=any(getattr(rules[1],key)>getattr(rules[0],key)
                                for key in ('cosine','azimuth','cosine_scan'))
        if (family=='genie::FGMBodekRitchie' and not (child.flags['use_parametrization'] and nucleus.a>=6)
                and axial=='Dipole' and binding=='UseNuclearModel' and not config.do_rpa
                and not config.do_coulomb and not config.lindhard_local and not do_pauli
                and controls['qvalue_shift'] is None and varied_angular_rule):
            histogram_fields={field.coordinate:field.field for field in resolved_nuclear.parameter_fields
                              if field.field in ('pmax','cutoff','removal')}

    def regular_histogram_fermi(p, coordinates, selected):
        if not set(selected)&set(coordinates):
            return True
        first,second=(p[key] for key in coordinates)
        average=(physics['initial_mass']+physics['final_mass'])/2
        gap=jnp.hypot(average,second)-jnp.hypot(average,first)
        return ((first>0.)&(second>0.)
                &(jnp.abs(gap)<2*jnp.pi*nieves_provider.NATIVE_SMALL**1.5/average**2))

    def available(p, points, selected):
        if check_finite_reset_scale:
            return p['QEL-CC-XSecScale'] > 0.
        if correction_rules is not None:
            live=resolved_nuclear.rebind(p)
            scale=controls['coulomb_scale']
            if bin_edges is not None:
                return ((p[scale]>0.) & (p['QEL-CC-XSecScale']>0.)
                        & (live.parameters.momentum.src_fraction==0.)
                        & (live.parameters.removal>0.)
                        & (p[controls['qvalue_shift']]>-1.)
                        & (points[:,0]<p[controls['influence_cutoff']]))
            if not set(selected)<={scale,'QEL-CC-XSecScale'}:
                return False
            return ((p[scale]>0.) & (p['QEL-CC-XSecScale']>0.)
                    & (live.parameters.momentum.src_fraction==0.)
                    & (live.parameters.removal>=0.) & (p[controls['qvalue_shift']]==.03)
                    & (points[:,0]<p[controls['influence_cutoff']]))
        if transfer_ring and not ((check_transfer_columns and set(selected)<=transfer_columns)
                or (checked_local_transfer and set(selected)<=local_transfer_columns)
                or (checked_effective_transfer and set(selected)<=effective_columns)
                or (checked_br_transfer and set(selected)<=br_transfer_columns)
                or (grouped_br and set(selected)<=set(ff))):
            return False
        if axial=='ZExp' and (kmax!=4 or not q4):
            return False
        if finite_history:
            if check_finite_sf2d_onshell:
                # The explicit history weights and OnShell state law do
                # not depend on the conventional form-factor coordinates.
                # Radius and cutoff are locally zero on this ordinary,
                # nonlocal branch; preserve them in the complete checked set.
                if not set(selected)<=set(ff)|{selected_r0,controls['influence_cutoff']}:
                    return False
            elif (not (check_finite_history or check_finite_sf2d_above) or not set(selected)<=
                    finite_history_fields|set(ff)|medium_table_keys|above_keys):
                return False
        moving = set(selected)-set(ff)
        if not moving <= (medium_keys | above_keys | set(histogram_fields) |
                          finite_history_fields | set(transfer_tables) | set(effective_fields) |
                          br_endpoint_columns | br_cutoff_columns | local_inactive | local_shape):
            return False
        if grouped_br:
            if not set(selected) <= set(ff):
                return False
            live = resolved_nuclear.rebind(p)
            regular = ((p['elastic::AnomMagnMoment-P'] != 0.) & (p['elastic::EL-Mv'] > 0.)
                       & (p['axial::QEL-Ma'] > 0.) & (p['QEL-CC-XSecScale'] > 0.)
                       & (live.parameters.removal >= 0.))
            if 'elastic::BBA03-Q2Max' in ff:
                # With nonnegative removal, E' <= E, hence the effective
                # spacelike Q² never exceeds 4 E². Bound every denominator
                # in the Bernstein basis over the interval where it is used.
                cut = p['elastic::BBA03-Q2Max']
                upper = 4.*points[:,0]**2
                regular &= (cut > 0.) & (p['elastic::BBA03-Gen-b'] >= 0.)
                for group in ('Gep','Gmp','Gmn'):
                    end = jnp.minimum(cut,upper) if group == 'Gep' else upper
                    coeffs = [p[f'elastic::BBA03-{group}-a{2*j}'] * end**j for j in range(1,7)]
                    bounds = [1.+sum(math.comb(k,j)/math.comb(6,j)*coeffs[j-1]
                                     for j in range(1,k+1)) for k in range(1,7)]
                    regular &= jnp.all(jnp.stack(bounds)>0.,axis=0)
            else:
                regular &= p['elastic::Galster-Gen-p'] >= 0.
            return regular & (points[:,0] > 0.) & (points[:,0] < p[controls['influence_cutoff']])
        if grouped_owners:
            if grouped_held and set(selected)<=set(ff):
                return ((p['elastic::AnomMagnMoment-P']!=0.)
                        & (p['axial::QEL-Ma']>0.) & (points[:,0]==1.))
            return set(selected)<= {'CabibboAngle','QEL-CC-XSecScale'}
        regular=p['AnomMagnMoment-P']!=0.
        for family in ('Gep','Gmp'):
            regular &= jnp.all(jnp.array([p[f'BBA07-{family}-b{i}'] for i in range(1,4)])>0.)
        for key in medium_table_keys:
            regular &= p[key]>0.
        if axial=='ZExp':
            regular &= (p['QEL-Tcut']>0.)&(p['QEL-T0']<p['QEL-Tcut'])
        else:
            regular &= p['QEL-Ma']>0.
        if check_finite_sf2d_above:
            regular &= points[:,0]>p[controls['influence_cutoff']]
        if (check_finite_history or check_finite_sf2d_above) and set(selected)&medium_table_keys:
            first=p[bindings[selected_cell(lindhard_name,True)]]
            second=p[bindings[selected_cell(lindhard_name,False)]]
            average=(physics['initial_mass']+physics['final_mass'])/2
            if check_finite_sf2d_above:
                # This owner resets accepted and retained prior momenta to
                # zero after its single draw; removal remains in the rate.
                maximum=jnp.asarray(0.)
            else:
                current=resolved_nuclear.rebind(p)
                prior_size=jnp.linalg.norm(jnp.asarray(prior_momentum))
                maximum=jnp.maximum(current.parameters.cutoff,prior_size)
                maximum=jnp.where(points[:,0]>p[controls['influence_cutoff']],0.,maximum)
            # For this nu-C12 finite SF1d profile all initial momenta are
            # below first. At d<=2*first the lower equal-mass Lindhard face
            # is nonpositive. At larger d its spare margin is bounded below
            # by (first-maximum)*first/E_F. The neutron/proton mass correction
            # lowers omega by at most mi-mf; the upper face only loosens.
            # This strict margin proves first-Fermi inactivity for the
            # accepted component and explicit prior. Positive native
            # imaginary tolerance only enlarges the supported interval.
            margin=(first-maximum)*first/jnp.hypot(average,first)
            mass_gap=physics['initial_mass']-physics['final_mass']
            second_gap=jnp.hypot(average,second)-jnp.hypot(average,first)
            regular &= ((first>maximum) & (mass_gap>=0.) & (margin>mass_gap)
                        & (jnp.abs(second_gap)<2*jnp.pi*nieves_provider.NATIVE_SMALL**1.5/average**2))
        if checked_local_transfer:
            current=resolved_nuclear.rebind(p)
            vertex=nuclear_vertex_policy.realistic_envelope(p[selected_r0],nucleus)
            qkey=controls['qvalue_shift']
            end = 3*p[selected_r0]*nucleus.a**(1/3)
            fk = nuclear_general.local_fermi_momentum(end,nucleus,hbarc=hbarc)
            atom = nuclear_general.local_empty_histogram(current.parameters.momentum,fk,current.spec)
            shift = p[qkey] if qkey is not None else 0.
            shift_valid = (jnp.isfinite(shift)&(shift>-1.) if qkey in local_shift and qkey in selected
                           else (qkey is not None and shift==.03))
            removal_valid = (current.parameters.removal>0. if set(selected)&local_removal
                             else current.parameters.removal>=0.)
            return (regular & vertex.valid & ~vertex.clipped & atom
                    & (current.parameters.momentum.src_fraction==0.)
                    & removal_valid
                    & (p['QEL-CC-XSecScale']>0.)
                    & shift_valid
                    & (points[:,0]<p[controls['influence_cutoff']]))
        if checked_effective_transfer:
            current=resolved_nuclear.rebind(p)
            parameters=current.parameters
            source=nuclear_effective.histogram(parameters,current.spec)
            fills=nuclear_general._native_fill_grid(jnp.asarray(parameters.pmax),current.spec.histogram)
            occupied=(fills>0.)&(fills<=parameters.cutoff)&(fills<parameters.pmax)
            smooth=jnp.all(~occupied | (source.masses>0.))
            smooth &= regular_histogram_fermi(p,effective_fermi,selected)
            return regular & smooth & (points[:,0]<p[controls['influence_cutoff']])
        if checked_br_transfer:
            return (regular & regular_histogram_fermi(p,br_fermi,selected)
                    & (points[:,0]<p[controls['influence_cutoff']]))
        if transfer_ring:
            first,second=(p[key] for key in transfer_tables)
            average=(physics['initial_mass']+physics['final_mass'])/2
            gap=jnp.hypot(average,second)-jnp.hypot(average,first)
            small=nieves_provider.NATIVE_SMALL
            # Bound q0>0 and d>sqrt(small) keep the second-Fermi
            # inequality inactive in this open, verified neighborhood.
            return (regular & (first>0.) & (second>0.)
                    & (jnp.abs(gap)<2*jnp.pi*small**1.5/average**2)
                    & (points[:,0]<p[controls['influence_cutoff']]))
        if moving and need_child and not (histogram_fields and moving<=set(histogram_fields)):
            above = points[:,0] > p[controls['influence_cutoff']]
            if (check_finite_sf2d_onshell
                    and moving<={selected_r0,controls['influence_cutoff']}):
                regular &= points[:,0] < p[controls['influence_cutoff']]
            elif (endpoint_vertex and moving=={selected_r0}
                    and (not tied_coulomb_r0 or joint_r0_supported)):
                smooth = jnp.isfinite(p[selected_r0]) & (p[selected_r0]>0.)
                if config.vertex_method=='density':
                    envelope = nuclear_vertex_policy.realistic_envelope(p[selected_r0],nucleus)
                    smooth &= envelope.valid & ~envelope.clipped
                regular &= above | smooth
            else:
                regular &= above | check_finite_ordinary
        return regular

    def boundary(p, _, selected):
        scale='QEL-CC-XSecScale'
        tie = (p[scale]==0.) if scale in selected else False
        cc = controls['coulomb_scale']
        if cc in selected:
            tie |= p[cc]==0.
        for key in set(selected)&removal_keys:
            tie |= p[key]==0.
        if set(selected)&finite_history_fields:
            current=resolved_nuclear.rebind(p)
            tie |= sf1d.cutoff_boundary(resolved_nuclear.assets,current.parameters,current.spec)
        if checked_local_transfer:
            local_fields={item.field for item in resolved_nuclear.parameter_fields
                          if item.coordinate in selected}
            if local_fields & {'pmax','src_fraction'}:
                current=resolved_nuclear.rebind(p).parameters.momentum
                if 'pmax' in local_fields:
                    bins=current.pmax*1000.
                    tie |= jnp.abs(bins-jnp.round(bins))<1e-9
                    if set(selected)&local_shape:
                        local=resolved_nuclear.rebind(p)
                        edge=3*p[selected_r0]*nucleus.a**(1/3)
                        kf_edge=nuclear_general.local_fermi_momentum(edge,nucleus,hbarc=hbarc)
                        _,maximum=binding_domain._local_fermi_range(nucleus,edge,hbarc)
                        fills=nuclear_general._native_fill_grid(jnp.asarray(current.pmax),local.spec)[1:]
                        tie |= jnp.any((fills==maximum)|(fills==kf_edge))
                if 'src_fraction' in local_fields:
                    tie |= (current.src_fraction==0.) | (current.src_fraction==1.)
        if checked_effective_transfer and set(selected)&set(effective_fields):
            current=resolved_nuclear.rebind(p)
            parameters=nuclear_effective.Parameters(*(float(x) for x in current.parameters))
            try:
                nuclear_effective.derivative_domain(parameters,current.spec,
                    {effective_fields[name] for name in selected if name in effective_fields})
            except ValueError:
                tie |= True
        geometry={histogram_fields[name] for name in selected if name in histogram_fields}-{'removal'}
        if checked_br_transfer:
            if set(selected)&br_endpoint_columns:
                geometry.add('pmax')
            if set(selected)&br_cutoff_columns:
                geometry.add('cutoff')
            if (br_fermi and br_fermi[0] in selected
                    and not (child.flags['use_parametrization'] and nucleus.a>=6)):
                geometry.add('kf')
        if geometry:
            current=resolved_nuclear.rebind(p)
            table=resolved_nuclear.rebind_tables(p)[resolved_nuclear.table_name]
            kf,_=nuclear_map.fermi_momenta(current,0.,table)
            parameters=nuclear_general.BRParameters(*(float(x) for x in current.parameters.momentum))
            try:
                nuclear_general.derivative_domain(parameters,float(kf),current.spec,geometry)
            except ValueError:
                tie |= True
        return tie

    adapter = compile_prediction(spec,interaction=interaction,observable=observable,coordinates=coords,
        measure=total.BIN_MEASURE if observable==LEPTON_BIN else total.MEASURE,
        fine=operator(rules[1]),coarse=operator(rules[0]),numerics=numerical,
        free_parameters=free_parameters,registry=tuple(parameter(k) for k in spec['parameters']),
        sequential_rows=True,available=available,boundary=boundary,
        parameter_validator=None if resolved_nuclear is None else resolved_nuclear.validate_parameters)
    if 'local_signed_moving_rule' in spec:
        if (resolved_nuclear is None or not need_child or observable != TOTAL
                or finite_history or grouped_owners or axial != 'Dipole' or correction_rules is not None
                or any(key in spec for key in ('local_correlated_rule', 'local_signed_reset_rule',
                                               'local_mb_reset_rule'))):
            raise ValueError('Expected the standalone signed moving owning profile')
        from .nieves_signed_moving import compile_signed_moving
        return compile_signed_moving(adapter, manifest=spec, resolved=resolved_nuclear, apply_ff=apply_ff,
            template=template, spec=profile, config=config, controls=controls, physics=physics, hbarc=hbarc)
    if 'local_signed_reset_rule' in spec:
        if (resolved_nuclear is None or not need_child or observable != TOTAL or
                finite_history or grouped_owners or axial != 'Dipole' or correction_rules is not None
                or 'local_correlated_rule' in spec or 'local_mb_reset_rule' in spec):
            raise ValueError('Expected an independent deterministic signed owning profile')
        from .nieves_signed_reset import compile_retained_signed
        return compile_retained_signed(adapter, declaration=spec['local_signed_reset_rule'],
            resolved=resolved_nuclear, apply_ff=apply_ff, template=template,
            spec=profile, config=config, controls=controls, physics=physics, hbarc=hbarc,
            angular_rules=rules)
    if 'local_mb_reset_rule' in spec:
        if (resolved_nuclear is None or not need_child or observable != TOTAL or
                finite_history or grouped_owners or axial != 'Dipole' or correction_rules is not None or
                'local_correlated_rule' in spec):
            raise ValueError('Expected an independent MB retained-removal owning profile')
        from .nieves_mb_reset import compile_retained_mb
        return compile_retained_mb(adapter, declaration=spec['local_mb_reset_rule'],
            resolved=resolved_nuclear, apply_ff=apply_ff, template=template,
            spec=profile, config=config, controls=controls, physics=physics, hbarc=hbarc,
            angular_rules=rules)
    if 'local_correlated_rule' in spec:
        if resolved_nuclear is None or not need_child or observable != TOTAL or finite_history or grouped_owners or axial != 'Dipole' or correction_rules is not None:
            raise ValueError('Correlated response profile requires the ordinary default-provider owning total')
        from .nieves_correlated_pieces import compile_correlated_profile
        return compile_correlated_profile(adapter, declaration=spec['local_correlated_rule'],
            manifest=spec, resolved=resolved_nuclear, apply_ff=apply_ff, template=template,
            spec=profile, config=config, controls=controls, physics=physics, hbarc=hbarc)
    if bin_edges is not None:
        from .nieves_coulomb_response import compile_bin_correction
        return compile_bin_correction(adapter, spec, resolved_nuclear, correction_rules,
                                      bin_edges, config, rules, controls)
    if correction_rules is not None:
        from functools import partial
        from .nieves_local_coulomb_operators import CoulombCorrectionPiece, with_local_coulomb_correction
        from ..models import nuclear_nieves_local_coulomb as local_coulomb

        front,piece,atom,orders=correction_rules
        scan_rules=dict(zip(('coarse','fine'),orders,strict=True))
        scale_key=controls['coulomb_scale']
        shift_key=controls['qvalue_shift']
        common={key:physics[key] for key in (
            'gf','pion_mass','q2_min','initial_mass','final_mass','lepton_mass')}

        def state_controls(parameters, scale):
            potential=nuclear_coulomb.Parameters(
                parameters[controls['coulomb_r0']] if controls['coulomb_r0'] is not None else 1.4,
                scale,alpha,hbarc)
            return total.Controls(parameters[selected_r0],parameters[controls['influence_cutoff']],potential)

        @partial(jax.jit,static_argnames=('rule_name','width'))
        def correction_piece(parameters, points, rule_name, start, width):
            local=resolved_nuclear.rebind(parameters)
            radial,head,momentum,el,d,scan,potential=scan_rules[rule_name]

            def point(row):
                def evaluate(scale):
                    result=local_coulomb.radial_correction(apply_ff(parameters),template,profile,row[0],local,
                        config=config,controls=state_controls(parameters,scale),atom_rule=atom,
                        momentum_order=momentum,transfer_orders=(el,d,scan),potential_order=potential,
                        radial_orders=(radial,head),front_shells=front,
                        relative_q_shift=parameters[shift_key],_radius_part=(start,width),
                        scale_only=True,**common)
                    return result.value,(result.status,result.derivative_boundary)

                def ordinary():
                    scale=jnp.asarray(parameters[scale_key])
                    value,column,(status,tie)=jax.jvp(evaluate,(scale,),(jnp.ones_like(scale),),has_aux=True)
                    gradient=jnp.where(status<=Status.PHYSICAL_ZERO,
                        jnp.where(tie,Status.UNDEFINED_DERIVATIVE,status),status)
                    return CoulombCorrectionPiece(value,column,status,gradient)

                def outside():
                    return CoulombCorrectionPiece(jnp.asarray(jnp.nan),jnp.asarray(jnp.nan),
                                                  Status.UNSUPPORTED,Status.UNSUPPORTED)

                return jax.lax.cond(row[0]<parameters[controls['influence_cutoff']],ordinary,outside)

            return jax.lax.map(point,points)

        nominal=spec['parameters']
        default_state=state_controls(nominal,nominal[scale_key])
        sizes=tuple(jax.eval_shape(lambda:local_coulomb.correction_vertex_rule(
            child,default_state,config,common['initial_mass'],front_shells=front,
            order=axis[0],front_order=axis[1]).radius).shape[0]
              for axis in orders)

        def correction(parameters, points, rule_name, start, stop):
            return correction_piece(parameters,points,rule_name,jnp.asarray(start),stop-start)

        return with_local_coulomb_correction(adapter,coulomb_coordinate=scale_key,
            correction_kernel=correction,correction_sizes=sizes,piece_size=piece)
    held_rpa_coulomb = (medium_supported and not config.average_over_nucleons and
                        config.do_rpa and config.do_coulomb and config.pauli_local and
                        not config.lindhard_local and do_pauli and binding=='UseNuclearModel')
    if checked_effective_transfer:
        from .nieves_histogram_operators import with_fixed_bin_columns
        from ..models import nuclear_nieves_histogram_transfer as transfer_histogram

        @jax.jit
        def shape_kernel(p, points):
            current=resolved_nuclear.rebind(p)
            coordinates=tuple(effective_shape)
            center=jnp.asarray([p[key] for key in coordinates])
            def probability(x):
                live=resolved_nuclear.rebind(dict(p,**dict(zip(coordinates,x,strict=True))))
                return nuclear_effective.histogram(live.parameters,live.spec).masses
            weights=jax.jacfwd(probability)(center)
            tables=resolved_nuclear.rebind_tables(p)
            def at(row, rule):
                def project(child):
                    return transfer_histogram.expectation(apply_ff(p),template,profile,row[0],
                        child,radius=0.,rule=rule,state_table=tables[resolved_nuclear.table_name],
                        lindhard_table=tables[lindhard_name],_include_conditionals=True,
                        averaged_tensor=config.use_averaged_tensor,
                        _exact_momentum_endpoint=effective_pmax is not None,hbarc=hbarc,**physics)

                if effective_pmax is None:
                    value,conditional=project(current)
                    return conditional @ weights, value.value_status[0]<=Status.PHYSICAL_ZERO

                def moving(cap):
                    live=resolved_nuclear.rebind(dict(p,**{effective_pmax:cap}))
                    value,conditional=project(live)
                    good = value.gradient_status[0]!=Status.UNDEFINED_DERIVATIVE
                    good &= value.value_status[0]<=Status.PHYSICAL_ZERO
                    return value.total,(conditional,good)

                _,geometry,(conditional,good)=jax.jvp(
                    moving,(p[effective_pmax],),(jnp.asarray(1.),),has_aux=True)
                return jnp.concatenate((conditional @ weights,jnp.atleast_1d(geometry))),good
            low,valid_low=jax.lax.map(lambda row:at(row,rules[0]),points)
            high,valid_high=jax.lax.map(lambda row:at(row,rules[1]),points)
            return low,high,valid_low&valid_high

        return with_fixed_bin_columns(adapter,coordinates=effective_fields,kernel=shape_kernel,
            amplitude_coordinates=tuple(ff)+effective_fermi+tuple(sorted(effective_binding)),
            inactive_branch_coordinates=(selected_r0,controls['influence_cutoff']))
    if checked_local_transfer:
        from types import SimpleNamespace
        from .nieves_local_vertex_operators import with_local_vertex_columns
        from ..models.nuclear_qel_radial_boundary import vertex_normalization

        @jax.jit
        def endpoint_kernel(p, points):
            local = resolved_nuclear.rebind(p)
            shift = p[controls['qvalue_shift']]
            speed = 3*nucleus.a**(1/3)
            edge = p[selected_r0]*speed
            fk = nuclear_general.local_fermi_momentum(edge,nucleus,hbarc=hbarc)
            bound = template._replace(momentum=jnp.zeros(3),removal=local.parameters.removal,pauli_kf=fk)
            norm = vertex_normalization(nucleus,SimpleNamespace(method='density'),edge)
            factor = edge*edge*nuclear_general.density(edge,nucleus)*speed/norm

            def at(row, rule):
                return total.angular_integral(apply_ff(p),bound,profile,row[0],
                    radius=edge,potential=0.,relative_q_shift=shift,config=config,
                    rule=rule,hbarc=hbarc,**physics)

            coarse = jax.lax.map(lambda row:at(row,rules[0]),points)
            fine = jax.lax.map(lambda row:at(row,rules[1]),points)
            valid = ((fine.value_status[:,0]<=Status.PHYSICAL_ZERO)
                     & (coarse.value_status[:,0]<=Status.PHYSICAL_ZERO)
                     & jnp.isfinite(factor)&(factor>0.))
            return fine.values[:,0],coarse.values[:,0],factor,valid

        shape_key = next(iter(local_shape),'')
        shape_column = None
        if shape_key and (free_parameters is None or shape_key in free_parameters):
            from .nieves_local_shape import momentum_shape_kernel
            shape_column = momentum_shape_kernel(coordinate=shape_key,parameters=spec['parameters'],
                resolved=resolved_nuclear,apply_ff=apply_ff,template=template,spec=profile,
                config=config,rules=rules,radius_coordinate=selected_r0,
                shift_coordinate=controls['qvalue_shift'],hbarc=hbarc,physics=physics)
        return with_local_vertex_columns(adapter,vertex_coordinate=selected_r0,
                                         endpoint_kernel=endpoint_kernel,
                                         amplitude_coordinates=tuple(ff)+tuple(sorted(local_shift|local_removal)),
                                         inactive_branch_coordinates=sorted(local_inactive),
                                         shape_coordinate=shape_key if shape_column is not None else '',
                                         shape_kernel=shape_column)
    if check_finite_reset_scale or (grouped_br and adapter.free_parameters == ('QEL-CC-XSecScale',)):
        # The rate scale multiplies the complete checked integral. The
        # exact amplitude operator reuses its value and positive scale.
        from .nieves_histogram_operators import with_fixed_bin_columns
        return with_fixed_bin_columns(adapter, coordinates=(), kernel=None,
                                      amplitude_coordinates=adapter.free_parameters)
    bounded_columns = (check_transfer_columns or check_finite_sf2d_onshell
                       or check_finite_history or check_finite_sf2d_above or checked_br_transfer
                       or grouped_held or grouped_br)
    return (with_yield_scaled_derivatives(adapter,transpose_from_jacobian=bounded_columns,
                                         forward_column_batch_size=4 if bounded_columns else 0)
            if histogram_fields or held_rpa_coulomb or check_finite_history
            or bounded_columns else adapter)
