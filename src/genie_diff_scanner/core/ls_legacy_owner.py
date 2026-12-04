"""Portable old Llewellyn-Smith nuclear owning total and held Q² rate."""
import math

import jax
import jax.numpy as jnp

from .compiled import Numerics
from .contracts import Current, Interaction, Measure, Parameter, Prediction, Status
from .free_ccqe import CONSTANTS, _grouped_provider
from .nuclear_elastic import _STATE_COORDINATES, _asset
from .nuclear_input import resolve_nuclear
from .prediction_adapter import compile_prediction
from .nuclear_elastic_total_adapter import (
    _GroupedElasticTotalPrediction as _HistoricalProjectionPrediction, grouped_total_model,
)
from ..assets.nuclear_data import read_spline_bytes
from ..models import nuclear_elastic as elastic, nuclear_general as nuclear, nuclear_qel_legacy as legacy
from ..models import nuclear_effective, nuclear_map, nuclear_radial as radial
from ..models import nuclear_spectral1d_sampler, elastic_outgoing, nuclear_sampler_history
from ..models import nuclear_qel_legacy_contacts as legacy_contacts
from ..numerics.moving_boundary import gauss_legendre

RADIUS = 'NUCL-R0'
CUTOFF = 'IntegralNuclearInfluenceCutoffEnergy'
OWNER = 'legacy_qel_nuclear_expectation'
HELD = 'legacy_qel_fixed_state_dSigma_dQ2'
FINITE_MODELS = {'legacy_qel_sf1d_finite_expectation':'genie::SpectralFunc1d',
                 'legacy_qel_sf2d_finite_expectation':'genie::SpectralFunc'}
RULE_KEYS = ('radius_order','momentum_order','direction_order','q2_order')
PROJECTIONS = {
    f'legacy_qel_{prefix}_{suffix}': (kind, held, model)
    for prefix,held,model in (
        ('fixed_state',True,None),('nuclear',False,None),
        ('sf1d_finite',False,'genie::SpectralFunc1d'),('sf2d_finite',False,'genie::SpectralFunc'))
    for suffix,kind in (('dSigma_dEprime','density'),('lepton_energy_bin','energy_bin'),
                        ('lepton_energy_angle_bin','angle_bin'))
}
OBSERVABLES = frozenset((OWNER,HELD,*FINITE_MODELS,*PROJECTIONS))



def _grouped_projection_model(model, state_fields, ff_kernels=None):
    return grouped_total_model(model, state_fields, ff_kernels, auxiliary_prediction=False)


def compile_legacy_owner(spec, *, interaction, observable, numerics=None, free_parameters=None, asset_root=None):
    fields = {'schema_version','algorithm','configuration','reference_profile','parameters','selectors',
              'constants','assets','nuclear_input','medium','coarse_rule','fine_rule'}
    if set(spec) != fields or observable not in OBSERVABLES:
        raise ValueError('Exact historical LS owner manifest required')
    if not isinstance(interaction,Interaction):
        raise TypeError('Typed Interaction required')
    target, probe, hit = interaction.target, interaction.probe_pdg, interaction.hit_pdg
    if (target.kind != 'nucleus' or target.A < 2 or interaction.process != 'QEL' or
            interaction.current != Current.CC or abs(probe) not in (12,14,16) or
            hit != (2112 if probe > 0 else 2212)):
        raise NotImplementedError('Historical nuclear LS uses the CC hit species')
    species = nuclear.Target(target.A,target.Z,probe>0)
    resolved = resolve_nuclear(spec['nuclear_input'],target=species,base_dir=asset_root)
    options = dict(spec['selectors'])
    selected_integrator = options.pop('XSec-Integrator',None)
    projection,held_projection,finite_model = PROJECTIONS.get(observable,(None,False,None))
    held = observable == HELD or held_projection
    valid_integrators = ('genie::QELXSec/Default',) if not held else (
        'genie::QELXSec/Default','genie::NewQELXSec/Default')
    if selected_integrator not in valid_integrators:
        raise NotImplementedError('Resolved native integrator for the requested historical observable required')
    explicit_average = options.pop('IntegralAverageOverNucleonMomentum',None)
    method = options.pop('vertex_method',None)
    if type(explicit_average) is not bool or method not in ('density','uniform_volume'):
        raise ValueError('Explicit historical momentum averaging and native vertex controls required')
    local_integral = resolved.integral_empty_model_type == 1
    average = not held and (local_integral or explicit_average)
    finite_model = FINITE_MODELS.get(observable,finite_model)
    finite_history = finite_model is not None
    if finite_history and (not average or resolved.child.selection.algorithm.name!=finite_model):
        raise ValueError('Historical finite history requires averaging with the matching selected spectral child')
    if options.pop('form_factor_layout',None) != 'grouped':
        raise ValueError('Explicit grouped historical form-factor parameters required')
    suppression = 'deuterium' if target.A == 2 else 'local' if resolved.global_model_type == 1 else 'table'
    if options.pop('NuclearSuppression',None) != suppression:
        raise ValueError('Suppression must follow the global empty-target nuclear model type')
    constants = dict(spec['constants'])
    hbarc = constants.pop('hbarc',None)
    if (set(constants) != set(CONSTANTS) or type(hbarc) not in (int,float) or hbarc <= 0. or
            not math.isfinite(hbarc) or any(type(v) not in (int,float) or v <= 0. or not math.isfinite(v)
                                            for v in constants.values())):
        raise ValueError('Complete finite positive physical constants required')
    owner = spec['algorithm']+'/'+spec['configuration']
    names, bind_ff, consumers, provider, _ = _grouped_provider(options,target,constants,owner)
    if suppression == 'deuterium':
        assets = spec['assets']
        spline = read_spline_bytes(_asset(assets,asset_root),expected_sha256=assets[0]['sha256'])
    else:
        spline = None
        if spec['assets']:
            raise ValueError('A non-deuterium owner does not read a suppression spline')
    if suppression == 'table' and 'Default' not in resolved.tables_by_name:
        raise ValueError('Native suppression requires the verified Default Fermi table')
    medium = dict(spec['medium'])
    if set(medium) != {'nucleus_mass','remnant_mass'} or any(type(v) not in (int,float) or v <= 0. or not math.isfinite(v)
                                                            for v in medium.values()):
        raise ValueError('Explicit nuclear and PDG ground-state remnant masses required')
    if medium['nucleus_mass'] <= medium['remnant_mass']:
        raise ValueError('Positive bound-state daughter mass deficit required')
    coarse_rule, fine_rule = (dict(spec[section]) for section in ('coarse_rule','fine_rule'))
    for rule in (coarse_rule,fine_rule):
        if set(rule) != set(RULE_KEYS) or any(type(n) is not int or n < 2 for n in rule.values()):
            raise ValueError('Explicit historical quadrature orders required')
    if any(fine_rule[k]<coarse_rule[k] for k in RULE_KEYS) or fine_rule==coarse_rule:
        raise ValueError('Historical fine rule must refine the coarse rule')

    values = spec['parameters']
    controls = set(resolved.parameter_defaults) | {RADIUS,CUTOFF}
    if (set(resolved.parameter_defaults) & {RADIUS,CUTOFF} or controls & set(names) or set(values) != controls | set(names) or
            any(values[k] != v for k,v in resolved.parameter_defaults.items())):
        raise ValueError('Exact distinct resolved historical owner parameters required')
    mass_keys = ('neutron_mass_GeV','proton_mass_GeV') if probe>0 else ('proton_mass_GeV','neutron_mass_GeV')
    mass,recoil = [constants[key] for key in mass_keys]
    lepton = constants[{12:'electron',14:'muon',16:'tau'}[abs(probe)]+'_mass_GeV']
    profile = elastic.Profile(species,probe,suppression,mass,lepton,constants['q2_min_GeV2'],
                              constants['fermi_constant_GeV_minus2'],cc_recoil_mass=recoil)
    registry = {}
    for key,(algorithm,source) in consumers.items():
        inactive = key == 'axial::QEL-E0' and target.A <= 2
        registry[key] = Parameter(algorithm,'resolved XML',source,activity='inactive' if inactive else 'active')
    child_name = resolved.child.selection.algorithm.name
    spectral_reset=resolved.child.flags.get('native_missing_target_reset',False)
    local_child = child_name == 'genie::LocalFGM'
    local_radius = local_child or suppression == 'local'
    local_shape = average and local_child
    local_fields = {'pmax','cutoff','src_fraction'}
    if local_shape and resolved.child.flags['force_positive'] and resolved.child.flags['momentum_dependent']:
        local_fields.add('removal')
    radius_activity = 'active' if average and local_radius else 'inactive'
    registry[RADIUS] = Parameter('genie::VertexGenerator/Default','resolved XML',RADIUS,
                                activity=radius_activity,units='fm')
    local_columns = {RADIUS:{'r0'}} if local_shape else {}
    br_columns = {}
    effective_columns = {}
    spectral_columns = {}
    suppression_columns = set()
    suppression_cells = set()
    generation_cell = None
    if child_name == 'genie::FGMBodekRitchie' and average and (
            not resolved.child.flags['use_parametrization'] or target.A < 6):
        _, key = nuclear.table_fermi_momentum(resolved.table,species)
        generation_cell = resolved.table_name,key,species.neutron
    if suppression == 'table':
        for neutron in (False,True):
            _, key = nuclear.table_fermi_momentum(resolved.tables_by_name['Default'],species,neutron=neutron)
            suppression_cells.add(('Default',key,neutron))
    active_cells = suppression_cells if generation_cell is None else suppression_cells | {generation_cell}
    declared_cells = {(field.table,field.pdg,field.neutron) for field in resolved.table_fields}
    if active_cells-declared_cells:
        raise ValueError('Every consumed historical LS Fermi table XML cell requires an explicit live binding')
    if observable != HELD:
        active_axes = {'q2_order'}
        if average:
            if not spectral_reset:
                active_axes.update(('momentum_order','direction_order'))
            if local_radius:
                active_axes.add('radius_order')
        if not any(fine_rule[key]>coarse_rule[key] for key in active_axes):
            raise ValueError('Refine at least one active historical LS quadrature axis')
    registry[CUTOFF] = Parameter(owner,'resolved XML',CUTOFF,units='GeV',
                                activity='active' if average and not local_integral else 'inactive')
    for key in resolved.parameter_defaults:
        fields = tuple(f for f in resolved.parameter_fields if f.coordinate==key)
        cells = tuple(f for f in resolved.table_fields if f.coordinate==key)
        leaves = {f.field for f in fields}
        addresses = {(f.table,f.pdg,f.neutron) for f in cells}
        shape = set()
        if average:
            if child_name == 'genie::FGMBodekRitchie':
                shape = leaves & {'pmax','cutoff'}
                if generation_cell in addresses:
                    shape.add('kf')
                if shape:
                    br_columns[key] = shape
            elif local_shape:
                shape = leaves & local_fields
                if shape:
                    local_columns[key] = shape
            elif child_name == 'genie::EffectiveSF':
                shape = leaves & {*nuclear_effective.SHAPE_KEYS,'pmax','cutoff'}
                if shape:
                    effective_columns[key] = shape
            elif (child_name=='genie::SpectralFunc1d' and not spectral_reset and
                  resolved.child.spec.use_rfg_cutoff):
                shape = leaves & {'cutoff'}
                if shape:
                    spectral_columns[key] = shape
        if addresses & suppression_cells:
            suppression_columns.add(key)
        activity = 'active' if shape or key in suppression_columns else 'inactive'
        if fields:
            source = fields[0]
            registry[key] = Parameter(source.algorithm.name+'/'+source.algorithm.config,'resolved XML',source.xml_key,
                                      activity=activity,units=source.unit)
        else:
            cell = cells[0]
            registry[key] = Parameter('genie::FermiMomentumTablePool','FermiMomentumTable/'+cell.table,
                                      f'{"n" if cell.neutron else "p"}@Pdg={cell.pdg}',activity=activity,units='GeV')

    def prepare(p,row):
        state = elastic.from_lab(row[0],row[1:5],row[5],lepton_mass=0.)
        rates = bind_ff(p)
        tables = resolved.rebind_tables(p)
        opts = {'form_factors':provider,'hbarc':hbarc}
        if suppression == 'deuterium':
            opts['deuterium_table'] = spline
        elif suppression == 'table':
            target_final = nuclear.Target(target.A,target.Z,not species.neutron)
            opts.update(fermi_momentum=nuclear.table_fermi_momentum(tables['Default'],species)[0],
                        final_fermi_momentum=nuclear.table_fermi_momentum(tables['Default'],target_final)[0])
        return state,rates,opts,tables[resolved.table_name]

    def pack(result):
        return Prediction(jnp.atleast_1d(result.value),jnp.atleast_1d(result.value_status),
                          jnp.atleast_1d(result.gradient_status),jnp.full((1,),jnp.nan))

    def point(p,row):
        state,rates,options,_ = prepare(p,row)
        return pack(elastic.differential(rates,state,row[-1],profile,**options))

    def projection_callbacks(rates,options,row,rule):
        beam = row[0]
        outgoing = row[6] if projection == 'density' else None
        lower,upper = (row[6],row[7]) if projection != 'density' else (None,None)
        angles = (row[8],row[9]) if projection == 'angle_bin' else (-1.,1.)
        energies = (outgoing,) if projection == 'density' else (lower,upper)
        transfer = gauss_legendre(rule['q2_order'])
        valid = jnp.isfinite(beam) & (beam>0.)
        if projection == 'density':
            valid &= jnp.isfinite(outgoing) & (outgoing>=0.)
        else:
            valid &= (jnp.isfinite(lower) & jnp.isfinite(upper) & (lower>=0.) & (lower<=upper)
                      & jnp.isfinite(angles[0]) & jnp.isfinite(angles[1])
                      & (angles[0]>=-1.) & (angles[1]<=1.) & (angles[0]<=angles[1]))

        def transfer_contacts(outgoing):
            final = elastic_outgoing._positive_root((outgoing-lepton)*(outgoing+lepton))
            return jnp.array([2.*beam*outgoing-lepton**2-2.*beam*final*c for c in angles])

        def extra_contacts(radius,invariant_mass=None):
            # Suppression contacts depend on the actual moving hit invariant mass.
            # In the momentum rule that mass is itself live: only fixed provider
            # cuts are supplied there; the exact q rule retains all suppression cuts.
            contacts = (jnp.array([3e-5,.20]) if profile.suppression=='deuterium' else
                        jnp.empty((0,),dtype=jnp.float64))
            if invariant_mass is not None:
                representative = elastic.State(beam,invariant_mass,radius,beam)
                contacts = elastic.suppression_transfer_joins(representative,profile,options)
            if hasattr(provider,'transfer_boundaries'):
                contacts = jnp.concatenate((contacts,jnp.asarray(provider.transfer_boundaries(rates))))
            return contacts

        def response(hit,radius):
            state = elastic.from_lab(beam,hit,radius,lepton_mass=0.)
            geometry = elastic_outgoing.geometry(beam,hit,0.,lepton,recoil)
            if projection == 'density':
                result = elastic.outgoing_energy_density(rates,state,profile,geometry,outgoing,transfer,**options)
                center_of_mass = jnp.all(hit[:3]+jnp.array([0.,0.,beam])==0.)
                qlow,qhigh,_,above=elastic.limits(state,profile)
                unsupported = valid & geometry.valid & center_of_mass & above & (qhigh>qlow)
                result = result._replace(value=jnp.where(unsupported,jnp.nan,result.value),
                    value_status=jnp.where(unsupported,Status.UNSUPPORTED,result.value_status),
                    gradient_status=jnp.where(unsupported,Status.UNSUPPORTED,result.gradient_status))
            else:
                if projection == 'angle_bin':
                    fraction,joins = elastic_outgoing.massive_energy_angle_bin(geometry,beam,lepton,
                        lower,upper,*angles,incident_mass=0.)
                else:
                    fraction = lambda q:geometry.energy_bin_fraction(q,lower,upper)
                    joins = geometry.energy_bin_joins(lower,upper)
                def projected():
                    qlow,qhigh=geometry.q2_bounds
                    return elastic.integral(rates,state,profile,transfer,lower=qlow,upper=qhigh,
                        projection=fraction,projection_joins=joins,open_kinematic_quadrature=True,**options)
                # On this open margin every physical final lepton lies inside
                # the bin: ml <= Eprime <= E+Ehit-Mrecoil. Use the identical
                # historical Q2 measure, avoiding an unnecessary endpoint map.
                complete=(lower<lepton)&(upper>beam+hit[3]-recoil)&(angles[0]==-1.)&(angles[1]==1.)
                result=jax.lax.cond(complete,
                    lambda:elastic.integral(rates,state,profile,transfer,**options),projected)
                # A degenerate bin has zero measure, including when two
                # independently transformed angular edges differ by an ulp.
                empty = ((lower == upper) | (angles[0] == angles[1])) & (
                    result.value_status <= Status.PHYSICAL_ZERO)
                result = result._replace(value=jnp.where(empty,0.,result.value),
                    value_status=jnp.where(empty,Status.PHYSICAL_ZERO,result.value_status),
                    gradient_status=jnp.where(empty,Status.PHYSICAL_ZERO,result.gradient_status))
            return legacy._valid_result(result,valid & geometry.valid)

        def momentum_contacts(radius):
            extra = extra_contacts(radius)
            nodes = jnp.concatenate(tuple(elastic_outgoing.ground_remnant_energy_density_momentum_joins(
                beam,value,lepton,recoil,medium['nucleus_mass'],medium['remnant_mass'],profile.q2_min,
                q2_contacts=jnp.concatenate((transfer_contacts(value),extra)),incident_mass=0.) for value in energies))
            if profile.suppression not in ('table','local'):
                return nodes
            representative=elastic.State(beam,mass,radius,beam)
            ki,kf=elastic._fermi_momenta(representative,profile,options.get('fermi_momentum'),
                options.get('final_fermi_momentum'),hbarc)
            certificates=tuple(legacy_contacts.ground_remnant_suppression_contacts(
                beam,value,lepton,recoil,medium['nucleus_mass'],medium['remnant_mass'],ki,kf,profile.q2_min)
                for value in energies)
            return legacy_contacts.ContactRule(jnp.concatenate((nodes,*(c.momentum for c in certificates))),
                jnp.all(jnp.stack([c.valid for c in certificates])),jnp.all(jnp.stack([c.regular for c in certificates])))

        def direction_contacts(momentum,hit_energy,invariant_mass,radius,cosine_upper):
            extra = extra_contacts(radius,invariant_mass)
            return jnp.concatenate(tuple(elastic_outgoing.energy_density_direction_joins(
                beam,value,hit_energy,momentum,invariant_mass,lepton,recoil,profile.q2_min,cosine_upper,
                q2_contacts=jnp.concatenate((transfer_contacts(value),extra)),incident_mass=0.) for value in energies))
        return response,momentum_contacts,direction_contacts,valid

    def integrator(rule,skip_fixed_zero_weights=False):
        def at(p,row):
            state,rates,options,table = prepare(p,row)
            child = resolved.rebind(p)
            partition = None
            if average and child.selection.algorithm.name == 'genie::LocalFGM':
                rs = radial.RadialSpec(child.spec,method=method,momentum_dependent=child.flags['momentum_dependent'],
                                       force_positive=child.flags['force_positive'])
                partition = radial.radial_partition(child.parameters.momentum,radial.RadialParameters(p[RADIUS],child.parameters.removal),
                    species,mass,rs,hbarc=hbarc,split_removal_zero=child.flags['use_mb'])
            projected = {}
            valid = jnp.asarray(True)
            if projection is not None:
                response,momentum_contacts,direction_contacts,valid = projection_callbacks(rates,options,row,rule)
                if held:
                    return pack(response(row[1:5],row[5]))
                projected = {'held_hit':row[1:5],'state_response':response,
                             'momentum_boundaries':momentum_contacts,'direction_boundaries':direction_contacts}
            def projected_owner():
                return legacy.old_owner_total(rates,state,profile,child,**medium,
                vertex_r0=p[RADIUS],vertex_method=method,momentum_average=explicit_average,
                integral_model_is_lfg=local_integral,cutoff_energy=p[CUTOFF],radial_boundaries=partition,
                qualify_cutoff_boundary=False,spectral_prior_momentum=row[-3:] if finite_history else None,
                table=table,assets=resolved.assets,skip_fixed_zero_weights=skip_fixed_zero_weights,**projected,**rule,**options)
            if projection in ('energy_bin','angle_bin'):
                upper_limit=row[0]+jnp.maximum(medium['nucleus_mass']-medium['remnant_mass'],row[4])-recoil
                full_angles=True if projection=='energy_bin' else (row[8]==-1.)&(row[9]==1.)
                complete=(row[6]<lepton)&(row[7]>upper_limit)&full_angles
                def whole_owner():
                    return legacy.old_owner_total(rates,state,profile,child,**medium,
                    vertex_r0=p[RADIUS],vertex_method=method,momentum_average=explicit_average,
                    integral_model_is_lfg=local_integral,cutoff_energy=p[CUTOFF],radial_boundaries=partition,
                    qualify_cutoff_boundary=False,spectral_prior_momentum=row[-3:] if finite_history else None,
                    table=table,assets=resolved.assets,skip_fixed_zero_weights=skip_fixed_zero_weights,**rule,**options)
                result=jax.lax.cond(complete,whole_owner,projected_owner)
            else:
                result=projected_owner()
            result = legacy._valid_result(result,valid)
            if projection == 'density' and finite_history and not spectral_reset:
                prior = row[-3:]
                if child_name == 'genie::SpectralFunc1d':
                    proposal = nuclear_spectral1d_sampler.proposal_acceptance(resolved.assets,child.parameters,child.spec)
                else:
                    proposal = nuclear_sampler_history.sf2d_proposal_acceptance(resolved.assets)
                draws_attempted = local_integral | (state.rest_energy<p[CUTOFF])
                prior_energy=medium['nucleus_mass']-jnp.hypot(medium['remnant_mass'],jnp.linalg.norm(prior))
                prior_hit=jnp.concatenate((prior,jnp.atleast_1d(prior_energy)))
                prior_state=elastic.from_lab(row[0],prior_hit,0.,lepton_mass=0.)
                prior_low,prior_high,_,prior_above=elastic.limits(prior_state,profile)
                singular_prior = (draws_attempted & jnp.all(prior+jnp.array([0.,0.,row[0]])==0.) &
                    (proposal.probability<1.) & prior_above & (prior_high>prior_low) &
                    (result.value_status<=Status.PHYSICAL_ZERO))
                result = result._replace(value=jnp.where(singular_prior,jnp.nan,result.value),
                    value_status=jnp.where(singular_prior,Status.UNSUPPORTED,result.value_status),
                    gradient_status=jnp.where(singular_prior,Status.UNSUPPORTED,result.gradient_status))
            return pack(result)
        return at

    def boundary(parameters, rows, selected):
        br_fields = {field for name in selected for field in br_columns.get(name,())}
        local_fields = {field for name in selected for field in local_columns.get(name,())}
        effective_fields = {field for name in selected for field in effective_columns.get(name,())}
        spectral_fields = {field for name in selected for field in spectral_columns.get(name,())}
        boundary_rows = jnp.zeros(len(rows),dtype=bool)
        rest = elastic.from_lab(rows[:,0],rows[:,1:5],rows[:,5],lepton_mass=0.).rest_energy
        if average and not local_integral and CUTOFF in selected:
            boundary_rows |= rest==parameters[CUTOFF]
        if set(selected) & suppression_columns:
            table = resolved.rebind_tables(parameters)['Default']
            for neutron in (False,True):
                kf, key = nuclear.table_fermi_momentum(table,species,neutron=neutron)
                address = ('Default',key,neutron)
                if any(field.coordinate in selected and (field.table,field.pdg,field.neutron)==address
                       for field in resolved.table_fields):
                    boundary_rows |= ~jnp.isfinite(kf) | (kf<=0.) | (kf>=.5) | (kf==.25)
        if not (br_fields or local_fields or effective_fields or spectral_fields):
            return boundary_rows
        live = resolved.rebind(parameters)
        try:
            if effective_fields:
                nuclear_effective.derivative_domain(live.parameters,live.spec,effective_fields)
                fills = nuclear._native_fill_grid(live.parameters.pmax,live.spec.histogram)
                interior = (fills>0.) & (fills<=live.parameters.cutoff) & (fills<live.parameters.pmax)
                if not bool(jnp.all(~interior | (nuclear_effective.histogram(live.parameters,live.spec).masses>0.))):
                    raise ValueError('EffectiveSF histogram sign/zero sweep would require support qualification')
            if spectral_fields:
                nuclear_spectral1d_sampler.derivative_domain(resolved.assets,live.parameters,live.spec,
                    spectral_fields,include_removal=False)
            if br_fields:
                tables = resolved.rebind_tables(parameters)
                kf,_ = nuclear_map.fermi_momenta(live,0.,tables[resolved.table_name])
                nuclear.derivative_domain(live.parameters.momentum,kf,live.spec,br_fields)
            if local_fields:
                state = live.parameters
                if 'removal' in local_fields and not state.removal > 0.:
                    raise ValueError('The native removal offset is on its zero clamp')
                rule = radial.RadialSpec(live.spec,method=method,momentum_dependent=live.flags['momentum_dependent'],
                                         force_positive=live.flags['force_positive'])
                profile_at_radius = radial.RadialParameters(parameters[RADIUS],state.removal)
                radial.derivative_domain(state.momentum,profile_at_radius,species,mass,rule,
                    local_fields,hbarc=hbarc,measure_profile='native_accepted_state')
        except ValueError:
            return boundary_rows | local_integral | (rest<parameters[CUTOFF])
        return boundary_rows

    differential = observable == HELD
    density = differential or projection == 'density'
    description = ('Expected old 2000-draw LS estimate with explicit prior spectral momentum' if finite_history else
                   'Old LS QELXSec held response or expectation conditional on successful momentum generation')
    if projection is not None:
        description += '; historical Q2 pushforward with native uniform hit-rest azimuth'
    measure = Measure(('Q2',) if differential else ('Eprime',) if density else (),
                      'GeV^-4' if differential else 'GeV^-3' if density else 'GeV^-2',
                      'per_nucleus',kind='density' if density else 'integral' if projection is not None else 'total',
                      support_description=description)
    coordinates = _STATE_COORDINATES
    if differential:
        coordinates += ('Q2_GeV2',)
    elif projection == 'density':
        coordinates += ('Eprime_GeV',)
    elif projection is not None:
        coordinates += ('Eprime_lower_GeV','Eprime_upper_GeV')
        if projection == 'angle_bin':
            coordinates += ('costheta_lower','costheta_upper')
    if finite_history:
        coordinates += ('prior_px_GeV','prior_py_GeV','prior_pz_GeV')
    model = compile_prediction(spec,interaction=interaction,observable=observable,
        coordinates=coordinates,
        measure=measure,fine=point if differential else integrator(fine_rule),
        coarse=None if differential else integrator(coarse_rule),
        numerics=Numerics(order=16,relative_tolerance=2e-6) if numerics is None else numerics,
        free_parameters=free_parameters,registry=tuple(registry[key] for key in values),
        boundary=boundary,sequential_rows=True,parameter_validator=resolved.validate_parameters)

    state_fields=set(br_columns)|set(local_columns)|set(effective_columns)|set(spectral_columns)|suppression_columns|{RADIUS,CUTOFF}
    if not (average and projection is not None):
        return model
    # The ordinary FF groups cannot alter state weights/geometry. This exact
    # restricted derivative path may skip zero-weight evaluations; nuclear and
    # transfer-cut controls retain the complete live rule and all activation flux.
    def ff_batch(rule):
        point=integrator(rule,skip_fixed_zero_weights=True)
        return jax.jit(lambda p,x:Prediction(*(jnp.swapaxes(v,0,1) for v in jax.lax.map(lambda row:point(p,row),x))))
    return _grouped_projection_model(model,state_fields,(ff_batch(coarse_rule),ff_batch(fine_rule)))
