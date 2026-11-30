"""Checked manifest-backed folds of source-resolved nuclear elastic rates."""
import math

import jax
import jax.numpy as jnp

from .contracts import Measure, Parameter, Status
from .nuclear_input import resolve_nuclear
from .prediction_adapter import PredictionAdapter, compile_prediction, valid_status
from ..models import elastic_outgoing, elastic_quadratic_binding_contacts as quadratic_contacts
from ..models import elastic_lab_transfer, nuclear_binding_domain, nuclear_effective, nuclear_elastic_fold as fold
from ..models import nuclear_radial
from ..models import nuclear_general, nuclear_map, nuclear_radial, nuclear_spectral1d_sampler, nuclear_vertex_cdf
from ..numerics.moving_boundary import gauss_legendre


class _ScalarBinPrediction(PredictionAdapter):
    """Transpose the single forward column of a generated outgoing bin."""

    vjp_method = 'checked_forward_transpose'

    def vjp(self, parameters, points, cotangent):
        fn,selected,coarse = self._selected(parameters,points)
        direction = jnp.ones_like(selected)
        value,column = jax.jvp(fn,(selected,),(direction,))
        cotangent = jnp.asarray(cotangent,dtype=jnp.float64)
        if cotangent.shape!=value.shape or not bool(jnp.all(jnp.isfinite(cotangent))):
            raise ValueError('VJP cotangent must match prediction points')
        other = jax.jvp(coarse,(selected,),(direction,))[1] if coarse is not None else None
        checked = self._checked_derivative(column,other)
        pullback = jnp.atleast_1d(jnp.vdot(checked,cotangent))
        coarse_pullback = jnp.atleast_1d(jnp.vdot(other,cotangent)) if other is not None else None
        return value,self._checked_derivative(pullback,coarse_pullback)


class _PauliBinPrediction(PredictionAdapter):
    """Check every projected column before transposing the full matrix."""

    vjp_method = 'checked_full_forward_transpose'

    def _checked_forward(self, parameters, points):
        fn, selected, coarse = self._selected(parameters, points)
        value = fn(selected)
        matrix = jax.jacfwd(fn)(selected)
        other = jax.jacfwd(coarse)(selected) if coarse is not None else None
        return value, self._checked_derivative(matrix, other), other

    def jvp(self, parameters, points, direction):
        direction = jnp.asarray(direction, dtype=jnp.float64)
        if direction.shape != (len(self.free_parameters),) or not bool(jnp.all(jnp.isfinite(direction))):
            raise ValueError('JVP direction must match selected coordinates')
        value, matrix, other = self._checked_forward(parameters, points)
        tangent = matrix @ direction
        coarse_tangent = other @ direction if other is not None else None
        return value, self._checked_derivative(tangent, coarse_tangent)

    def vjp(self, parameters, points, cotangent):
        cotangent = jnp.asarray(cotangent, dtype=jnp.float64)
        value, matrix, other = self._checked_forward(parameters, points)
        if cotangent.shape != value.shape or not bool(jnp.all(jnp.isfinite(cotangent))):
            raise ValueError('VJP cotangent must match prediction points')
        pullback = cotangent @ matrix
        coarse_pullback = cotangent @ other if other is not None else None
        return value, self._checked_derivative(pullback, coarse_pullback)


class _LocalPauliTotalPrediction(_PauliBinPrediction):
    """Accumulate each full rule's rate, statuses and derivatives in a single call."""

    def _rule_columns(self, rule, p, x):
        kernel = self.prediction_kernel if rule == 'fine' else self.coarse_prediction_kernel
        names = self.free_parameters
        vector = jnp.asarray([p[k] for k in names], dtype=jnp.float64)

        def evaluate(selected):
            parameters = {**p, **dict(zip(names,selected,strict=True))}
            response = kernel(parameters,x)
            return response.total,response

        return jax.jacfwd(evaluate,has_aux=True)(vector)

    def _checked_forward(self, parameters, points):
        p,x = self._validate(parameters,points)
        if self.free_parameters:
            matrix,fine = self._rule_columns('fine',p,x)
            other,coarse = self._rule_columns('coarse',p,x)
            prediction = self._qualify_predictions(fine,coarse,p,x)
        else:
            prediction = self._prediction(p,x)
            matrix = jnp.empty((x.shape[0],0),dtype=jnp.float64)
            other = None
        if not bool(jnp.all(jnp.isfinite(prediction.total)) & jnp.all(valid_status(prediction.gradient_status))):
            raise ValueError('Derivative unavailable for a required component prediction')
        return prediction.total,self._checked_derivative(matrix,other),other

    def jacobian(self, parameters, points):
        return self._checked_forward(parameters,points)[1]


def _declaration(data, profile, resolved):
    if set(data)-{'spectral_history','outgoing_rule','outgoing_chart'} != {'vertex', 'binding', 'medium', 'pauli', 'coarse_rule', 'fine_rule'}:
        raise ValueError('Explicit generated-fold vertex, binding, medium, Pauli and quadrature declarations required')
    vertex = dict(data['vertex'])
    if (set(vertex) != {'algorithm', 'method', 'r0'} or
            vertex['algorithm'] != 'genie::VertexGenerator/Default' or
            vertex['method'] not in ('density', 'uniform_volume') or
            type(vertex['r0']) not in (float, int) or not math.isfinite(vertex['r0']) or vertex['r0'] <= 0):
        raise ValueError('Resolved native volume vertex and positive NUCL-R0 required')
    binding = dict(data['binding'])
    if (set(binding) != {'algorithm', 'KeepHitNuclOnMassShell', 'MomentumDependentErmv'} or
            binding['algorithm'] not in ('genie::FermiMover/Default', 'genie::FermiMover/NucOnShell',
                                         'genie::FermiMover/SRCRecoil') or
            any(type(binding[k]) is not bool for k in ('KeepHitNuclOnMassShell', 'MomentumDependentErmv'))):
        raise ValueError('Explicit native FermiMover binding selectors required')
    medium = dict(data['medium'])
    if (set(medium) != set(fold.Medium._fields) or any(type(v) not in (float, int) or
                                                      not math.isfinite(v) or v <= 0 for v in medium.values())):
        raise ValueError('Complete finite FermiMover physical constants required')
    expected_rule_keys = set(fold.Rule.__dataclass_fields__)
    for rule in (data['coarse_rule'], data['fine_rule']):
        if set(rule) != expected_rule_keys or any(type(v) is not int or v < 2 for v in rule.values()):
            raise ValueError('Every quadrature dimension must have an explicit order of at least two')
    outgoing = data.get('outgoing_rule')
    if 'outgoing_rule' in data and (not isinstance(outgoing,dict) or set(outgoing)!={'coarse','fine'} or
        any(type(n) is not int or n<2 for n in outgoing.values()) or outgoing['coarse']>=outgoing['fine']):
        raise ValueError('Outgoing energy quadrature must have explicit increasing orders of at least two')
    if (any(data['fine_rule'][k] < data['coarse_rule'][k] for k in expected_rule_keys) or
        (outgoing is None and data['fine_rule'] == data['coarse_rule'])):
        raise ValueError('Generated-fold fine rule must refine the coarse rule')
    pauli = data['pauli']
    momentum = None
    if pauli is not None:
        if not profile.assume_free or set(pauli) != {'algorithm', 'hbarc'}:
            raise ValueError('Explicit Pauli provider requires the unsuppressed elementary rate')
        if pauli['algorithm'] != 'genie::PauliBlocker/Default':
            raise ValueError('Unknown PauliBlocker configuration')
        if resolved.global_model_type == 1:
            hbarc = pauli['hbarc']
            if type(hbarc) not in (float, int) or not math.isfinite(hbarc) or hbarc <= 0:
                raise ValueError('Explicit local Pauli momentum does not read a named table')
            momentum = lambda radius, _: nuclear_general.local_fermi_momentum(radius, profile.target, hbarc=hbarc)
        else:
            if pauli['hbarc'] is not None:
                raise ValueError('Named Pauli Fermi table does not use the local hbarc constant')
            def momentum(_, tables):
                return nuclear_general.table_fermi_momentum(tables[resolved.pauli_table_name],profile.target)[0]
    return vertex, binding, fold.Medium(**medium), momentum


def _projected_binding_endpoints(child, momentum, mass, medium, binding):
    """Zero and maximum-momentum hit energies used as outer rule contacts."""
    model = child.selection.algorithm.name
    endpoints = jnp.stack((jnp.zeros_like(momentum),momentum))
    if model=='genie::EffectiveSF':
        return nuclear_effective.initial_energies(child.parameters,endpoints,mass,medium.other_mass,
            medium.nucleus_mass,medium.deuteron_mass,force_momentum_dependent=binding['MomentumDependentErmv']).ravel()
    if binding['MomentumDependentErmv']:
        if child.flags.get('native_missing_target_reset',False):
            return jnp.atleast_1d(mass)
        if model=='genie::SpectralFunc1d' and not child.spec.use_rfg_removal:
            # Additional splits are optional. The correlated spline has a
            # separate full inner partition at every selected outgoing energy.
            return jnp.empty((0,))
        return mass-child.parameters.removal-endpoints**2/(2*(medium.nucleus_mass-mass))
    if binding['KeepHitNuclOnMassShell']:
        return jnp.hypot(mass,endpoints)
    return medium.nucleus_mass-jnp.hypot(medium.remnant_mass,endpoints)


def compile_generated(spec, *, interaction, observable, numerics, free_parameters, asset_root,
                      profile, rate_options, consumers, enhancement=None):
    """Compile the named explicit state fold. Native owning Integral remains separate."""
    if observable not in ('generated_state_total', 'dSigma_dEprime', 'lepton_energy_bin', 'lepton_energy_angle_bin'):
        raise NotImplementedError('Generated state fold exposes a total, outgoing energy density and outgoing-lepton bins')
    resolved = resolve_nuclear(spec['nuclear_input'], target=profile.target, base_dir=asset_root)
    expected_suppression = ('deuterium' if profile.target.a == 2 else
                            'local' if resolved.global_model_type == 1 else 'table')
    if spec['selectors']['NuclearSuppression'] != expected_suppression:
        raise ValueError('Native analytic suppression depends on the global empty-target type')
    vertex, binding, medium, pauli = _declaration(spec['fold'], profile, resolved)
    if profile.suppression == 'table' and 'Default' not in resolved.tables_by_name:
        raise ValueError('Analytic suppression requires the verified Default Fermi table')
    nuisance = dict(resolved.parameter_defaults)
    if 'NUCL-R0' in nuisance or set(nuisance) & set(consumers):
        raise ValueError('Nuclear, vertex and rate XML coordinates must have distinct consumer identities')
    expected = {**nuisance, 'NUCL-R0': vertex['r0']}
    if set(spec['parameters']) != set(expected) | set(consumers) or any(spec['parameters'][k] != v for k,v in expected.items()):
        raise ValueError('Manifest defaults must include the exact resolved nuclear, vertex and rate controls')

    rate_keys = tuple(consumers)
    registry = {key:Parameter(owner,'resolved XML',key,activity='active')
                for key,owner in consumers.items()}
    child = resolved.child
    child_name = child.selection.algorithm.name
    spectral_reset=child.flags.get('native_missing_target_reset',False)
    spectral_history=spec['fold'].get('spectral_history')
    if spectral_history is not None and (spectral_history!='native_prior' or
            child_name not in ('genie::SpectralFunc1d','genie::SpectralFunc')):
        raise ValueError('An explicit native prior requires a selected spectral FermiMover child')
    consumes_radius = child_name == 'genie::LocalFGM' or profile.suppression == 'local' or (
        pauli is not None and resolved.global_model_type == 1)
    owning_total = observable=='generated_state_total'
    independent_projection = (not owning_total and not spectral_reset and not binding['MomentumDependentErmv'] and
                              child_name in ('genie::FGMBodekRitchie','genie::LocalFGM','genie::SpectralFunc','genie::SpectralFunc1d'))
    quadratic_projection = (not owning_total and not spectral_reset and
        (child_name=='genie::EffectiveSF' or (binding['MomentumDependentErmv'] and
        (child_name=='genie::FGMBodekRitchie' or
         (child_name=='genie::SpectralFunc1d' and child.spec.use_rfg_removal)))))
    spline_projection = (not owning_total and not spectral_reset and binding['MomentumDependentErmv'] and
                         child_name=='genie::SpectralFunc1d' and not child.spec.use_rfg_removal)
    supported_projection = independent_projection or quadratic_projection or spline_projection
    local_pauli_args = (child, profile, vertex['method'], resolved.global_model_type == 1,
                        binding['KeepHitNuclOnMassShell'], binding['MomentumDependentErmv'])
    local_pauli_total = (owning_total and pauli is not None and (
        fold.local_massless_pauli_total(*local_pauli_args) or
        fold.local_massive_pauli_total(*local_pauli_args)))
    nonlocal_pauli_total = (owning_total and pauli is not None and fold.nuclear_elastic_vertex_total.eligible(
        child,profile,vertex['method'],resolved.global_model_type==1))
    exact_uniform_radius = (local_pauli_total and vertex['method']=='uniform_volume' and free_parameters is not None
                            and tuple(free_parameters) == ('NUCL-R0',)
                            and fold.local_massive_pauli_total(*local_pauli_args))
    exact_density_radius = (local_pauli_total and vertex['method'] == 'density'
                            and (free_parameters is None or 'NUCL-R0' in free_parameters))
    local_shape_available = (child_name == 'genie::LocalFGM' and
                             (pauli is None or not owning_total or local_pauli_total))
    smooth_local_suppression_radius = (child_name!='genie::LocalFGM' and profile.suppression=='local' and
                                       (owning_total or supported_projection) and pauli is None)
    local_pauli_projected_radius = (not owning_total and child_name!='genie::LocalFGM'
        and pauli is not None and resolved.global_model_type==1 and (supported_projection or spectral_reset))
    outgoing = spec['fold'].get('outgoing_rule')
    chart = spec['fold'].get('outgoing_chart','com')
    if chart not in ('com','lab_transfer','lab_transfer_state'):
        raise ValueError('Unknown generated outgoing chart')
    lab_transfer_state = chart=='lab_transfer_state'
    lab_transfer = chart!='com'
    lab_transfer_br = (lab_transfer and local_pauli_projected_radius and child_name=='genie::FGMBodekRitchie')
    lab_transfer_local = (lab_transfer and child_name=='genie::LocalFGM' and profile.suppression=='local'
                          and pauli is None and
                          (binding['MomentumDependentErmv'] or not any(child.flags[key] for key in
                                                         ('momentum_dependent','force_positive'))))
    lab_transfer_local_pauli = (lab_transfer_state and child_name=='genie::LocalFGM' and
                                pauli is not None and profile.assume_free)
    lab_transfer_named = (lab_transfer_state and child_name=='genie::FGMBodekRitchie' and
                          pauli is not None and resolved.global_model_type!=1 and profile.assume_free)
    lab_transfer_bound = (lab_transfer_state and pauli is None and
                          (child_name=='genie::EffectiveSF' or (
                           child_name=='genie::FGMBodekRitchie' and binding['MomentumDependentErmv'])))
    fixed_lab_phase = lab_transfer_br and free_parameters is not None and tuple(free_parameters)==('NUCL-R0',)
    bin_observable = observable in ('lepton_energy_bin','lepton_energy_angle_bin')
    lab_density = lab_transfer_bound and observable=='dSigma_dEprime'
    if lab_transfer and not ((lab_transfer_br or lab_transfer_local or lab_transfer_named or lab_transfer_bound or lab_transfer_local_pauli)
            and (bin_observable or lab_density) and
            vertex['method']=='uniform_volume' and profile.elastic_model is None and profile.lepton_mass==0. and
            not binding['KeepHitNuclOnMassShell'] and
            (lab_transfer_local or lab_transfer_bound or not binding['MomentumDependentErmv'])):
        raise ValueError('Lab transfer requires a supported bound massless Ahrens bin')
    if lab_transfer_state and not (lab_transfer_bound or (
            (lab_transfer_local or lab_transfer_named or lab_transfer_local_pauli) and not binding['MomentumDependentErmv'])):
        raise ValueError('Held-state lab transfer requires a supported ground-remnant Ahrens bin')
    if outgoing is not None and (not (local_pauli_projected_radius or lab_transfer_local or lab_transfer_named or lab_transfer_bound or lab_transfer_local_pauli) or not bin_observable):
        raise ValueError('Separate outgoing-order refinement requires a local Pauli outgoing bin or supported LocalFGM lab transfer')
    vertex_activity = ('active' if local_shape_available or smooth_local_suppression_radius or local_pauli_projected_radius or nonlocal_pauli_total
                       else 'unsupported' if consumes_radius else 'inactive')
    registry['NUCL-R0'] = Parameter(vertex['algorithm'], 'resolved XML', 'NUCL-R0',
                                    activity=vertex_activity, units='fm')
    channel_columns = set()
    br_columns = {}
    spectral1d_columns = {}
    active_removal = set()
    effective_columns = {}
    local_columns = {'NUCL-R0': {'r0'}} if local_shape_available else {}
    table_columns = set()
    generation_columns = set()
    pauli_columns = set()

    def table_address(name):
        _, selected_pdg = nuclear_general.table_fermi_momentum(resolved.tables_by_name[name],profile.target)
        return name,selected_pdg,profile.target.neutron

    suppression_cell = table_address('Default') if profile.suppression == 'table' else None
    gen_uses_table = (child_name == 'genie::FGMBodekRitchie' and not
                      (child.flags['use_parametrization'] and profile.target.a>=6))
    generation_cell = table_address(resolved.table_name) if gen_uses_table else None
    pauli_cell = (table_address(resolved.pauli_table_name)
                  if pauli is not None and resolved.global_model_type != 1 else None)
    br_projected_shape = supported_projection and child_name=='genie::FGMBodekRitchie'
    br_split_density = observable=='dSigma_dEprime' and br_projected_shape
    br_pauli_density = br_split_density and pauli_cell is not None
    channel_fields = {'fraction_1p1h','transverse_modifier'}
    effective_shape = {'pmax','cutoff','binding',*nuclear_effective.SHAPE_KEYS}
    local_shape = {'pmax','cutoff','src_fraction'}
    br_shape = {'pmax','cutoff'}
    spectral1d_shape = {'cutoff'} if child_name == 'genie::SpectralFunc1d' and child.spec.use_rfg_cutoff else set()
    if local_shape_available and (binding['MomentumDependentErmv'] or
            (child.flags['force_positive'] and child.flags['momentum_dependent'])):
        local_shape.add('removal')
    if binding['MomentumDependentErmv']:
        br_shape.add('removal')
        if child_name == 'genie::SpectralFunc1d' and child.spec.use_rfg_removal:
            spectral1d_shape.add('removal')
    for coordinate in nuisance:
        tables = tuple(field for field in resolved.table_fields if field.coordinate == coordinate)
        if tables:
            first_table = tables[0]
            addresses = {(field.table,field.pdg,field.neutron) for field in tables}
            tied = any(field.coordinate == coordinate for field in resolved.parameter_fields)
            enters_generation = generation_cell in addresses
            enters_pauli = pauli_cell in addresses
            enters_suppression = suppression_cell in addresses
            variable = enters_generation or enters_pauli or enters_suppression or tied
            pure_suppression = enters_suppression and not (enters_generation or enters_pauli)
            projected_pauli = enters_pauli and (supported_projection or local_shape_available or spectral_reset)
            active = (not tied and (
                ((enters_suppression or enters_generation or enters_pauli) and owning_total) or
                pure_suppression or projected_pauli or
                (br_projected_shape and enters_generation)))
            activity = 'active' if active else 'unsupported' if variable else 'inactive'
            if active and enters_suppression:
                table_columns.add(coordinate)
            if active and enters_generation:
                generation_columns.add(coordinate)
            if active and enters_pauli:
                pauli_columns.add(coordinate)
            species = 'n' if first_table.neutron else 'p'
            registry[coordinate] = Parameter('genie::FermiMomentumTablePool','FermiMomentumTable/'+first_table.table,
                f'{species}@Pdg={first_table.pdg}',activity=activity,units='GeV',dependencies=tuple(
                    f'FermiMomentumTable/{field.table}:{"n" if field.neutron else "p"}@Pdg={field.pdg}' for field in tables))
            continue
        fields = tuple(field for field in resolved.parameter_fields if field.coordinate == coordinate)
        first = fields[0]
        field_names = {item.field for item in fields}
        unused_local_removal = (child_name == 'genie::LocalFGM' and
                                (not child.flags['force_positive'] or not child.flags['momentum_dependent']))
        pure_removal = (field_names == {'removal'} and not binding['MomentumDependentErmv'] and
                        (unused_local_removal or child_name in ('genie::FGMBodekRitchie','genie::SpectralFunc1d')))
        # A kinetic FermiMover state with any positive-probability active
        # MB replacement fails the full-law lightcone guard. Its valid
        # source domain never consumes these replacement coordinates.
        inactive_mb = (child_name == 'genie::LocalFGM' and
                       field_names <= {'src_removal_center','src_removal_sigma'})
        inactive_spline_leaf = child_name == 'genie::SpectralFunc1d' and (
            spectral_reset or (field_names == {'removal'} and not child.spec.use_rfg_removal) or
            (field_names == {'cutoff'} and not child.spec.use_rfg_cutoff))
        activity = 'inactive' if pure_removal or inactive_mb or inactive_spline_leaf else 'unsupported'
        if (child_name=='genie::FGMBodekRitchie' and (owning_total or br_projected_shape) and
                field_names<=br_shape):
            activity = 'active'
            br_columns[coordinate] = field_names
        if local_shape_available and field_names <= local_shape:
            activity = 'active'
            local_columns[coordinate] = field_names
        if (child_name=='genie::SpectralFunc1d' and not spectral_reset and
                (owning_total or supported_projection) and field_names<=spectral1d_shape):
            activity = 'active'
            spectral1d_columns[coordinate] = field_names
        if activity == 'active' and 'removal' in field_names:
            active_removal.add(coordinate)
        if (child_name == 'genie::EffectiveSF' and (owning_total or quadratic_projection)
                and field_names <= effective_shape):
            activity = 'active'
            effective_columns[coordinate] = field_names
        if child_name == 'genie::EffectiveSF' and field_names <= channel_fields:
            te_active = child.spec.transverse_enhancement
            active_channel = not binding['MomentumDependentErmv'] and (
                'fraction_1p1h' in field_names or te_active)
            activity = 'active' if active_channel else 'inactive'
            if active_channel:
                channel_columns.add(coordinate)
        registry[coordinate] = Parameter(f'{first.algorithm.name}/{first.algorithm.config}', 'resolved XML',
            first.xml_key, activity=activity, units=first.unit,
            dependencies=tuple(f'{f.algorithm.name}/{f.algorithm.config}:{f.xml_key}' for f in fields))

    def build(order_name):
        rule = fold.Rule(**spec['fold'][order_name])
        outgoing_order = (rule.transfer if outgoing is None else outgoing[order_name.removesuffix('_rule')])

        def point(p, row):
            rates = {k: p[k] for k in rate_keys}
            tables = resolved.rebind_tables(p)
            options = rate_options
            if profile.suppression == 'table':
                kf, _ = nuclear_general.table_fermi_momentum(tables['Default'],profile.target)
                options = {**options,'fermi_momentum':kf}
            if enhancement is not None:
                options = {**options, 'enhancement_selection': enhancement,
                           'enhancement_parameters': {k: rates[k] for k in enhancement.active_keys}}
            energy_bin = (row[1],row[2]) if observable in ('lepton_energy_bin','lepton_energy_angle_bin') else None
            angle_bin = (row[3], row[4]) if observable == 'lepton_energy_angle_bin' else None
            outgoing_energy = row[1] if observable == 'dSigma_dEprime' else None
            live = resolved.rebind(p)
            table = tables[resolved.table_name]
            pauli_hbarc = None if pauli is None else spec['fold']['pauli']['hbarc']

            r0 = p['NUCL-R0']

            def response(density_energy, bin_limits):
                return fold.expectation(rates,row[0],profile,live,medium,rule=rule,
                    vertex_r0=r0,method=vertex['method'],table=table,assets=resolved.assets,
                    keep_on_shell=binding['KeepHitNuclOnMassShell'],momentum_dependent=binding['MomentumDependentErmv'],
                    energy_bin=bin_limits,angle_bin=angle_bin,outgoing_energy=density_energy,
                    pauli_momentum=None if pauli is None else lambda radius:pauli(radius,tables),
                    pauli_radius_dependent=resolved.global_model_type==1,pauli_hbarc=pauli_hbarc,
                    exact_density_radius=exact_density_radius,local_pauli_total_cdf=nonlocal_pauli_total,
                    exact_uniform_radius=exact_uniform_radius,
                    varying_vertex_radius=free_parameters is None or 'NUCL-R0' in free_parameters,
                    varying_generated_recoil=free_parameters is None or bool(set(free_parameters)&set(nuisance)),
                    spectral_prior=row[-4:] if spectral_history is not None else None,
                    lab_transfer=lab_transfer,fixed_lab_phase=fixed_lab_phase,
                    state_outgoing_order=outgoing_order if lab_transfer_state and bin_observable else None,**options)

            if (local_pauli_projected_radius or lab_transfer_local) and energy_bin is not None and not lab_transfer_state:
                mass = profile.pdg_mass
                if lab_transfer_local:
                    settings = nuclear_radial.RadialSpec(live.spec,method=vertex['method'],
                        momentum_dependent=live.flags['momentum_dependent'],force_positive=live.flags['force_positive'])
                    domain_valid,_ = fold.local_binding_support(live,medium,mass,r0,settings,
                        keep_on_shell=False,momentum_dependent=binding['MomentumDependentErmv'])
                else:
                    domain_valid,_ = fold.nonlocal_binding_support(live,medium,mass,table=table,assets=resolved.assets,
                        keep_on_shell=binding['KeepHitNuclOnMassShell'],momentum_dependent=binding['MomentumDependentErmv'])
                vertex_valid = jnp.isfinite(r0) & (r0>0.)
                valid = domain_valid & vertex_valid & jnp.isfinite(row[0]) & (row[0]>profile.lepton_mass)
                energy_lo,energy_hi = energy_bin
                valid &= jnp.isfinite(energy_lo) & jnp.isfinite(energy_hi) & (energy_lo<=energy_hi)
                if angle_bin is not None:
                    lo,hi = angle_bin
                    valid &= jnp.isfinite(lo) & jnp.isfinite(hi) & (lo>=-1.) & (lo<=hi) & (hi<=1.)
                    energy_hi = jnp.where(lo==hi,energy_lo,energy_hi)
                boundaries = ()
                if not lab_transfer_local:
                    placement_r0 = jax.lax.stop_gradient(r0) if lab_transfer_br else r0
                    cdf = nuclear_vertex_cdf.PauliMeasure(placement_r0,profile.target,
                        pauli_hbarc,vertex['method'],rule.radius)
                    recoil_levels = jnp.stack(cdf.recoil_boundaries())
                    if lab_transfer_br:
                        pmax = live.parameters.momentum.pmax
                        bins = live.spec.nbins
                        edges = jnp.arange(bins+1)*pmax/bins
                        cosines = (-1.,1.) if angle_bin is None else angle_bin
                        boundaries = elastic_lab_transfer.outgoing_contacts(
                            row[0],energy_lo,energy_hi,cosines,edges,recoil_levels,nucleus_mass=medium.nucleus_mass,
                            remnant_mass=medium.remnant_mass,recoil_mass=mass,floor=profile.q2_min)
                    else:
                        maximum = nuclear_binding_domain.momentum_support(live,table=table,assets=resolved.assets).upper
                        limits = _projected_binding_endpoints(live,maximum,mass,medium,binding)
                        boundaries = (row[0]+limits[:,None]-jnp.hypot(mass,recoil_levels)).ravel()
                result = fold.integrate_energy_density(lambda outgoing:response(outgoing,None),
                    energy_lo,energy_hi,gauss_legendre(outgoing_order),boundaries=boundaries,valid=valid,
                    affine=lab_transfer_local)
            else:
                result = response(outgoing_energy,energy_bin)
            # Explicit phase and value failures survive. The selected-column
            # guard below handles channel activation and BR fill crossings.
            if exact_density_radius or exact_uniform_radius:
                # The endpoint and sampled envelope have explicitly qualified statuses.
                return result
            gs = jnp.where(result.gradient_status == Status.UNQUALIFIED, result.value_status, result.gradient_status)
            return result._replace(gradient_status=gs)
        return point

    def boundary(parameters, points, selected):
        regular = jnp.asarray(True)
        for key in set(selected) & active_removal:
            regular &= parameters[key] > 0.
        spectral_fields = {field for name in selected for field in spectral1d_columns.get(name,())}
        if spectral_fields:
            live = resolved.rebind(parameters)
            try:
                nuclear_spectral1d_sampler.derivative_domain(resolved.assets,live.parameters,
                    live.spec,spectral_fields,include_removal=binding['MomentumDependentErmv'])
            except ValueError:
                regular = jnp.asarray(False)
        local_fields = {field for name in selected for field in local_columns.get(name,())}
        if local_fields:
            live = resolved.rebind(parameters)
            settings = nuclear_radial.RadialSpec(live.spec, method=vertex['method'],
                momentum_dependent=live.flags['momentum_dependent'], force_positive=live.flags['force_positive'])
            try:
                nuclear_radial.derivative_domain(live.parameters.momentum,
                    nuclear_radial.RadialParameters(parameters['NUCL-R0'],live.parameters.removal),
                    live.target,profile.pdg_mass,settings,local_fields,hbarc=medium.hbarc,
                    measure_profile='native_accepted_state')
            except ValueError:
                regular = jnp.asarray(False)
            if (binding['MomentumDependentErmv'] and live.flags['use_mb'] and
                    not live.flags['force_positive'] and live.flags['momentum_dependent']):
                # A zero original-removal endpoint can open a source-invalid
                # replacement interval under a selected support change.
                endpoint = nuclear_radial.radius_limit(
                    nuclear_radial.RadialParameters(parameters['NUCL-R0'],live.parameters.removal),
                    live.target,settings)
                minimum,maximum = nuclear_binding_domain._local_fermi_range(live.target,endpoint,medium.hbarc)
                lows,highs,_,right,active,fixed = nuclear_binding_domain._local_native_rectangles(
                    live,minimum,maximum)
                active = jnp.where(minimum==maximum,fixed,active & (highs>lows))
                original = nuclear_general.local_removal_energy(right,lows,profile.pdg_mass,
                    live.parameters.removal,momentum_dependent=True)
                changes = jnp.full_like(active,bool(local_fields & {'pmax','removal'}))
                if 'r0' in local_fields:
                    endpoint_kf = nuclear_general.local_fermi_momentum(endpoint,live.target,hbarc=medium.hbarc)
                    center_kf = nuclear_general.local_fermi_momentum(0.,live.target,hbarc=medium.hbarc)
                    changes |= (lows==minimum) & (endpoint_kf<=center_kf)
                regular &= ~jnp.any(active & (right>0.) & (original==0.) & changes)
        if set(selected) & channel_columns:
            p = resolved.rebind(parameters).parameters
            fraction = p.fraction_1p1h
            regular &= (fraction > 0.) & (fraction < 1.)
            if child.spec.transverse_enhancement:
                modifier = p.transverse_modifier
                regular &= (modifier > 0.) & (fraction < modifier)
        effective_fields = {field for name in selected for field in effective_columns.get(name,())}
        if effective_fields:
            live = resolved.rebind(parameters)
            try:
                nuclear_effective.derivative_domain(live.parameters,live.spec,effective_fields)
            except ValueError:
                regular = jnp.asarray(False)
            if effective_fields & set(nuclear_effective.SHAPE_KEYS):
                filling = nuclear_general._native_fill_grid(live.parameters.pmax,live.spec.histogram)
                interior = (filling>0.) & (filling<=live.parameters.cutoff) & (filling<live.parameters.pmax)
                masses = nuclear_effective.histogram(live.parameters,live.spec).masses
                regular &= jnp.all(~interior | (masses>0.))
        shape_fields = {field for name in selected for field in br_columns.get(name,())}
        if set(selected) & generation_columns:
            shape_fields.add('kf')
        if shape_fields:
            live = resolved.rebind(parameters)
            tables = resolved.rebind_tables(parameters)
            momentum = live.parameters.momentum
            kf, _ = nuclear_map.fermi_momenta(live,0.,tables[resolved.table_name])
            fills = nuclear_general._native_fill_grid(momentum.pmax,live.spec)
            retained = fills < momentum.pmax
            if 'pmax' in shape_fields:
                size = 1000*momentum.pmax
                regular &= (jnp.abs(size-jnp.round(size)) >= 1e-9) & (kf < momentum.pmax)
            if shape_fields & {'pmax','kf'}:
                regular &= (kf > 0.) & (kf < jnp.minimum(momentum.pmax,4.))
                regular &= ~jnp.any(retained & (jnp.abs(kf-fills) < 1e-12))
            if shape_fields & {'pmax','cutoff'}:
                cutoff_tie = (momentum.cutoff > kf) & jnp.any(retained & (jnp.abs(momentum.cutoff-fills) < 1e-12))
                regular &= ~cutoff_tie
        if set(selected) & pauli_columns:
            tables = resolved.rebind_tables(parameters)
            kf, _ = nuclear_general.table_fermi_momentum(tables[resolved.pauli_table_name],profile.target)
            regular &= jnp.isfinite(kf) & (kf>0.)
        if set(selected) & table_columns:
            tables = resolved.rebind_tables(parameters)
            kf, _ = nuclear_general.table_fermi_momentum(tables['Default'],profile.target)
            regular &= (kf > 0.) & (kf < .5) & (kf != .25)
        boundary = jnp.broadcast_to(~regular,(len(points),))
        pauli_selected = br_pauli_density and bool(set(selected)&pauli_columns)
        moving_contacts = ('EM-Q2-min' in selected or
                           any(br_columns.get(k,set()) & {'pmax','removal'} for k in selected))
        if br_split_density and (pauli_selected or moving_contacts):
            live = resolved.rebind(parameters)
            tables = resolved.rebind_tables(parameters)
            initial_kf,_ = nuclear_map.fermi_momenta(live,0.,tables[resolved.table_name])
            hist = nuclear_general.br_histogram(live.parameters.momentum,initial_kf,live.spec)
            density = hist.masses/jnp.diff(hist.edges)
            density_jump = jnp.diff(jnp.pad(density,(1,1)))!=0.
            floor = parameters.get('EM-Q2-min',profile.q2_min)
            mass = profile.pdg_mass

            def geometry_contacts(beam,outgoing):
                if quadratic_projection:
                    cap = nuclear_binding_domain.histogram_support(hist).upper
                    return quadratic_contacts.momentum_joins(beam,outgoing,profile.lepton_mass,
                        mass,mass-live.parameters.removal,medium.nucleus_mass-mass,cap,floor)[0]
                if binding['KeepHitNuclOnMassShell']:
                    return elastic_outgoing.on_shell_energy_density_momentum_joins(
                        beam,outgoing,profile.lepton_mass,mass,mass,floor)
                return elastic_outgoing.ground_remnant_energy_density_momentum_joins(
                    beam,outgoing,profile.lepton_mass,mass,medium.nucleus_mass,medium.remnant_mass,floor)

            def meets_density_jump(contact):
                return jnp.any(density_jump & (jnp.abs(contact-hist.edges)<1e-13))

            geometry = jax.vmap(geometry_contacts)(points[:,0],points[:,1])
            if moving_contacts:
                boundary |= jax.vmap(lambda joins:jnp.any((joins>0.) &
                    jax.vmap(meets_density_jump)(joins)))(geometry)
            if pauli_selected:
                kf,_ = nuclear_general.table_fermi_momentum(tables[resolved.pauli_table_name],profile.target)
                if quadratic_projection:
                    endpoint = quadratic_contacts.pauli_momentum_join(points[:,0],points[:,1],mass,
                        mass-live.parameters.removal,medium.nucleus_mass-mass,kf)
                elif binding['KeepHitNuclOnMassShell']:
                    endpoint = elastic_outgoing.on_shell_pauli_momentum_join(points[:,0],points[:,1],mass,mass,kf)
                else:
                    endpoint = elastic_outgoing.ground_remnant_pauli_momentum_join(
                        points[:,0],points[:,1],medium.nucleus_mass,medium.remnant_mass,mass,kf)
                # Coalescing support or histogram contacts can activate a
                # zero-weight piece whose flux is omitted by ordinary AD.
                boundary |= (endpoint>0.) & (jax.vmap(meets_density_jump)(endpoint) |
                    jnp.any(jnp.abs(endpoint[:,None]-geometry)<1e-13,axis=1))
        if observable == 'dSigma_dEprime' and 'EM-Q2-min' in selected:
            energy,outgoing = points[:,0],points[:,1]
            m = profile.lepton_mass
            incoming_p = jnp.sqrt(jnp.maximum(0.,(energy-m)*(energy+m)))
            outgoing_p = jnp.sqrt(jnp.maximum(0.,(outgoing-m)*(outgoing+m)))
            center = 2*(energy*outgoing-m*m)
            width = 2*incoming_p*outgoing_p
            cutoff = parameters['EM-Q2-min']
            boundary |= (cutoff==center-width) | (cutoff==center+width)
        return boundary

    coordinates = ('energy_GeV',)
    if observable == 'dSigma_dEprime':
        coordinates += ('Eprime_GeV',)
    elif observable != 'generated_state_total':
        coordinates += ('Eprime_lower_GeV', 'Eprime_upper_GeV')
    if observable == 'lepton_energy_angle_bin':
        coordinates += ('costheta_lower', 'costheta_upper')
    if spectral_history is not None:
        coordinates += ('prior_px_GeV','prior_py_GeV','prior_pz_GeV','prior_removal_GeV')
    density = observable == 'dSigma_dEprime'
    kind = 'total' if observable == 'generated_state_total' else 'density' if density else 'integral'
    support = 'Explicit initial-state projection conditional on successful generation'
    if spectral_reset:
        support = 'Native spectral missing-target reset of momentum and removal'
    elif spectral_history is not None:
        support = 'Explicit FermiMover projection with one-call spectral history'
    measure = Measure(('Eprime',) if density else (), 'GeV^-3' if density else 'GeV^-2',
                      'per_nucleon' if profile.assume_free else 'per_nucleus', kind=kind,
                      support_description=support)
    model = compile_prediction(spec, interaction=interaction, observable=observable, coordinates=coordinates,
        measure=measure, fine=build('fine_rule'), coarse=build('coarse_rule'), numerics=numerics,
        free_parameters=free_parameters, registry=tuple(registry[k] for k in spec['parameters']),
        boundary=boundary,sequential_rows=True,parameter_validator=resolved.validate_parameters)
    if nonlocal_pauli_total:
        from .nuclear_elastic_total_adapter import grouped_total_model
        return grouped_total_model(model,set(nuisance)|{'NUCL-R0','EM-Q2-min'})
    if local_pauli_total:
        return _LocalPauliTotalPrediction(**vars(model))
    if kind=='integral' and lab_transfer_local_pauli and len(model.free_parameters)>1:
        return _PauliBinPrediction(**vars(model))
    if kind=='integral' and len(model.free_parameters)==1:
        return _ScalarBinPrediction(**vars(model))
    return model
