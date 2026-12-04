"""Common checked NewQEL expectation over the native nuclear model graph.

Raw values and selected derivative checks are separate. A passed numerical
check is not a claim of native qualification outside the recorded campaigns.
"""
from dataclasses import dataclass, replace
import math
from types import SimpleNamespace

import jax
import jax.numpy as jnp

from .compiled import CompiledModel, Numerics
from .contracts import Current, Interaction, Parameter, Prediction, Status
from .free_ccqe import _grouped_provider, CONSTANTS
from .nuclear_input import resolve_nuclear
from ..models import nuclear_general as nuclear, nuclear_effective as effective
from ..models import nuclear_qel_general as general, nuclear_qel_local as local
from ..models import nuclear_qel_com as com, nuclear_radial as radial
from ..models import nuclear_spectral1d_sampler as sampler
from ..models import nuclear_vertex_policy as vertex
from ..models import nuclear_qel_radial_boundary as radial_boundary
from ..models import nuclear_qel_history as sampler_history
from ..models import nuclear_spectral as spectral

OBSERVABLE = 'new_qel_nuclear_expectation'
CONTROLS = ('NUCL-R0', 'IntegralNuclearInfluenceCutoffEnergy')


def _paired_prediction(a,b,numerics,has_selected):
    """One value/support refinement contract for whole and checkpointed rules."""
    errors=jnp.abs(b.values-a.values)
    okay=b.value_status<=Status.PHYSICAL_ZERO
    converged=((a.value_status<=Status.PHYSICAL_ZERO)&
        (errors<=numerics.absolute_tolerance+numerics.relative_tolerance*jnp.abs(b.values)))
    status=jnp.where(okay&(a.value_status>Status.PHYSICAL_ZERO),a.value_status,
        jnp.where(okay&~converged,Status.NONCONVERGED,b.value_status))
    gradient=jnp.where(status>Status.PHYSICAL_ZERO,status,
        jnp.where((a.gradient_status==Status.UNDEFINED_DERIVATIVE)|
                  (b.gradient_status==Status.UNDEFINED_DERIVATIVE),
            Status.UNDEFINED_DERIVATIVE,Status.UNQUALIFIED if has_selected else Status.OK))
    return Prediction(*(jnp.swapaxes(value,0,1) for value in (b.values,status,gradient,errors)))


@dataclass(frozen=True)
class CompiledNuclearQEL(CompiledModel):
    requires_checked_composition = True
    checks_gradient_status_in_operator = True
    prediction_kernel: object = None
    derivative_kernels: object = None
    domain_check: object = None
    parameter_registry: tuple = ()
    gradient_tolerance: float = 5e-5
    radial_tolerance: float = 3e-7
    partial_derivative_kernels: object = None
    raw_value_kernels: object = None
    partial_value_kernels: object = None

    @property
    def inactive_parameters(self):
        return tuple(name for name, field in zip(self.parameter_names, self.parameter_registry, strict=True)
                     if field.activity == 'inactive')

    def _prediction(self, parameters, points):
        return self.prediction_kernel(parameters, points)

    def with_piece_executor(self,execute):
        """Use resumable execution while retaining the public checked operators.

        ``execute(piece_id, kernel, parameters, points)`` returns the exact
        kernel result. The ID is (kind, rule, index, count), with kind value or
        derivative and rule coarse or fine. IDs are local to this compiled
        model, not globally valid cache keys. A caching executor must verify
        code, manifest, assets, selected parameters, parameter values, points
        and runtime identity before reuse. It must propagate failed work.

        The library enumerates every piece, reduces in increasing index order,
        and applies the same support/value/derivative gates as ordinary calls.
        Roundoff can differ from the unsliced value reduction. This host-side
        execution option does not change the numerical rules or source law.
        """
        if not callable(execute):
            raise TypeError('A callable numerical piece executor is required')
        if (self.partial_value_kernels is None or self.partial_derivative_kernels is None or
                len(self.partial_value_kernels)!=2 or len(self.partial_derivative_kernels)!=2 or
                any(not parts for parts in (*self.partial_value_kernels,*self.partial_derivative_kernels))):
            raise ValueError('Both complete paired rule partitions are required')

        def run(kind,axis,p,x):
            groups=self.partial_value_kernels if kind=='value' else self.partial_derivative_kernels
            parts=groups[axis]
            for index,kernel in enumerate(parts):
                key=(kind,('coarse','fine')[axis],index,len(parts))
                result=execute(key,kernel,dict(p),x)
                if kind=='value':
                    if not isinstance(result,Prediction) or any(jnp.shape(v)!=(len(x),1) for v in result):
                        raise ValueError('Value piece must return its complete raw Prediction')
                elif jnp.shape(result)!=(len(x),len(self.free_parameters)):
                    raise ValueError('Derivative piece shape does not match selected coordinates')
                yield result

        def values(axis,p,x):
            total=jnp.zeros((len(x),1),dtype=jnp.float64)
            failure=jnp.zeros_like(total,dtype=jnp.int32)
            invalid=jnp.zeros_like(total,dtype=bool)
            boundary=jnp.zeros_like(total,dtype=bool)
            for result in run('value',axis,p,x):
                malformed=(~jnp.isfinite(result.values)|
                    ((result.value_status==Status.PHYSICAL_ZERO)&(result.values!=0)))
                status=jnp.where((result.value_status<=Status.PHYSICAL_ZERO)&malformed,
                    Status.INVALID_INPUT,result.value_status)
                failure=jnp.maximum(failure,jnp.where(status>Status.PHYSICAL_ZERO,status,Status.OK))
                invalid=invalid|(status==Status.INVALID_INPUT)
                total=total+result.values
                boundary=boundary|(result.gradient_status==Status.UNDEFINED_DERIVATIVE)
            status=jnp.where(invalid,Status.INVALID_INPUT,jnp.where(failure>Status.PHYSICAL_ZERO,failure,
                jnp.where(~jnp.isfinite(total),Status.INVALID_INPUT,
                    jnp.where(total==0,Status.PHYSICAL_ZERO,Status.OK))))
            gradient=jnp.where(status>Status.PHYSICAL_ZERO,status,
                jnp.where(boundary,Status.UNDEFINED_DERIVATIVE,Status.UNQUALIFIED))
            return Prediction(total,status,gradient,jnp.zeros_like(total))

        def prediction(p,x):
            return _paired_prediction(values(0,p,x),values(1,p,x),self.numerics,bool(self.free_parameters))

        def columns(axis):
            return lambda p,x:sum(run('derivative',axis,p,x),
                jnp.zeros((len(x),len(self.free_parameters)),dtype=jnp.float64))

        return replace(self,prediction_kernel=prediction,kernel=lambda p,x:prediction(p,x).total,
            derivative_kernels=(columns(0),columns(1)))

    def _checked_columns(self, parameters, points):
        p, x = self._validate(parameters, points)
        for row in x:
            self.domain_check(p, row, self.free_parameters)
        prediction = self._prediction(p, x)
        valid = prediction.value_status <= Status.PHYSICAL_ZERO
        if not bool(jnp.all(valid)) or not bool(jnp.all(jnp.isfinite(prediction.total))):
            raise ValueError('Derivative unavailable for invalid or nonconverged NewQEL expectation')
        if not self.free_parameters:
            return prediction.total, jnp.zeros((len(x), 0), dtype=jnp.float64)
        if bool(jnp.any(prediction.gradient_status == Status.UNDEFINED_DERIVATIVE)):
            raise ValueError('Derivative unavailable at a NewQEL support boundary')
        coarse, fine = (kernel(p, x) for kernel in self.derivative_kernels)
        error = jnp.abs(fine-coarse)
        scales = jnp.array([max(abs(float(p[key])), .1) for key in self.free_parameters])
        passed = (jnp.isfinite(coarse) & jnp.isfinite(fine) &
                  (error*scales <= self.numerics.absolute_tolerance+
                   self.gradient_tolerance*jnp.abs(prediction.total[:, None])))
        if 'NUCL-R0' in self.free_parameters:
            column = self.free_parameters.index('NUCL-R0')
            passed = passed.at[:, column].set(passed[:, column] &
                (error[:, column] <= self.numerics.absolute_tolerance+
                 self.radial_tolerance*jnp.abs(fine[:, column])))
        if not bool(jnp.all(passed)):
            raise ValueError('Selected NewQEL derivative did not converge under the declared rules')
        return prediction.total, fine

    def jacobian(self, parameters, points):
        return self._checked_columns(parameters, points)[1]

    def jvp(self, parameters, points, direction):
        direction = jnp.asarray(direction, dtype=jnp.float64)
        if direction.shape != (len(self.free_parameters),) or not bool(jnp.all(jnp.isfinite(direction))):
            raise ValueError('JVP direction must match selected coordinates')
        value, columns = self._checked_columns(parameters, points)
        return value, columns@direction

    def vjp(self, parameters, points, cotangent):
        cotangent = jnp.asarray(cotangent, dtype=jnp.float64)
        if cotangent.shape != (len(points),) or not bool(jnp.all(jnp.isfinite(cotangent))):
            raise ValueError('VJP cotangent must match prediction points')
        value, columns = self._checked_columns(parameters, points)
        return value, cotangent@columns


def _active_field(child, field, binding):
    if child.flags.get('native_missing_target_reset',False):
        return False
    name = child.selection.algorithm.name
    if name == 'genie::EffectiveSF':
        return field not in {'fraction_1p1h', 'transverse_modifier'} and (field != 'binding' or binding == 'UseNuclearModel')
    if name == 'genie::SpectralFunc1d':
        return ((field == 'cutoff' and child.spec.use_rfg_cutoff) or
                (field == 'removal' and child.spec.use_rfg_removal and binding == 'UseNuclearModel'))
    if name == 'genie::FGMBodekRitchie':
        return field != 'removal' or binding == 'UseNuclearModel'
    if name == 'genie::LocalFGM':
        mb = child.flags['use_mb'] and not child.flags['force_positive']
        if field in {'src_removal_center', 'src_removal_sigma'}:
            return mb and child.flags['momentum_dependent'] and binding == 'UseNuclearModel'
        if field == 'removal':
            return binding == 'UseNuclearModel' or child.flags['force_positive']
    return True


def compile_nuclear_qel(spec, *, interaction, observable, numerics=None,
                        free_parameters=None, asset_root=None):
    """Compile the actual averaged/held NewQEL policy, with named FF children."""
    expected = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters',
                'selectors', 'constants', 'medium', 'nuclear_input', 'coarse_rule', 'fine_rule',
                'held_state', 'derivative_tolerances'}
    if (set(spec)-{'prior_nuclear_state'} != expected or type(spec['schema_version']) is not int or spec['schema_version'] != 1 or
            spec['algorithm'] != 'genie::LwlynSmithQELCCPXSec' or observable != OBSERVABLE):
        raise ValueError('Exact version-1 general nuclear NewQEL manifest required')
    if not jax.config.x64_enabled:
        raise ValueError('General nuclear NewQEL requires JAX x64')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    target, probe = interaction.target, interaction.probe_pdg
    if (target.kind != 'nucleus' or interaction.current != Current.CC or interaction.process != 'QEL' or
            abs(probe) not in (12,14,16) or interaction.hit_pdg != (2112 if probe > 0 else 2212)):
        raise NotImplementedError('Explicit supported nuclear CCQE hit required')
    if not isinstance(spec['reference_profile'], str) or not spec['reference_profile'].strip():
        raise ValueError('Explicit native reference profile identity required')
    nuclear_target = nuclear.Target(target.A, target.Z, interaction.hit_pdg == 2112)
    resolved = resolve_nuclear(spec['nuclear_input'], target=nuclear_target, base_dir=asset_root)
    selectors = dict(spec['selectors'])
    if selectors.pop('XSec-Integrator', None) != 'genie::NewQELXSec/Default':
        raise ValueError('Explicit NewQEL owning integrator required')
    sampling_policy=selectors.pop('sampling_policy','accepted_conditional_success')
    finite_history=sampling_policy=='finite_native_estimator'
    num_throws=selectors.pop('num_nucleon_throws',None)
    prior=spec.get('prior_nuclear_state')
    if finite_history:
        if type(num_throws) is not int or num_throws<=0:
            raise ValueError('Finite NewQEL estimator requires positive NumNucleonThrows')
        if not isinstance(prior,dict) or set(prior)!={'momentum','removal'}:
            raise ValueError('Finite NewQEL estimator requires explicit prior nuclear state')
        vector=prior['momentum']
        if (not isinstance(vector,(list,tuple)) or len(vector)!=3 or
                any(type(v) not in (int,float) or not math.isfinite(v)
                    for v in (*vector,prior['removal']))):
            raise ValueError('Prior nuclear momentum and removal must be finite')
        prior_momentum=tuple(vector)
        prior_removal=prior['removal']
    elif (sampling_policy!='accepted_conditional_success' or num_throws is not None or
          'prior_nuclear_state' in spec):
        raise ValueError('Prior state and throw count require the finite native estimator')
    binding = selectors.pop('binding_mode', None)
    do_pauli = selectors.pop('do_pauli', None)
    if type(do_pauli) is not bool:
        raise ValueError('Explicit native Pauli switch required')
    config = general.NativeConfig(average_over_nucleons=selectors.pop('average_over_nucleons', None),
        pauli_local=resolved.global_model_type == 1,
        vertex_method=selectors.pop('vertex_method', None),
        momentum_partition=selectors.pop('momentum_partition', None),
        vertex_quadrature=selectors.pop('vertex_quadrature', 'legendre'),
        effective_quadrature=selectors.pop('effective_quadrature', 'combined'),
        angular_quadrature=selectors.pop('angular_quadrature', 'invariants'))
    if config.angular_quadrature == 'lab_transfer':
        if not config.average_over_nucleons:
            raise ValueError('Laboratory transfer requires an isotropic nuclear average')
        smooth_axial = {
            ('genie::LwlynSmithFFCC/Dipole', 'genie::DipoleAxialFormFactorModel/Default'),
            ('genie::LwlynSmithFFCC/RunningMA', 'genie::MArunAxialFormFactorModel/Default'),
            ('genie::LwlynSmithFFCC/ZExp', 'genie::ZExpAxialFormFactorModel/Default'),
        }
        axial_pair = (selectors.get('FormFactorsAlg'), selectors.get('AxialFormFactorModel'))
        if (axial_pair not in smooth_axial or
                selectors.get('ElasticFormFactorsModel') != 'genie::BBA07ELFormFactorsModel/Default' or
                selectors.get('UseElFFTransverseEnhancement', False)):
            raise NotImplementedError('Laboratory transfer requires BBA07 with Dipole, RunningMA, or ZExp axial factors')
    if (config.effective_quadrature!='combined' and
            resolved.child.selection.algorithm.name!='genie::EffectiveSF'):
        raise ValueError('EffectiveSF component quadrature requires an EffectiveSF integral model')
    channel = com.Spec(nuclear_target, probe, binding, do_pauli)
    if finite_history and (not config.average_over_nucleons or
            resolved.child.selection.algorithm.name not in ('genie::SpectralFunc1d','genie::SpectralFunc')):
        raise ValueError('Finite history is defined for averaged spectral estimators')
    constants = spec['constants']
    if (set(constants) != set(CONSTANTS) or any(type(v) not in (int,float) or not math.isfinite(v) or v <= 0
                                              for k,v in constants.items() if k != 'q2_min_GeV2') or
            type(constants['q2_min_GeV2']) not in (int,float) or
            not math.isfinite(constants['q2_min_GeV2']) or constants['q2_min_GeV2'] < 0):
        raise ValueError('Complete explicit finite physical constants required')
    ff_keys, bind_ff, owners, provider, te_width = _grouped_provider(selectors, target, constants,
        spec['algorithm']+'/'+spec['configuration'])
    medium_values = spec['medium']
    if set(medium_values) != set(local.Medium._fields) or any(type(v) not in (int,float) or not math.isfinite(v) or v <= 0
                                                            for v in medium_values.values()):
        raise ValueError('Explicit finite positive medium constants required')
    medium = local.Medium(**medium_values)
    coarse, fine = (general.Rule(**spec[key]) for key in ('coarse_rule', 'fine_rule'))
    if coarse == fine or any(a > b for a,b in zip(coarse.__dict__.values(),fine.__dict__.values())):
        raise ValueError('Fine rule must increase at least one count and decrease none')
    if config.angular_quadrature == 'lab_transfer' and coarse.angular == fine.angular:
        raise ValueError('Laboratory-transfer manifests must also refine the stationary angular branch')
    if not config.average_over_nucleons and coarse.angular == fine.angular:
        raise ValueError('Held-state refinement must increase its active angular order')
    if config.average_over_nucleons:
        name=resolved.child.selection.algorithm.name
        recoil_count=target.Z if nuclear_target.neutron else target.A-target.Z
        radius_dependent=(name=='genie::LocalFGM' or
            (config.pauli_local and do_pauli and binding!='OnShell' and recoil_count>0))
        axes=(['angular'] if resolved.child.flags.get('native_missing_target_reset',False)
              else ['momentum','orientation','angular'])
        if config.angular_quadrature == 'lab_transfer':
            axes=['momentum','angular','azimuth']
        if radius_dependent:
            if config.vertex_quadrature=='pauli_cdf':
                axes.append('azimuth')
                if config.vertex_method=='density' and nuclear.density_parameters(nuclear_target)[0]!='mho':
                    axes.append('radius')
            else:
                axes.append('radius')
        if name=='genie::LocalFGM' and resolved.child.flags['use_mb'] and not resolved.child.flags['force_positive']:
            axes.append('replacement')
        if not any(getattr(fine,key)>getattr(coarse,key) for key in axes):
            raise ValueError('Nuclear refinement must increase an active quadrature axis')
    numerics = Numerics(order=coarse.angular,relative_tolerance=1e-5) if numerics is None else numerics
    if not isinstance(numerics, Numerics) or numerics.order != coarse.angular:
        raise ValueError('Numerics order must equal the coarse angular rule')
    tolerances = spec['derivative_tolerances']
    if set(tolerances) != {'scaled', 'radial_relative'} or any(type(v) not in (int,float) or not math.isfinite(v) or v <= 0
                                                           for v in tolerances.values()):
        raise ValueError('Positive explicit derivative refinement tolerances required')
    p0 = spec['parameters']
    expected_parameters = set(ff_keys) | set(CONTROLS) | set(resolved.parameter_defaults)
    if (set(ff_keys)&set(resolved.parameter_defaults) or set(CONTROLS)&set(resolved.parameter_defaults) or
            set(p0) != expected_parameters or any(type(v) not in (int,float) or not math.isfinite(v) for v in p0.values())):
        raise ValueError('Complete distinct finite FF, nuclear and integrator XML coordinates required')
    if any(p0[key] != value for key,value in resolved.parameter_defaults.items()):
        raise ValueError('Manifest nuclear XML baselines disagree with the resolved registry')
    held = spec['held_state']
    if config.average_over_nucleons:
        if held is not None:
            raise ValueError('Averaged NewQEL does not consume an explicit held state')
    else:
        if not isinstance(held,dict) or set(held) != set(com.State._fields):
            raise ValueError('AverageOverNucleons=false requires an explicit held state')
        held = com.State(*(jnp.asarray(held[key],dtype=jnp.float64) for key in com.State._fields))
        if held.momentum.shape != (3,) or any(jnp.ndim(v) for v in held[1:]):
            raise ValueError('Held state requires one momentum vector and scalar medium values')
    active = set(ff_keys)
    if target.A <= 2:
        active.discard('axial::QEL-E0')
    active_table_cells = set()
    if config.average_over_nucleons:
        active.update(CONTROLS)
        active.update(field.coordinate for field in resolved.parameter_fields
                      if _active_field(resolved.child,field.field,binding))
        child = resolved.child
        if child.selection.algorithm.name != 'genie::LocalFGM' and not (
                config.pauli_local and do_pauli and binding != 'OnShell' and
                (target.Z if nuclear_target.neutron else target.A-target.Z)>0):
            active.discard('NUCL-R0')
        parameterized = (child.selection.algorithm.name == 'genie::FGMBodekRitchie' and
                         child.flags['use_parametrization'] and child.target.a >= 6)
        table_targets = []
        final_neutron=not nuclear_target.neutron
        if child.selection.algorithm.name == 'genie::FGMBodekRitchie' and not parameterized:
            table_targets.append((resolved.table_name,nuclear_target.neutron))
        if binding == 'ValenciaStyleQValue' and child.model_type != 1 and not parameterized:
            table_targets.extend(((resolved.table_name,nuclear_target.neutron),(resolved.table_name,final_neutron)))
        if do_pauli and binding != 'OnShell' and resolved.global_model_type != 1:
            table_targets.append((resolved.pauli_table_name,final_neutron))
        for name,neutron in table_targets:
            _,pdg = nuclear.table_fermi_momentum(resolved.tables_by_name[name],nuclear_target,neutron=neutron)
            active_table_cells.add((name,pdg,neutron))
        declared = {(field.table,field.pdg,field.neutron) for field in resolved.table_fields}
        if active_table_cells - declared:
            raise ValueError('Every consumed Fermi table XML cell needs an explicit live binding')
        active.update(field.coordinate for field in resolved.table_fields
                      if (field.table,field.pdg,field.neutron) in active_table_cells)
    selected = tuple(key for key in p0 if key in active) if free_parameters is None else tuple(free_parameters)
    if len(set(selected)) != len(selected) or not set(selected) <= active:
        raise ValueError('Select unique active NewQEL XML coordinates')
    selected_nuclear_fields=tuple(field.field for field in resolved.parameter_fields
                                  if field.coordinate in selected)
    masses = ('neutron_mass_GeV','proton_mass_GeV') if probe > 0 else ('proton_mass_GeV','neutron_mass_GeV')
    options = dict(initial_mass=constants[masses[0]],final_mass=constants[masses[1]],
        lepton_mass=constants[{12:'electron',14:'muon',16:'tau'}[abs(probe)]+'_mass_GeV'],
        gf=constants['fermi_constant_GeV_minus2'],pion_mass=constants['pion_mass_GeV'],
        q2_min=constants['q2_min_GeV2'],form_factors=provider)

    ordinary_binding_invalid=False
    if (config.average_over_nucleons and binding=='UseNuclearModel' and
            resolved.child.selection.algorithm.name=='genie::SpectralFunc' and
            not resolved.child.flags.get('native_missing_target_reset',False)):
        support=spectral.remnant_binding_support(resolved.assets,medium.nucleus_mass,
                                                options['initial_mass'])
        # Assets and these masses are immutable manifest constants; no XML
        # coordinate or energy can make this ordinary generated support valid.
        # This specialization preserves the valid p-reset cutoff route.
        ordinary_binding_invalid=bool(support.valid & support.has_spacelike_support)

    def evaluate_one(p,row,rule,vertex_slice=None,state_slice=None):
        tables = resolved.rebind_tables(p)
        if finite_history:
            if vertex_slice is not None or state_slice is not None:
                raise ValueError('Finite history requires complete prior and accepted expectations')
            return sampler_history.spectral_finite_expectation(bind_ff(p),resolved.rebind(p),
                medium,channel,row[0],prior_momentum=prior_momentum,prior_removal=prior_removal,
                prior_collinear=prior_momentum[0]==0 and prior_momentum[1]==0,
                selected_nuclear_fields=selected_nuclear_fields,
                ordinary_binding_invalid=ordinary_binding_invalid,
                num_throws=num_throws,controls=general.Controls(*(p[key] for key in CONTROLS)),
                config=config,rule=rule,table=tables[resolved.table_name],
                pauli_table=tables[resolved.pauli_table_name],assets=resolved.assets,
                **options).prediction
        return general.integral(bind_ff(p),resolved.rebind(p),medium,channel,row[0],
            controls=general.Controls(*(p[key] for key in CONTROLS)),config=config,rule=rule,
            table=tables[resolved.table_name],pauli_table=tables[resolved.pauli_table_name],
            assets=resolved.assets,held_state=held,_vertex_slice=vertex_slice,
            _state_slice=state_slice,_selected_nuclear_fields=selected_nuclear_fields,
            _ordinary_binding_invalid=ordinary_binding_invalid,**options)

    def batch(rule,vertex_slice=None,state_slice=None):
        return jax.jit(lambda p,x:jax.lax.map(lambda row:evaluate_one(p,row,rule,vertex_slice,state_slice),x))
    low, high = batch(coarse), batch(fine)

    @jax.jit
    def predict(p,x):
        return _paired_prediction(low(p,x),high(p,x),numerics,bool(selected))

    def derivative(rule,vertex_slice=None,state_slice=None):
        def columns(p,x):
            start = jnp.array([p[key] for key in selected])
            def at(row):
                def response(values):
                    return evaluate_one(dict(p,**dict(zip(selected,values))),
                        row,rule,vertex_slice,state_slice).total
                uniform_r0_only=(selected==('NUCL-R0',) and config.average_over_nucleons
                    and not finite_history and config.vertex_method=='uniform_volume'
                    and config.vertex_quadrature!='pauli_cdf')
                if uniform_r0_only:
                    # The sole column is replaced below by the exact same
                    # continuous Leibniz operator used for every unclipped
                    # vertex. Uniform volume can never enter the clipped
                    # density fallback, so no discarded moving-node AD graph
                    # needs to be traced or compiled for this selection.
                    primal=response(start)
                    result=jnp.zeros_like(start)
                elif len(selected)<=4:
                    # A few forward directions avoid retaining/recomputing
                    # every nested state and azimuth tape. Both paths take
                    # derivatives of the same complete live expectation.
                    def with_value(values):
                        value=response(values)
                        return value,value
                    result,primal=jax.jacfwd(with_value,has_aux=True)(start)
                else:
                    primal,result=jax.value_and_grad(response)(start)
                if ('NUCL-R0' in selected and config.average_over_nucleons and not finite_history and
                        config.vertex_quadrature != 'pauli_cdf'):
                    index = selected.index('NUCL-R0')
                    clipped = (vertex.realistic_envelope(p['NUCL-R0'],nuclear_target).clipped
                               if config.vertex_method == 'density' else jnp.asarray(False))

                    def continuous_boundary():
                        # On an unclipped native vertex branch R0 moves only
                        # the support endpoint and normalization. Use Leibniz's
                        # derivative of that continuous law, as in the retained
                        # LocalFGM operator, instead of a finite moving-node
                        # artefact. Every other parameter remains live.
                        radius_speed = nuclear_target.a**(1/3)*(3 if config.vertex_method=='density' else 1)
                        radius = p['NUCL-R0']*radius_speed
                        norm = radial_boundary.vertex_normalization(nuclear_target,
                            SimpleNamespace(method=config.vertex_method),radius)
                        density = nuclear.density(radius,nuclear_target) if config.vertex_method=='density' else 1.
                        tables = resolved.rebind_tables(p)
                        if vertex_slice is None or vertex_slice[0] == 0:
                            endpoint = general.fixed_radius(bind_ff(p),resolved.rebind(p),medium,channel,row[0],radius,
                                config=config,rule=rule,table=tables[resolved.table_name],
                                pauli_table=tables[resolved.pauli_table_name],assets=resolved.assets,
                                _state_slice=state_slice,**options).total
                        else:
                            endpoint = jnp.asarray(0.)
                        return radius**2*density*radius_speed/norm*(endpoint-primal)

                    column = jax.lax.cond(row[0] > p[CONTROLS[1]],lambda:jnp.asarray(0.),
                        lambda:jax.lax.cond(clipped,lambda:result[index],continuous_boundary))
                    result = result.at[index].set(column)
                # The CDF already integrates the continuous accepted radial
                # law. Its live derivative includes the endpoint and the
                # normalization in each outgoing-state response. Replacing
                # it with a separately integrated endpoint would introduce
                # unrelated momentum/angular quadrature error, particularly
                # when the physical radius derivative is very small.
                return result
            return jax.lax.map(at,x)
        return jax.jit(columns)

    partials=[];partial_values=[]
    for rule in (coarse,fine):
        if finite_history or resolved.child.flags.get('native_missing_target_reset',False):
            slices=[(None,None)]
        elif config.angular_quadrature=='lab_transfer':
            # The two-dimensional chart already checkpoints each state in
            # its scan. Keep modest rules together to avoid one compiled
            # executable per Gaussian column; large reverse rules still
            # require bounded checkpoints to limit retained memory.
            name=resolved.child.selection.algorithm.name
            grouped=(config.vertex_quadrature=='pauli_cdf' and
                ((config.momentum_partition=='response' and name in
                  ('genie::FGMBodekRitchie','genie::EffectiveSF','genie::SpectralFunc')) or
                 (name=='genie::EffectiveSF' and
                  config.effective_quadrature=='positive_components')))
            slices=([(None,(start,min(start+16,rule.momentum)))
                for start in range(0,rule.momentum,16)] if grouped and rule.momentum>16
                else [(None,None)])
        elif config.average_over_nucleons and config.vertex_quadrature=='gaussian':
            slices=[((start,min(start+4,rule.radius)),None) for start in range(0,rule.radius,4)]
        elif (config.average_over_nucleons and config.vertex_quadrature=='pauli_cdf' and
              config.momentum_partition in ('global','response') and
              resolved.child.selection.algorithm.name in ('genie::FGMBodekRitchie','genie::EffectiveSF','genie::SpectralFunc')):
            # Global rules have `momentum` nodes. Response rules group the
            # same node columns across every interval without renormalizing.
            # Reverse sweeps of many XML columns retain a larger nested
            # angular tape. One column keeps each checkpoint bounded; this
            # only partitions the same normalized rule, never its physics.
            # Three EffectiveSF component laws share each column. A single
            # column keeps those checkpoints bounded even for a few tangents.
            width=1 if len(selected)>4 or config.effective_quadrature=='positive_components' else 2
            slices=[(None,(start,min(start+width,rule.momentum))) for start in range(0,rule.momentum,width)]
        else:
            slices=[(None,None)]
        partials.append(tuple(derivative(rule,v,s) for v,s in slices))
        partial_values.append(tuple(batch(rule,v,s) for v,s in slices))
    def combined(parts):
        return lambda p,x:sum((part(p,x) for part in parts),jnp.zeros((len(x),len(selected)),dtype=jnp.float64))

    def domain(p,row,names):
        if 'QEL-CC-XSecScale' in names and p['QEL-CC-XSecScale'] == 0:
            raise ValueError('Rate-scale positivity boundary')
        if te_width in names and p[te_width] <= 0:
            raise ValueError('TE width derivative requires its positive native branch')
        if not config.average_over_nucleons:
            return
        if row[0] == p[CONTROLS[1]] and names:
            raise ValueError('Native influence cutoff boundary')
        child = resolved.rebind(p)
        fields = {field.field for field in resolved.parameter_fields if field.coordinate in names}
        if 'removal' in fields:
            coordinates = [field.coordinate for field in resolved.parameter_fields if field.field == 'removal']
            if any(p[key] == 0 for key in coordinates):
                raise ValueError('Native removal clamp boundary')
        algorithm = child.selection.algorithm.name
        if algorithm == 'genie::FGMBodekRitchie':
            from ..models.nuclear_map import fermi_momenta
            affected = fields & {'pmax','cutoff'}
            for field in resolved.table_fields:
                if field.coordinate in names and (field.table,field.pdg,field.neutron) == (
                        resolved.table_name,nuclear.table_fermi_momentum(resolved.table,nuclear_target)[1],nuclear_target.neutron):
                    affected.add('kf')
            table = resolved.rebind_tables(p)[resolved.table_name]
            nuclear.derivative_domain(child.parameters.momentum,fermi_momenta(child,0.,table)[0],child.spec,affected)
        elif algorithm == 'genie::EffectiveSF':
            effective.derivative_domain(child.parameters,child.spec,fields)
        elif algorithm == 'genie::SpectralFunc1d' and not child.flags.get('native_missing_target_reset',False):
            if row[0]>p[CONTROLS[1]] and binding!='UseNuclearModel':
                fields=fields-{'cutoff'}
            sampler.derivative_domain(resolved.assets,child.parameters,child.spec,fields,
                include_removal=binding=='UseNuclearModel')
        elif algorithm == 'genie::LocalFGM':
            affected = fields & {'pmax','cutoff','src_fraction','removal'}
            if 'NUCL-R0' in names:
                affected.add('r0')
            if row[0] <= p[CONTROLS[1]]:
                rs = radial.RadialSpec(child.spec,method=config.vertex_method,
                    momentum_dependent=child.flags['momentum_dependent'],force_positive=child.flags['force_positive'])
                radial.derivative_domain(child.parameters.momentum,
                    radial.RadialParameters(p[CONTROLS[0]],child.parameters.removal),child.target,
                    options['initial_mass'],rs,affected,hbarc=medium.local_hbarc,
                    measure_profile='native_accepted_state')
            else:
                kf = nuclear.local_fermi_momentum(0.,child.target,hbarc=medium.local_hbarc)
                nuclear.derivative_domain(child.parameters.momentum,kf,child.spec,affected & {'pmax','cutoff','src_fraction'})
                if 'src_fraction' in affected and child.parameters.momentum.src_fraction in (0.,1.):
                    raise ValueError('SRC endpoint activation requires a one-sided derivative contract')

    def identity(key):
        if key in owners:
            owner,xml = owners[key]
            unit = 'radians' if key == 'CabibboAngle' else 'native'
        elif key in CONTROLS:
            owner = 'genie::VertexGenerator/Default' if key == CONTROLS[0] else spec['algorithm']+'/'+spec['configuration']
            xml,unit = key,'fm' if key == CONTROLS[0] else 'GeV'
        else:
            field = next((field for field in resolved.parameter_fields if field.coordinate == key),None)
            if field is not None:
                owner,xml,unit = field.algorithm.name+'/'+field.algorithm.config,field.xml_key,field.unit
            else:
                field = next(field for field in resolved.table_fields if field.coordinate == key)
                owner = 'genie::FermiMomentumTable/'+field.table
                xml,unit = f'kf@Pdg={field.pdg};species={"n" if field.neutron else "p"}','GeV'
        return Parameter(owner,'resolved XML',key,activity='active' if key in active else 'inactive',units=unit,source_read=xml)
    def validate_parameters(parameters):
        resolved.validate_parameters(parameters)
        if config.effective_quadrature=='positive_components':
            child=resolved.rebind(parameters)
            if not all(bool(h.valid) for h in effective.positive_component_histograms(child.parameters,child.spec)):
                raise NotImplementedError('Positive-component quadrature needs three positive nonempty components; use combined EffectiveSF quadrature for other valid histograms')

    return CompiledNuclearQEL(spec['algorithm'],spec['configuration'],spec['reference_profile'],interaction,
        observable,('energy_GeV',),general.MEASURE,tuple(p0),selected,
        lambda p,x:predict(p,x).total,None,numerics,predict,tuple(combined(parts) for parts in partials),domain,
        tuple(identity(key) for key in p0),tolerances['scaled'],tolerances['radial_relative'],
        tuple(partials),(low,high),tuple(partial_values),parameter_validator=validate_parameters)
