"""Checked Smith–Moniz stationary nuclear density and projected observables."""
import math
from pathlib import Path

import jax
import jax.numpy as jnp

from .compiled import Numerics
from .contracts import Current, Interaction, Measure, Parameter, Status
from .prediction_adapter import compile_prediction
from ..assets import particle_data
from ..models import transverse_enhancement as te
from ..models import nuclear_general, nuclear_smith_moniz as sm, nuclear_smith_moniz_projection as projection
from ..models import nuclear_smith_moniz_integrals as integrals, nuclear_smith_moniz_total as total
from ..models import nuclear_smith_moniz_light as light
from ..models import nuclear_smith_moniz_light_projection as light_projection
from ..models import nuclear_smith_moniz_provider as provider


_UTILITY = 'genie::SmithMonizUtils/Default'


def _resolve_masses(spec, interaction, key, required, asset_root):
    supplied = spec[key]
    assets = spec['assets']
    if not assets:
        return dict(supplied)
    if not isinstance(assets, dict) or set(assets) != {'pdg_table'}:
        raise ValueError('Only a declared ROOT PDG table is supported for Smith–Moniz masses')
    asset = assets['pdg_table']
    if (not isinstance(asset, dict) or set(asset) != {'path', 'sha256'}
            or not isinstance(asset['path'], str) or not asset['path']):
        raise ValueError('Expected a PDG table path and SHA-256 digest')
    path = Path(asset['path'])
    if not path.is_absolute():
        if asset_root is None:
            raise ValueError('Relative PDG table path requires an asset root')
        path = Path(asset_root) / path
    table = particle_data.read(path, expected_sha256=asset['sha256'])
    target, hit, probe = interaction.target, interaction.hit_pdg, interaction.probe_pdg
    codes = {'initial_mass': hit, 'final_mass': 2212 if hit == 2112 else 2112,
             'lepton_mass': probe - (1 if probe > 0 else -1)}
    if target.A >= 4:
        # SetInteraction looks up the residual before dispatching any heavy
        # observable, including densities that do not use it in the amplitude.
        z = target.Z - (hit == 2212)
        codes.update(target_mass=target.pdg, residual_mass=1000000000 + 10000*z + 10*(target.A-1))
    for name, pdg in codes.items():
        if pdg not in table:
            raise ValueError(f'Smith–Moniz {name} for PDG {pdg} is absent from the declared table')
        if table[pdg].mass <= 0:
            raise ValueError(f'Smith–Moniz {name} for PDG {pdg} must be positive')
    result = {name: table[codes[name]].mass for name in required}
    if not isinstance(supplied, dict) or any(
            name not in result or type(value) not in (float, int) or value != result[name]
            for name, value in supplied.items()):
        raise ValueError('Explicit Smith–Moniz masses conflict with the PDG table')
    return result


def compile_smith_moniz(spec, *, interaction, observable, numerics=None, free_parameters=None, asset_root=None):
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    if interaction.target.A < 4:
        return _compile_light(spec, interaction, observable, numerics, free_parameters, asset_root)
    fields = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters', 'assets',
              'selectors', 'constants', 'medium', 'fermi_cell', 'removal_key'}
    if set(spec) != fields or spec['configuration'] not in _CONFIGURATIONS:
        raise NotImplementedError('Explicit resolved Smith–Moniz configuration required')
    target, probe, hit = interaction.target, interaction.probe_pdg, interaction.hit_pdg
    if (target.kind != 'nucleus' or interaction.current != Current.CC or interaction.process != 'QEL' or
            abs(probe) not in (12,14,16) or hit != (2112 if probe > 0 else 2212)):
        raise NotImplementedError('Heavy Smith–Moniz requires the native signed CCQE hit')
    selectors = dict(spec['selectors'])
    table = selectors.pop('FermiMomentumTable', None)
    use_parameters = selectors.pop('UseParametrization',None)
    if type(use_parameters) is not bool:
        raise ValueError('Explicit RFG-UseParametrization selector required')
    active_parametrization=use_parameters and target.A>=6
    ff, owners = _form_factors(selectors,target)
    state = sm.Spec(nuclear_general.Target(target.A,target.Z,hit==2112),probe,ff)
    cell = spec['fermi_cell']
    removal = spec['removal_key']
    if active_parametrization:
        if cell is not None or removal is not None:
            raise ValueError('Parameterized native utility does not consume a table cell or removal XML entry')
        kf_key = None
        fermi_default = nuclear_general.parameterized_fermi_momentum(state.target)
        removal_default = nuclear_general.parameterized_binding_energy(state.target)
    else:
        if table not in ('Default','SuSA') or not isinstance(cell,dict):
            raise ValueError('Explicit native Default/SuSA table and winning species cell required')
        species = 'n' if hit==2112 else 'p'
        if (set(cell) != {'target_pdg','species'} or cell['species'] != species
                or type(cell['target_pdg']) is not int or cell['target_pdg']//100000000 != 10):
            raise ValueError('Invalid resolved native species cell')
        kf_key = f'FermiMomentumTable::{table}::{species}@Pdg={cell["target_pdg"]}'
        fermi_default = None
        removal_default = nuclear_general.binding_energy_per_nucleon(state.target) if removal is None else None
        if removal is not None:
            prefix='RFG-NucRemovalE@Pdg='
            if (not isinstance(removal,str) or not removal.startswith(prefix)
                    or not removal.removeprefix(prefix).isdigit()
                    or (int(removal.removeprefix(prefix))//10000)%1000 != target.Z):
                raise ValueError('Removal override must be the winning configured target-charge key')
    active_nuclear = {key for key in (kf_key,removal) if key is not None}
    if set(spec['parameters']) != set(ff.parameter_keys) | active_nuclear:
        raise ValueError('Exact selected form factors and live nuclear dependencies required')
    names = ('initial_mass', 'final_mass', 'target_mass', 'lepton_mass')
    binned = observable == 'regular_Q2_bin'
    new_bins = {'Q2_bin','outgoing_lepton_bin'}
    needs_residual = binned or observable in (new_bins | {'regular_density_total'})
    required = (*names, 'residual_mass') if needs_residual else names
    medium = _resolve_masses(spec, interaction, 'medium', required, asset_root)
    if set(medium) != set(required):
        raise ValueError('Explicit physical masses required')
    constants = dict(spec['constants'])
    if set(constants) != set(sm.Constants._fields) or any(type(v) not in (float, int) or not math.isfinite(v) or v <= 0
                                                        for v in (*constants.values(), *medium.values())):
        raise ValueError('Positive finite masses and model constants required')
    model_constants = sm.Constants(**constants)
    numerics = Numerics(order=16, relative_tolerance=3e-6) if numerics is None else numerics
    if not isinstance(numerics, Numerics):
        raise TypeError('Typed Numerics required')

    def state_medium(p):
        kf = p[kf_key] if kf_key is not None else fermi_default
        binding = jnp.maximum(p[removal],0.) if removal is not None else removal_default
        return sm.Medium(*(medium[name] for name in names),kf,binding)

    standard_ff = (ff.elastic_model=='BBA07' and ff.current_model=='LwlynSmithCC'
                   and ff.enhancement is None
                   and (ff.axial_model!='ZExp' or (ff.kmax==4 and ff.q4_limit)))
    grouped_ff = _grouped_form_factors(ff)

    def checked(result):
        if not (standard_ff or grouped_ff):
            return result
        gradient = jnp.where(result.gradient_status == Status.UNQUALIFIED,
                             result.value_status,result.gradient_status)
        return result._replace(gradient_status=gradient)

    def apply(child, p, row, **options):
        physics = {key:p[key] for key in ff.parameter_keys}
        result = child(physics, state_medium(p), state, *row, constants=model_constants, **options)
        return checked(result)

    coarse = None
    if observable == 'd3Sigma_dQ2_dnu_dp':
        coordinates = ('energy_GeV', 'Q2_GeV2', 'nu_GeV', 'momentum_GeV')
        measure = sm.MEASURE
        fine = lambda p, row: apply(sm.density, p, row)
    elif observable in ('native96_d2Sigma_dQ2_dnu', 'refined_d2Sigma_dQ2_dnu'):
        coordinates = ('energy_GeV', 'Q2_GeV2', 'nu_GeV')
        measure = projection.MEASURE

        def projected(order):
            return lambda p, row: apply(projection.density, p, row, order=order)

        if observable == 'native96_d2Sigma_dQ2_dnu':
            fine = projected(96)
        else:
            coarse, fine = projected(numerics.order), projected(2*numerics.order)
    elif observable in light.HIT_POINT_MEASURES:
        coordinates = ('energy_hit_rest_GeV','energy_lab_GeV','hit_invariant_mass_GeV','Q2_GeV2')
        measure = light.HIT_POINT_MEASURES[observable]
        hit_state = light.Spec(target,probe,ff)

        def fine(p,row):
            physics={key:p[key] for key in ff.parameter_keys}
            energy = jnp.where(jnp.isfinite(row[1]) & (row[1] > 0.), row[0], jnp.nan)
            return checked(light.differential(physics,hit_state,energy,row[3],
                initial_mass=medium['initial_mass'],final_mass=medium['final_mass'],
                lepton_mass=medium['lepton_mass'],constants=model_constants,
                lab_energy=row[1],hit_invariant_mass=row[2],observable=observable))

    elif observable == 'd2Sigma_dEprime_dcostheta':
        coordinates = ('energy_GeV','Eprime_GeV','costheta')
        measure = Measure(('Eprime','costheta'), 'GeV^-3', 'per_nucleus',
                          support_description='Laboratory transform of native96 Smith–Moniz density')

        def fine(p,row):
            physics = {key:p[key] for key in ff.parameter_keys}
            nuclear = state_medium(p)
            selected = provider.MediumSelection(nuclear,None,
                                                 cell['target_pdg'] if cell is not None else None,removal)
            return checked(provider.lepton_differential(
                physics,state,selected,*row,constants=model_constants,
            ))

    elif observable in new_bins:
        q2 = observable=='Q2_bin'
        coordinates = (('energy_GeV','Q2_lower_GeV2','Q2_upper_GeV2') if q2 else
                       ('energy_GeV','Eprime_lower_GeV','Eprime_upper_GeV','costheta_lower','costheta_upper'))
        measure = Measure((), 'GeV^-2', 'per_nucleus', kind='integral',
                          support_description='Phase-space-clipped native96 Smith–Moniz finite bin')

        def integrated_bin(order):
            def point(p,row):
                edges = (dict(q2_lower=row[1],q2_upper=row[2]) if q2 else
                         dict(energy_bin=(row[1],row[2]),cosine_bin=(row[3],row[4])))
                return apply(total.integral,p,(row[0],medium['residual_mass']),
                             q_order=order,nu_order=2*order,**edges)
            return point

        coarse,fine = integrated_bin(numerics.order), integrated_bin(2*numerics.order)

    elif binned:
        coordinates = ('energy_GeV', 'Q2_lower_GeV2', 'Q2_upper_GeV2')
        measure = Measure((), 'GeV^-2', 'per_nucleus', kind='integral',
                          support_description='Regular Q² bin over the full source ν interval')
        def binned_rule(order):
            return lambda p, row: apply(integrals.integral, p, (row[0], medium['residual_mass'], *row[1:]),
                                        q_order=order, nu_order=order)
        coarse, fine = binned_rule(numerics.order), binned_rule(2*numerics.order)
    elif needs_residual:
        coordinates = ('energy_GeV',)
        measure = Measure((), 'GeV^-2', 'per_nucleus', kind='total',
                          support_description='Regular density-domain total with native96 momentum projection')

        def integrated(order):
            return lambda p, row: apply(total.integral, p, (*row, medium['residual_mass']),
                                        q_order=order, nu_order=2*order)

        coarse, fine = integrated(numerics.order), integrated(2*numerics.order)
    else:
        raise NotImplementedError('Unimplemented Smith–Moniz observable; native Q² density and adaptive owning total are distinct')

    def boundary(p, _, selected):
        removal_clamp = (p[removal]==0.) if removal in selected else False
        rate = 'QEL-CC-XSecScale'
        rate_cut = (p[rate]==0.) if rate in selected else False
        return removal_clamp | rate_cut

    def available(p, points, selected):
        if grouped_ff:
            if observable in light.HIT_POINT_MEASURES:
                cap = points[:,3]
            elif observable in ('d3Sigma_dQ2_dnu_dp','native96_d2Sigma_dQ2_dnu','refined_d2Sigma_dQ2_dnu'):
                cap = points[:,1]
            elif observable == 'regular_Q2_bin':
                cap = points[:,2]
            else:
                # Laboratory predictions and clipped integrals use nu >= 0,
                # so their outgoing momenta and energies cannot exceed E.
                cap = 4*points[:,0]**2
            return _regular_grouped_form_factors(p,ff,jnp.max(cap),medium['initial_mass'])
        if not standard_ff:
            return False
        regular = p['AnomMagnMoment-P']!=0.
        for family in ('Gep','Gmp'):
            regular &= jnp.all(jnp.array([p[f'BBA07-{family}-b{i}'] for i in range(1,4)])>0.)
        if ff.axial_model=='ZExp':
            regular &= (p['QEL-Tcut']>0.)&(p['QEL-T0']<p['QEL-Tcut'])
        else:
            regular &= p['QEL-Ma']>0.
        if ff.axial_model=='MArun':
            energy_axis = 1 if observable in light.HIT_POINT_MEASURES else 0
            regular &= points[:,energy_axis]+p['QEL-E0']>0.
        return regular

    def identity(key):
        nuclear_activity = 'inactive' if observable in light.HIT_POINT_MEASURES else 'active'
        if key == kf_key:
            return Parameter(_UTILITY, 'FermiMomentumTable/'+table, key, activity=nuclear_activity, units='GeV')
        if key == removal:
            return Parameter(_UTILITY, 'CommonParamList/FermiGas', key, activity=nuclear_activity, units='GeV')
        if key in owners:
            owner,source=owners[key]
            return Parameter(owner,'resolved XML',key,activity='active',units=_ff_units(source),source_read=source)
        inactive = key == 'QEL-CC-XSecScale' and observable == 'd3Sigma_dQ2_dnu_dp'
        return Parameter('genie::SmithMonizQELCCPXSec/'+spec['configuration'],'resolved XML',key,
                         activity='inactive' if inactive else 'active',units='1')

    # Map complete phase-space integrals one row at a time. Batching a
    # conditional over beam energies evaluates its inactive panels as well.
    sequential_rows = observable in new_bins or observable == 'regular_density_total'
    return compile_prediction(spec, interaction=interaction, observable=observable, coordinates=coordinates,
                              measure=measure, fine=fine, coarse=coarse, numerics=numerics,
                              sequential_rows=sequential_rows, free_parameters=free_parameters, registry=tuple(map(identity, spec['parameters'])),
                              boundary=boundary,available=available)


_CONFIGURATIONS = ('Default','Dipole','ZExp','RunningMA')
_ELASTIC = {f'genie::{name}ELFormFactorsModel':name
            for name in ('BBA03','BBA05','BBA07','Dipole','Galster')}
_ELASTIC['genie::ZExpELFormFactorModel']='ZExp'
_AXIAL = {f'genie::{name}AxialFormFactorModel':name for name in ('Dipole','ZExp','MArun')}


def _ff_units(name):
    if name in ('QEL-T0','QEL-Tcut','BBA03-Q2Max') or name.startswith('MagFF_RT_B'):
        return 'GeV^2'
    return 'GeV' if name in ('QEL-Ma','QEL-E0','QEL-Mv','EL-Mv') else '1'


def _form_factors(selectors,target):
    elastic_owner=selectors.pop('ElasticFormFactorsModel',None)
    axial_owner=selectors.pop('AxialFormFactorModel',None)
    current_owner=selectors.pop('FormFactorsAlg',None)
    if any(not isinstance(x,str) or '/' not in x for x in (elastic_owner,axial_owner,current_owner)):
        raise ValueError('Explicit resolved Smith–Moniz form-factor child identities required')
    try:
        elastic=_ELASTIC[elastic_owner.split('/',1)[0]]
        axial=_AXIAL[axial_owner.split('/',1)[0]]
        current={'genie::LwlynSmithFFCC':'LwlynSmithCC',
                 'genie::MKFFCC':'MKCC'}[current_owner.split('/',1)[0]]
    except KeyError as exc:
        raise NotImplementedError('Unknown Smith–Moniz charged-current provider') from exc
    def expansion(model,order_flag,q4_flag):
        if model!='ZExp':
            return 4,True
        order,q4=selectors.pop(order_flag,None),selectors.pop(q4_flag,None)
        if type(order) is not int or order<1 or type(q4) is not bool:
            raise ValueError('Explicit per-provider z-expansion order and Q4 selector required')
        return order,q4
    ek,eq=expansion(elastic,'ElasticKmax','ElasticQ4limit')
    ak,aq=expansion(axial,'QEL-Kmax','QEL-Q4limit')
    isoscalar=selectors.pop('isIsoscalarNucleon',None) if elastic=='Galster' else False
    if type(isoscalar) is not bool:
        raise ValueError('Explicit Galster mass convention required')
    enable_te=selectors.pop('UseElFFTransverseEnhancement',False)
    if type(enable_te) is not bool:
        raise ValueError('Explicit transverse-enhancement switch required')
    enhancement,te_owner=None,None
    if enable_te:
        te_owner=selectors.pop('TransverseEnhancement',None)
        keys=selectors.pop('TransverseEnhancementMapKeys',None)
        if (not isinstance(te_owner,str) or not te_owner.startswith('genie::TransverseEnhancementFFModel/')
                or not isinstance(keys,(tuple,list))):
            raise ValueError('Explicit transverse-enhancement child and loaded map keys required')
        enhancement=te.select(keys,target_a=target.A,target_z=target.Z)
    if selectors:
        raise ValueError('Unexpected Smith–Moniz form-factor selectors')
    # Leave the old default object identity intact for its retained seals.
    ff=sm.FormFactors(elastic,axial,ak,aq,ek if elastic=='ZExp' else None,
        eq if elastic=='ZExp' else None,isoscalar,enhancement,current)
    groups=ff.coordinates
    owners={coordinate:(elastic_owner,name) for name,coordinate in groups['elastic'].items()}
    owners.update({coordinate:(axial_owner,name) for name,coordinate in groups['axial'].items()})
    if enhancement is not None:
        owners.update({key:(te_owner,key) for key in enhancement.active_keys})
    return ff,owners



def _grouped_form_factors(ff):
    if ff.axial_model != 'Dipole' or ff.enhancement is not None:
        return False
    return (ff.elastic_model in ('Dipole', 'BBA05') or
            (ff.current_model, ff.elastic_model) in (('LwlynSmithCC', 'BBA03'), ('MKCC', 'Galster')))


def _split_bernstein(coefficients, fraction):
    """Left and right Bernstein coefficients at one de Casteljau subdivision."""
    levels = [coefficients]
    for _ in range(coefficients.shape[-1] - 1):
        previous = levels[-1]
        levels.append((1 - fraction) * previous[..., :-1] + fraction * previous[..., 1:])
    left = jnp.stack([level[..., 0] for level in levels], axis=-1)
    right = jnp.stack([level[..., -1] for level in reversed(levels)], axis=-1)
    return left, right


def _positive_bernstein_interval(coefficients, margin):
    """Certify positivity, refining only panels whose coefficient signs are inconclusive."""
    # Bernstein coefficients can straddle a narrow regular minimum
    # even when the quartic itself stays positive throughout the interval.
    # Depth-first subdivision needs only one pending sibling per level.
    max_depth = 48
    stack = jnp.zeros((max_depth+1, 5), dtype=coefficients.dtype).at[0].set(coefficients)
    levels = jnp.zeros(max_depth+1, dtype=jnp.int32)

    def visit(state):
        stack, levels, size, valid = state
        top = size - 1
        panel = stack[top]
        depth = levels[top]
        endpoints_ok = (panel[0] > margin) & (panel[-1] > margin)
        unresolved = jnp.any(panel <= margin)
        valid &= endpoints_ok & (~unresolved | (depth < max_depth))
        def divide():
            left, right = _split_bernstein(panel,.5)
            return (stack.at[top].set(left).at[size].set(right),
                    levels.at[top].set(depth+1).at[size].set(depth+1), size+1)
        stack, levels, size = jax.lax.cond(valid & unresolved,divide,lambda:(stack,levels,top))
        return stack, levels, size, valid

    return jax.lax.while_loop(lambda state: (state[2] > 0) & state[3], visit,
                              (stack, levels, jnp.int32(1), jnp.all(jnp.isfinite(coefficients))))[3]


def _regular_bba05_denominators(params, maximum_q2, hit_mass):
    # For y = tau/(1+tau), (1-y)^4 D(tau) has Bernstein coefficients
    # b_j / C(4,j). Certify positivity on the requested finite interval.
    # Include the safe Q² argument used on inactive density branches.
    cap = jnp.maximum(.1, maximum_q2)
    endpoint = cap / (4 * hit_mass**2 + cap)
    coefficients = jnp.array([
        [1., *[params[f'BBA05-{family}-b{j}'] / math.comb(4, j) for j in range(1, 5)]]
        for family in ('Gep', 'Gmp', 'Gen', 'Gmn')
    ])
    # Bound roundoff along the longest subdivision path, including the
    # first cut at the requested endpoint. Endpoints at a pole must fail.
    margin = 512 * jnp.finfo(coefficients.dtype).eps * jnp.max(jnp.abs(coefficients), axis=1)
    panels, _ = _split_bernstein(coefficients, endpoint)
    return jnp.all(jax.lax.map(lambda pair: _positive_bernstein_interval(*pair), (panels,margin)))


def _regular_grouped_form_factors(p, ff, maximum_q2, hit_mass):
    elastic = ff.coordinates['elastic']
    params = {key:p[coordinate] for key,coordinate in elastic.items()}
    regular = p[ff.coordinates['axial']['QEL-Ma']] > 0.
    if ff.elastic_model == 'Dipole':
        return regular & (params['QEL-Mv'] > 0.)
    if ff.elastic_model == 'BBA05':
        return regular & _regular_bba05_denominators(params, maximum_q2, hit_mass)
    regular &= params['EL-Mv'] > 0.
    if ff.elastic_model=='Galster':
        return regular & (params['Galster-Gen-p']>=0.)
    cut = params['BBA03-Q2Max']
    cap = jnp.maximum(.1,jnp.maximum(cut,maximum_q2))
    # Positive Bernstein coefficients certify each rational denominator
    # on the complete transfer interval, including the frozen argument.
    for family in ('Gep','Gmp','Gmn'):
        coefficients = [1.]+[params[f'BBA03-{family}-a{2*j}'] for j in range(1,7)]
        for k in range(1,7):
            bernstein = sum(coefficients[j]*cap**j*math.comb(k,j)/math.comb(6,j)
                            for j in range(k+1))
            regular &= jnp.isfinite(bernstein) & (bernstein>0.)
    return (regular & (cut>0.) & (params['AnomMagnMoment-P']!=0.)
            & (params['BBA03-Gen-b']>=0.))


def _compile_light(spec, interaction, observable, numerics, free_parameters, asset_root):
    fields = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters', 'assets',
              'selectors', 'constants', 'masses'}
    if set(spec) != fields:
        raise ValueError('Explicit portable Smith–Moniz light configuration required')
    if spec['configuration'] not in _CONFIGURATIONS:
        raise NotImplementedError('A resolved light Smith–Moniz FF configuration is required')
    target, probe, hit = interaction.target, interaction.probe_pdg, interaction.hit_pdg
    if (interaction.current != Current.CC or interaction.process != 'QEL'
            or abs(probe) not in (12,14,16) or hit != (2112 if probe > 0 else 2212)):
        raise NotImplementedError('Native Smith–Moniz CCQE needs the matching signed hit species')
    ff, owners = _form_factors(dict(spec['selectors']),target)
    axial = ff.axial_model
    if set(spec['parameters']) != set(ff.parameter_keys):
        raise ValueError('Complete selected Smith–Moniz form-factor tree required')
    state = light.Spec(target, probe, ff)
    constants = spec['constants']
    expected_masses = {'initial_mass', 'final_mass', 'lepton_mass'}
    masses = _resolve_masses(spec, interaction, 'masses', expected_masses, asset_root)
    if (set(constants) != {'gf', 'w_mass', 'pion_mass', 'q2_min'} or set(masses) != expected_masses
            or any(type(v) not in (int,float) or not math.isfinite(v) or v <= 0
                   for v in (*constants.values(), *masses.values()))):
        raise ValueError('Explicit finite positive native masses and constants required')
    options = dict(masses, q2_min=constants['q2_min'],
                   constants=sm.Constants(**{k:v for k,v in constants.items() if k!='q2_min'}))
    numerics = Numerics(order=96, relative_tolerance=3e-7) if numerics is None else numerics
    standard_profile = (ff.current_model=='LwlynSmithCC' and ff.elastic_model=='BBA07'
                        and ff.enhancement is None and (axial!='ZExp' or (ff.kmax==4 and ff.q4_limit)))
    grouped_profile = _grouped_form_factors(ff)
    moving_hit = observable in light.HIT_POINT_MEASURES or observable in ('light_hit_Q2_bin', 'light_hit_owning_total')
    energy_axes = (('energy_hit_rest_GeV', 'energy_lab_GeV', 'hit_invariant_mass_GeV')
                   if moving_hit else ('energy_GeV',))

    def frame(row):
        if moving_hit:
            # A finite positive lab beam is required even if the FF ignores it.
            energy = jnp.where(jnp.isfinite(row[1]) & (row[1] > 0.), row[0], jnp.nan)
            return energy, dict(lab_energy=row[1], hit_invariant_mass=row[2])
        return row[0], {}

    def checked_response(result):
        if not (standard_profile or grouped_profile):
            return result
        gradient = jnp.where(result.gradient_status == Status.UNQUALIFIED,
                             result.value_status,result.gradient_status)
        return result._replace(gradient_status=gradient)

    def available(p, points, _selected):
        if grouped_profile:
            _,_,_,_,maximum,allowed,_,_ = light._kinematics(points[:,0],state,
                masses['initial_mass'],masses['final_mass'],masses['lepton_mass'],constants['q2_min'],
                hit_invariant_mass=points[:,2] if moving_hit else None)
            return _regular_grouped_form_factors(p,ff,jnp.max(jnp.where(allowed,maximum,0.)),masses['initial_mass'])
        if not standard_profile:
            return False
        regular = p['AnomMagnMoment-P'] != 0.
        for family in ('Gep','Gmp'):
            regular &= jnp.all(jnp.array([p[f'BBA07-{family}-b{i}'] for i in range(1,4)])>0.)
        if axial == 'ZExp':
            regular &= (p['QEL-Tcut']>0.) & (p['QEL-T0']<p['QEL-Tcut'])
        else:
            regular &= p['QEL-Ma']>0.
        if axial == 'MArun' and target.A > 2:
            regular &= jnp.all(points[:,1 if moving_hit else 0]+p['QEL-E0']>0.)
        return regular

    def boundary(p, _points, selected):
        scale='QEL-CC-XSecScale'
        return (p[scale]==0.) if scale in selected else False

    history = None
    if observable == 'light_dSigma_dQ2' or observable in light.HIT_POINT_MEASURES:
        coordinates = (*energy_axes, 'Q2_GeV2')
        chart = 'native_hit_dSigma_dQ2' if observable == 'light_dSigma_dQ2' else observable
        result_measure = light.HIT_POINT_MEASURES[chart]

        def fine(p,row):
            energy, hit = frame(row)
            return checked_response(light.differential(p, state, energy, row[-1], observable=chart, **options, **hit))
    elif observable == 'light_dSigma_dEprime':
        coordinates = ('energy_GeV', 'Eprime_GeV')
        result_measure = Measure(('Eprime',), 'GeV^-3', 'per_nucleus', kind='density',
                                 support_description='Stationary struck nucleon, full lepton azimuth')
        fine = lambda p, row: checked_response(light_projection.energy_density(p, state, *row, **options))
    elif observable == 'light_outgoing_lepton_bin':
        coordinates = ('energy_GeV', 'Eprime_lower_GeV', 'Eprime_upper_GeV',
                       'costheta_lower', 'costheta_upper')
        result_measure = Measure((), 'GeV^-2', 'per_nucleus', kind='integral',
                                 support_description='Energy and cosine bin along the stationary two-body curve')

        def projected(order):
            return lambda p, row: checked_response(
                light_projection.energy_angle_bin(p, state, *row, order=order, **options))

        history, fine = projected(numerics.order), projected(2*numerics.order)
    elif observable in ('light_Q2_bin', 'light_owning_total', 'light_hit_Q2_bin', 'light_hit_owning_total'):
        binned = observable in ('light_Q2_bin', 'light_hit_Q2_bin')
        coordinates = (*energy_axes, 'Q2_lower_GeV2', 'Q2_upper_GeV2') if binned else energy_axes
        result_measure = light.Q2_INTEGRAL
        if not binned:
            result_measure = Measure((), 'GeV^-2', 'per_nucleus', kind='total',
                                     support_description='One-dimensional native owning-total equation')

        def integrated(order):
            def point(p,row):
                energy, hit = frame(row)
                ends = dict(q2_lower=row[-2],q2_upper=row[-1]) if binned else {}
                return checked_response(light.integral(p,state,energy,order=order,**options,**hit,**ends))
            return point

        history, fine = integrated(numerics.order), integrated(2*numerics.order)
    else:
        raise NotImplementedError('Unknown light Smith–Moniz observable')

    def identify(key):
        inactive = key == 'QEL-E0' and target.A <= 2
        owner,source=owners.get(key,(spec['algorithm']+'/'+spec['configuration'],key))
        return Parameter(owner,'resolved XML',key,activity='inactive' if inactive else 'active',
                         units=_ff_units(source),source_read=source)

    return compile_prediction(spec, interaction=interaction, observable=observable,
        coordinates=coordinates, measure=result_measure, fine=fine, coarse=history,
        numerics=numerics, free_parameters=free_parameters,
        registry=tuple(identify(key) for key in spec['parameters']),
        boundary=boundary,available=available)
