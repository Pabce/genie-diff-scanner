"""Resolved Pais stationary and explicit-hit projections and QELXSec owning totals."""
from dataclasses import replace

import jax
import jax.numpy as jnp

from .compiled import Numerics
from .contracts import Measure, Parameter, Prediction, Status
from .free_ccqe import AXIAL_MODELS
from .nuclear_elastic import _ELASTIC_MODELS
from .prediction_adapter import compile_prediction
from ..models import elastic_outgoing, free_weak, free_weak_projection as projection, strange_pais as density
from ..models import transverse_enhancement as te
from ..models.elastic_form_factors import axial_parameter_keys, elastic_parameter_keys, transverse_radicand
from ..numerics.moving_boundary import gauss_legendre


def compile_observables(spec, *, interaction, observable, numerics, free_parameters):
    from .strange_pais import (ALGORITHM, AXIAL_KEYS, CONSTANTS, DELTA_S, ELASTIC_KEYS,
                              HIT_BY_HYPERON, INTEGRATOR, SU3_KEYS, SELECTORS)
    selectors = dict(spec['selectors'])
    representation = selectors.pop('state_representation', 'stationary')
    if representation not in ('stationary','hit_four_vector'):
        raise ValueError('Explicit Pais stationary or hit four-vector representation required')
    moving = representation == 'hit_four_vector'
    grouped = selectors.pop('form_factor_layout', None) == 'grouped'
    assume_free = selectors.pop('assume_free_nucleon', None)
    if (type(assume_free) is not bool or selectors.pop('FormFactorsAlg', None) != DELTA_S or
            selectors.pop('XSec-Integrator', None) != INTEGRATOR):
        raise ValueError('Explicit Pais DeltaS and QELXSec branches required')
    elastic_owner = selectors.pop('ElasticFormFactorsModel', '')
    axial_owner = selectors.pop('AxialFormFactorModel', '')
    elastic = _ELASTIC_MODELS.get(elastic_owner.split('/')[0])
    axial = AXIAL_MODELS.get(axial_owner.split('/')[0])
    if elastic is None or axial is None or '/' not in elastic_owner or '/' not in axial_owner:
        raise NotImplementedError('Valid native elastic and axial child identities required')
    if not grouped and (elastic_owner != SELECTORS['ElasticFormFactorsModel'] or
                        axial_owner != SELECTORS['AxialFormFactorModel']):
        raise ValueError('Alternate child selectors require separate parameter groups')

    def topology(provider, group):
        if provider != 'ZExp':
            return 4, True
        order, q4 = selectors.pop(group+'Kmax', None), selectors.pop(group+'Q4limit', None)
        if type(order) is not int or order < 1 or type(q4) is not bool:
            raise ValueError('Resolve the order and Q4 constraint separately for each z expansion')
        return order, q4

    ek, eq4 = topology(elastic, 'Elastic')
    ak, aq4 = topology(axial, 'Axial')
    isoscalar = selectors.pop('isIsoscalarNucleon', None) if elastic == 'Galster' else False
    use_te = selectors.pop('UseElFFTransverseEnhancement', None)
    if type(isoscalar) is not bool or type(use_te) is not bool:
        raise ValueError('Resolve the Galster and transverse-enhancement switches')
    target, hit, probe = interaction.target, interaction.hit_pdg, interaction.probe_pdg
    hyperon = int(interaction.native_channel.partition('=')[2])
    selection, te_owner = None, None
    if use_te:
        if not grouped:
            raise ValueError('TE requires a separate consumer group')
        te_owner = selectors.pop('TransverseEnhancement', '')
        keys = selectors.pop('TransverseEnhancementMapKeys', None)
        if not te_owner.startswith('genie::TransverseEnhancementFFModel/') or not isinstance(keys, (list, tuple)):
            raise ValueError('Resolved TE child and map keys required')
        if target.kind == 'nucleus':
            selection = te.select(keys, target_a=target.A, target_z=target.Z)
            selection = replace(selection, loaded_keys=selection.active_keys)
    if selectors:
        raise ValueError('Unconsumed Pais selectors')
    groups = {'elastic': (elastic_owner, elastic_parameter_keys(elastic, ek) if grouped else ELASTIC_KEYS),
              'axial': (axial_owner, axial_parameter_keys(axial, ak) if grouped else AXIAL_KEYS),
              'strange': (DELTA_S, SU3_KEYS)}
    if selection is not None:
        groups['transverse_enhancement'] = (te_owner, selection.active_keys)

    def coordinate(group, key):
        return f'{group}::{key}' if grouped else key

    registry = {'CabibboAngle': Parameter(ALGORITHM+'/Default','resolved XML','CabibboAngle',activity='active')}
    neutron_only = ('BBA03-Gen-', 'BBA03-Gmn-', 'BBA05-Gen-', 'BBA05-Gmn-',
                    'BBA07-Gen-', 'BBA07-Gmn-', 'QEL-Z_AN-', 'QEL-Z_BN-')
    for group, (owner, keys) in groups.items():
        for key in keys:
            inactive = ((group == 'elastic' and hyperon == 3122 and
                         (key.startswith(neutron_only) or key in ('AnomMagnMoment-N', 'QEL-Gen0',
                          'QEL-Gmn0', 'Galster-Gen-lambda', 'Galster-Gen-p'))) or
                        (group == 'axial' and axial == 'MArun' and target.A <= 2 and key == 'QEL-E0'))
            registry[coordinate(group,key)] = Parameter(owner,'resolved XML',key,
                activity='inactive' if inactive else 'active')
    if set(spec['parameters']) != set(registry):
        raise ValueError('Exact resolved Pais parameter coordinates required')

    m = CONSTANTS['hit_masses'][str(hit)]
    recoil = CONSTANTS['hyperon_masses'][str(hyperon)]
    ml = CONSTANTS['cc_lepton_masses'][str(abs(probe))] if interaction.current.value == 'CC' else 0.
    dc = dict(hit_mass=m,hyperon_mass=recoil,lepton_mass=ml,gf=CONSTANTS['gf'],pion_mass=CONSTANTS['pion_mass'],
              elastic_model=elastic,axial_model=axial,elastic_isoscalar=isoscalar,elastic_kmax=ek,axial_kmax=ak,
              elastic_q4_limit=eq4,axial_q4_limit=aq4,enhancement_selection=selection)
    mismatch = hit != HIT_BY_HYPERON[hyperon]
    centers = (target.Z if hit == 2212 else target.A-target.Z) if target.kind == 'nucleus' else 0
    effective_free = assume_free and observable != 'total'
    empty = mismatch or (not effective_free and centers == 0)

    def evaluate(p, energy, q, invariant_mass, lab_energy):
        data = {group:{key:p[coordinate(group,key)] for key in keys} for group, (_,keys) in groups.items()}
        enhancement = data.pop('transverse_enhancement',None)
        return density.prediction({'CabibboAngle':p['CabibboAngle'],'form_factors':data},energy,q,
            target=target,hit_pdg=hit,probe_pdg=probe,current=interaction.current,hyperon_pdg=hyperon,
            assume_free_nucleon=effective_free,enhancement_parameters=enhancement,
            threshold_mass=invariant_mass,form_factor_energy=lab_energy,**dc)

    def pack(value, valid, boundary):
        status = jnp.where(valid & jnp.isfinite(value),jnp.where(value == 0,Status.PHYSICAL_ZERO,Status.OK),Status.INVALID_INPUT)
        gradient = jnp.where((status <= Status.PHYSICAL_ZERO) & boundary,Status.UNDEFINED_DERIVATIVE,status)
        return Prediction(jnp.atleast_1d(jnp.where(valid,value,jnp.nan)),jnp.atleast_1d(status),
                          jnp.atleast_1d(gradient),jnp.full((1,),jnp.nan))

    qmin = free_weak.NATIVE_Q2_MIN
    join = coordinate('elastic','BBA03-Q2Max') if elastic == 'BBA03' else None
    width = coordinate('transverse_enhancement',selection.width_key) if selection is not None and selection.active_keys else None
    q2_coordinate = 'Q2_GeV2'
    eprime = 'Eprime_GeV'
    bounds = ('Eprime_lower_GeV','Eprime_upper_GeV')
    coordinates = {'dSigma_dQ2':(q2_coordinate,), 'dSigma_dEprime':(eprime,), 'total':(), 'support_split_total':(),
                   'Q2_bin':('Q2_lower_GeV2','Q2_upper_GeV2'), 'lepton_energy_bin':bounds,
                   'lepton_energy_angle_bin':bounds+('costheta_lower','costheta_upper')}
    if observable not in coordinates:
        raise NotImplementedError('Pais supports Q² and outgoing-energy densities, finite bins and totals')
    point = observable in ('dSigma_dQ2','dSigma_dEprime')
    density_projection = moving and observable == 'dSigma_dEprime'

    amplitude = coordinate('transverse_enhancement',selection.amplitude_key) if width is not None else None

    def seams(p,q):
        if width is None:
            return jnp.zeros_like(q,dtype=bool)
        rt,overflow=transverse_radicand(q,p[amplitude],p[width])
        return (p[width] == 0.) | (rt == 0.) | overflow


    def initial_state(row):
        energy = row[0]
        valid = jnp.isfinite(energy) & (energy > 0.)
        if not moving:
            return energy, energy, m, valid, row[1:]
        hit_p4 = row[1:5]
        momentum = jnp.linalg.norm(hit_p4[:3])
        invariant2 = (hit_p4[3]-momentum)*(hit_p4[3]+momentum)
        valid &= jnp.all(jnp.isfinite(hit_p4)) & (hit_p4[3] > momentum)
        invariant_mass = jnp.sqrt(jnp.where(valid,invariant2,m*m))
        rest = energy*(hit_p4[3]-hit_p4[2])/invariant_mass
        return energy, rest, invariant_mass, valid, row[5:]

    def differential(p, row):
        lab, energy, invariant_mass, valid_state, positions = initial_state(row)
        position = positions[0]
        q = position if observable == 'dSigma_dQ2' else projection.q2_from_energy(energy,position,m,recoil)
        value = evaluate(p,energy,q if observable == 'dSigma_dQ2' else jnp.maximum(q,0.),
                         invariant_mass,lab)
        active = jnp.asarray(True)
        if observable == 'dSigma_dEprime':
            low, high, above = free_weak.weak_q2_limits(energy,m,recoil,ml)
            active = above & (q >= low) & (q <= high) & (position >= ml)
        threshold = ((recoil+ml)**2-invariant_mass**2)/(2*invariant_mass)
        fixed_zero = (~active) | empty | (energy <= threshold)
        value_status = jnp.where((value.value_status <= Status.PHYSICAL_ZERO) & fixed_zero,
                                 Status.PHYSICAL_ZERO,value.value_status)
        scale = 2*m if observable == 'dSigma_dEprime' else 1.
        valid_position = valid_state & jnp.isfinite(position) & ((position >= 0.) | (observable == 'dSigma_dQ2'))
        value_status = jnp.where(valid_position,value_status,Status.INVALID_INPUT)
        values = jnp.where(valid_position,jnp.where(fixed_zero & (value_status <= Status.PHYSICAL_ZERO),0.,scale*value.values),jnp.nan)
        derivative_boundary = ((~fixed_zero) & ((value.values == 0.) | seams(p,q) |
                               (False if join is None else q == p[join])))
        gradient = jnp.where((value_status <= Status.PHYSICAL_ZERO) & derivative_boundary,
                             Status.UNDEFINED_DERIVATIVE,value_status)
        return value._replace(values=values,value_status=value_status,gradient_status=gradient)

    def integral(rule):
        def integrate_nodes(p, state_energy, lab, invariant_mass, q, weight, valid, boundary=False):
            result = evaluate(p,jnp.where(jnp.any(weight > 0.),state_energy,1.),
                              jnp.where(weight > 0.,q,qmin),invariant_mass,jnp.where(valid,lab,1.))
            good = jnp.all((weight == 0.) | (result.value_status[0] <= Status.PHYSICAL_ZERO))
            value = jnp.sum(weight*jnp.where(weight > 0.,result.values[0],0.))
            # Some clamp zeros are smooth inside a total. An all-zero weighted
            # region remains unqualified unless the geometry proved it closed.
            boundary |= jnp.any((weight > 0.) & ((value == 0.) | seams(p,q)))
            return pack(value,valid & good,boundary)

        def at(p, row):
            lab, energy, invariant_mass, valid, positions = initial_state(row)
            low, high, above = free_weak.weak_q2_limits(energy,invariant_mass,recoil,ml)
            if density_projection:
                geometry = elastic_outgoing.geometry(lab,row[1:5],0.,ml,recoil)
                qlo,qhi = geometry.q2_bounds
                lo = jnp.maximum(low,qlo)
                hi = jnp.maximum(lo,jnp.minimum(high,qhi))
                joins = jnp.array([lo,hi]) if join is None else jnp.array([lo,jnp.clip(p[join],lo,hi),hi])
                nodes = elastic_outgoing.energy_density_rule(geometry,positions[0],joins,rule)
                valid &= geometry.valid & jnp.isfinite(positions[0]) & (positions[0] >= 0.)
                weight = jnp.where(above & ~jnp.asarray(empty),nodes.weights,0.)
                result = integrate_nodes(p,energy,lab,invariant_mass,nodes.transfer,weight,valid,nodes.derivative_boundary)
                singular = valid & above & ~jnp.asarray(empty) & nodes.singular
                return result._replace(values=jnp.where(singular,jnp.nan,result.values),
                    value_status=jnp.where(singular,Status.UNSUPPORTED,result.value_status),
                    gradient_status=jnp.where(singular,Status.UNSUPPORTED,result.gradient_status))
            fraction = None
            if observable.startswith('lepton_energy_'):
                lower, upper = positions[:2]
                c0,c1 = positions[2:] if observable.endswith('_angle_bin') else (-1.,1.)
                if moving:
                    geometry = elastic_outgoing.geometry(lab,row[1:5],0.,ml,recoil)
                    qlo,qhi = geometry.q2_bounds
                    low,high = jnp.maximum(low,qlo),jnp.maximum(jnp.maximum(low,qlo),jnp.minimum(high,qhi))
                    if observable.endswith('_angle_bin'):
                        if ml == 0.:
                            fraction, joins = elastic_outgoing.massless_energy_angle_bin(geometry,lab,lower,upper,c0,c1)
                        else:
                            fraction, joins = elastic_outgoing.massive_energy_angle_bin(
                                geometry,lab,ml,lower,upper,c0,c1,incident_mass=0.)
                    else:
                        fraction = lambda q: geometry.energy_bin_fraction(q,lower,upper)
                        joins = geometry.energy_bin_joins(lower,upper)
                    cuts = jnp.sort(jnp.clip(jnp.concatenate((jnp.array([low,high]),joins)),low,high))
                    active = jnp.ones(cuts.shape[0]-1,dtype=bool)
                    valid &= (geometry.valid & jnp.isfinite(lower) & jnp.isfinite(upper) & (lower >= 0.) &
                              (lower <= upper) & jnp.isfinite(c0) & jnp.isfinite(c1) & (c0 >= -1.) &
                              (c0 <= c1) & (c1 <= 1.))
                else:
                    panels = projection.energy_panels(energy,lower,upper,c0,c1,m,recoil,ml,qmin)
                    cuts = projection.q2_from_energy(energy,panels.edges,m,recoil)[::-1]
                    active = panels.active[::-1]
                    valid &= panels.valid
            else:
                if observable == 'Q2_bin':
                    lo,hi = positions
                    valid &= jnp.isfinite(lo) & jnp.isfinite(hi) & (lo >= 0.) & (hi >= lo)
                    low,high = jnp.maximum(low,lo),jnp.minimum(high,hi)
                cuts = jnp.stack((low,jnp.maximum(low,high)))
                active = jnp.ones((1,),dtype=bool)
            lower, upper = cuts[:-1], cuts[1:]
            ins = lower if join is None else jnp.clip(p[join],lower,upper)
            lo, hi = jnp.stack((lower,ins),axis=-1), jnp.stack((ins,upper),axis=-1)
            active = active & above & ~jnp.asarray(empty)
            node, node_weight = rule.nodes, rule.weights
            if fraction is not None:
                node = jnp.sin(jnp.pi*rule.nodes/2)**2
                node_weight = rule.weights*jnp.pi*jnp.sin(jnp.pi*rule.nodes)/2
            weight = jnp.where(active[:,None],hi-lo,0.)[...,None]*node_weight
            q = lo[...,None] + (hi-lo)[...,None]*node
            if fraction is not None:
                weight *= jax.vmap(fraction)(q.ravel()).reshape(q.shape)
            return integrate_nodes(p,energy,lab,invariant_mass,q,weight,valid)
        return at

    numerics = Numerics(order=64,relative_tolerance=2e-6) if numerics is None else numerics
    if not isinstance(numerics,Numerics):
        raise TypeError('Typed Numerics required')
    units = 'GeV^-4' if observable == 'dSigma_dQ2' else 'GeV^-3' if point else 'GeV^-2'
    measure = Measure(('Q2',) if observable == 'dSigma_dQ2' else ('Eprime',) if point else (),
                      units,'per_nucleon' if effective_free or target.kind == 'nucleon' else 'per_nucleus',
                      kind='density' if point else 'total' if observable.endswith('total') else 'integral')
    initial_coordinates = ('energy_GeV',)
    if moving:
        initial_coordinates += ('hit_px_GeV','hit_py_GeV','hit_pz_GeV','hit_energy_GeV')
    return compile_prediction(spec,interaction=interaction,observable=observable,
        coordinates=(*initial_coordinates,*coordinates[observable]),measure=measure,
        fine=differential if point and not density_projection else integral(gauss_legendre(numerics.order*2)),
        coarse=None if point and not density_projection else integral(gauss_legendre(numerics.order)),numerics=numerics,
        free_parameters=free_parameters,registry=tuple(registry[k] for k in spec['parameters']))
