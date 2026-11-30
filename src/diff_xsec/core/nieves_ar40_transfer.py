"""Direct-transfer totals for qualified stock LocalFGM muon-neutrino and antineutrino routes."""
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
import json
import math

import jax
import jax.numpy as jnp
import numpy as np

from .contracts import Status
from .nieves_correlated_pieces import with_correlated_pieces
from .nuclear_input import resolve_nuclear
from ..models import free_weak, nuclear_binding_domain, nuclear_coulomb, nuclear_general
from ..models import nuclear_histogram_quadrature as histogram
from ..models import nuclear_nieves_asymmetric_transfer as transfer
from ..models import nuclear_nieves_total as total
from ..models import nuclear_qel_com as com
from ..models import nuclear_qel_forward as forward
from ..models import nuclear_radial as radial
from ..models import nuclear_vertex_policy as vertex
from ..numerics.moving_boundary import gauss_legendre

SCALE = 'QEL-CC-XSecScale'
CABIBBO = 'CabibboAngle'
SRC_FRACTION = 'nuclear::SRC-Fraction'
CUTOFF = 'nuclear::LFG-MomentumCutOff'
RADIAL_ORDERS = (2, 4)
MOMENTUM_ORDER = 14
TRANSFER_RULE = (24, 28, 24, 3)
ATOM_RULE = total.Rule(cosine=24, azimuth=16, cosine_scan=24, rpa_scan=10, literal_coulomb=True)


# Additional integration boundaries in fm on the stock 1 GeV profiles.
CENTRAL_RADII = {
    (1000260560, 14): (0.4, 0.8, 1.2, 1.7, 1.8, 1.9),
    (1000180400, -14): (
        0.29031968369267247, 0.5806393673853449, 0.8709590510780174,
        1.2509077212643303, 1.3405367077579708, 1.4301656942516114,
    ),
    (1000260560, -14): (
        0.26878420974775175, 0.5375684194955035, 0.8063526292432552,
        1.2548676034387902, 1.4345983678865735, 1.6143291323343567,
        1.8711489641298606, 1.9482380314775813, 2.025327098825302,
        2.15249891239077, 2.202581658608517, 2.252664404826264,
    ),
}


def compile_ar40_transfer(adapter, manifest, asset_root):
    """Publicly qualified target for the 1 GeV G18 neutrino transfer integral."""
    if adapter.interaction.target.pdg != 1000180400:
        raise ValueError('Only the Ar40 whole rate has passed native qualification')
    return _compile_g18_neutrino_transfer(adapter, manifest, asset_root)


def _compile_g18_neutrino_transfer(adapter, manifest, asset_root):
    """Construct the stock LocalFGM integrator for a qualified direct-transfer profile."""
    interaction = adapter.interaction
    tune = manifest['reference_profile'].partition('-')[0]
    correlated = tune in ('AR23_20i_00_000', 'G24_20i_00_000', 'G24_20i_06_22c')
    profile = f'{tune}-{interaction.target.pdg}-{interaction.probe_pdg}'
    if correlated and (interaction.target.pdg, interaction.probe_pdg) != (1000060120, -14):
        raise ValueError('Unqualified correlated direct-transfer route')
    if (tune != 'G18_10a_02_11b' and not correlated) or (abs(interaction.probe_pdg) != 14 or manifest['reference_profile'] != profile
            or adapter.reference_profile != profile):
        raise ValueError('Expected a matching stock LocalFGM muon-neutrino profile')
    allowed = {SCALE, CABIBBO, SRC_FRACTION, CUTOFF} if correlated else {SCALE, CABIBBO}
    if set(adapter.free_parameters) - allowed:
        raise ValueError('Requested coordinate has no direct-transfer derivative')
    parameters = manifest['parameters']
    response_columns = tuple(k for k in adapter.free_parameters if k != SCALE)
    with_src = SRC_FRACTION in response_columns
    with_cutoff = CUTOFF in response_columns
    with_source = with_src or with_cutoff
    variable = {SCALE, *response_columns}
    reference_cosine = jnp.cos(parameters[CABIBBO])
    target = nuclear_general.Target(interaction.target.A, interaction.target.Z, interaction.probe_pdg > 0)
    spec = com.Spec(target, interaction.probe_pdg, 'UseNuclearModel', True)
    physics = manifest['constants'].copy()
    alpha = physics.pop('alpha')
    mi, mf, ml, hc = (physics[k] for k in ('initial_mass', 'final_mass', 'lepton_mass', 'hbarc'))
    source = resolve_nuclear(manifest['nuclear_inputs'], target=target, base_dir=asset_root)
    child = source.rebind(parameters)
    if (child.selection.algorithm.name != 'genie::LocalFGM'
            or child.flags['use_mb'] or child.flags['force_positive'] != correlated
            or child.flags['momentum_dependent'] != correlated):
        raise ValueError('Incompatible LocalFGM removal or momentum flags for this tune')
    axial_model = manifest['selectors']['axial_model']
    if axial_model != ('ZExp' if correlated else 'Dipole'):
        raise ValueError('Unexpected axial model for this profile')
    if correlated and (manifest['selectors']['QEL-Kmax'] != 4 or not manifest['selectors']['QEL-Q4limit']):
        raise ValueError('Unexpected Z-expansion configuration')
    ff = {k: parameters[k] for k in free_weak.cc_parameter_keys(axial_model=axial_model)}
    ff[SCALE] = 1.
    r0 = parameters[manifest['control_keys']['vertex_r0']]
    coulomb = nuclear_coulomb.Parameters(r0, parameters[manifest['control_keys']['coulomb_scale']], alpha, hc)
    energy = 1.
    template = com.State(*(jnp.asarray(manifest['state'][k]) for k in com.State._fields))
    template = template._replace(removal=jnp.asarray(child.parameters.removal))
    geometry = radial.RadialParameters(r0, child.parameters.removal)
    shape = radial.RadialSpec(child.spec, 'density', correlated, correlated)
    envelope = vertex.realistic_envelope(r0, target)
    if correlated:
        domain = nuclear_binding_domain.local_correlated_remnant_domain(
            child, 3*r0*target.a**(1/3), template.nucleus_mass, mi, hbarc=hc)
    else:
        support = nuclear_binding_domain.local_constant_momentum_support(
            child, 3*r0*target.a**(1/3), hbarc=hc)
        domain = nuclear_binding_domain.independent_binding(support, template, spec, mi)
    if not bool(domain.valid & ~domain.has_invalid_support) or not bool(envelope.valid):
        raise ValueError('Invalid LocalFGM direct-transfer source support')

    central_radii = CENTRAL_RADII.get((interaction.target.pdg, interaction.probe_pdg))
    central_edges = jnp.asarray(central_radii) if central_radii is not None and not correlated else None
    axes = []
    for order in RADIAL_ORDERS:
        radii, weights, _ = radial.radial_rule(child.parameters.momentum, geometry, target, mi,
              shape, gauss_legendre(order), native_vertex=envelope, extra_boundaries=central_edges)
        radii, weights = map(np.asarray, (radii, weights))
        positive = weights > 0.
        if not math.isclose(math.fsum(weights[positive]), 1., abs_tol=5e-14, rel_tol=0.):
            raise ValueError('Incomplete LocalFGM vertex rule')
        axes.append(tuple(zip(radii[positive], weights[positive], strict=True)))

    if with_cutoff:
        all_radii = jnp.asarray([r for axis in axes for r, _ in axis])
        fermi = nuclear_general.local_fermi_momentum(all_radii, target, hbarc=hc)
        cap = nuclear_general.positive_removal_cap(fermi, mi, child.parameters.removal)
        pmax = float(child.parameters.momentum.pmax)
        # Keep every accepted native fill on the same side of the tail cutoff.
        cutoff_floor = float(jnp.max(jnp.maximum(fermi, cap))) + pmax / child.spec.nbins
        if not cutoff_floor < parameters[CUTOFF] <= pmax:
            raise ValueError('Stock momentum cutoff intersects the accepted momentum support')

    @jax.jit
    def moving(radius, momentum):
        state = template
        if correlated:
            kf = nuclear_general.local_fermi_momentum(radius, target, hbarc=hc)
            rm = nuclear_general.local_removal_energy(momentum, kf, mi, child.parameters.removal, momentum_dependent=True)
            state = template._replace(removal=rm)
        return transfer.moving_transfer(ff, state, spec, energy, radius, momentum,
                                       coulomb, TRANSFER_RULE, axial_model=axial_model, **physics)

    @jax.jit
    def atom(radius):
        recoil = nuclear_general.local_fermi_momentum(radius, target, neutron=not target.neutron, hbarc=hc)
        potential = nuclear_coulomb.literal_potential(coulomb, target, radius)
        response = total.angular_integral(ff, template._replace(momentum=jnp.zeros(3), pauli_kf=recoil),
            spec, energy, radius=radius, potential=potential.values[0], relative_q_shift=0.,
            config=total.NativeConfig(), rule=ATOM_RULE, axial_model='Dipole', **physics)
        status = jnp.maximum(response.value_status, potential.value_status)
        return response._replace(value_status=status)

    def validate(p):
        source.validate_parameters(p)
        if with_cutoff and not cutoff_floor < float(p[CUTOFF]) <= pmax:
            raise ValueError('Momentum cutoff must be above the accepted native bins and at most MomentumMax')
        if with_src and not 0. <= float(p[SRC_FRACTION]) <= 1.:
            raise ValueError('SRC fraction must lie in [0, 1]')
        if not all(float(p[k]) == value for k, value in parameters.items() if k not in variable):
            raise ValueError('The qualified LocalFGM direct-transfer mesh requires stock XML coordinates')
        if not math.isfinite(float(p[CABIBBO])):
            raise ValueError('Cabibbo angle must be finite')
        if not float(p[SCALE]) >= 0.:
            raise ValueError('The active total scale must be nonnegative')

    @lru_cache(maxsize=None)
    def row(index, position):
        radius, weight = axes[index][position]
        kf = nuclear_general.local_fermi_momentum(radius, target, hbarc=hc)
        recoil = nuclear_general.local_fermi_momentum(radius, target, neutron=not target.neutron, hbarc=hc)
        if bool(nuclear_general.local_empty_histogram(child.parameters.momentum, kf, child.spec)):
            if correlated:
                return math.nan, int(Status.INVALID_INPUT), None
            result = atom(radius)
            return weight*float(result.values[0]), int(result.value_status[0]), None
        state = template._replace(kf_initial=kf, pauli_kf=recoil)
        contact = forward.forward_recoil(state, spec, shape, energy, child.parameters.removal, kf,
                                        initial_mass=mi, final_mass=mf, lepton_mass=ml)
        pauli = jnp.sqrt(jnp.maximum(recoil**2+(mf-mi)*(mf+mi), 0.))
        edges = jnp.asarray([kf*.2, kf*.4, kf*.6, kf*.8, kf, recoil, pauli,
                             contact.join, jnp.where(contact.has_root, contact.root, contact.join)])
        if correlated:
            terms = _positive_momentum_rule(child, kf, mi, edges, (14, 22)[index])
        else:
            terms = [(p, w, False) for p, w in
                     _momentum_rule(child, geometry, shape, radius, kf, mi, hc, edges)]
        if not terms or not math.isclose(math.fsum(w for _,w,_ in terms), 1., abs_tol=5e-14, rel_tol=0.):
            return math.nan, int(Status.INVALID_INPUT), None
        values, statuses = [], []
        for p,w,_ in terms:
            r = moving(radius, p)
            values.append(w*float(r.values[0]))
            statuses.append(int(r.value_status[0]))
        sectors = None
        if with_source:
            # The native histogram fills each bin from exactly one component.
            # Changing the SRC fraction rescales that component uniformly.
            sectors = tuple((math.fsum(w for _, w, t in terms if t == tail),
                             weight * math.fsum(v for v, term in zip(values, terms, strict=True)
                                                if term[2] == tail))
                            for tail in (False, True))
            sectors = (float(kf), *sectors)
        return weight*math.fsum(values), max(statuses), sectors

    def pieces(p, points, index, start, stop):
        covered = points[:, 0] == energy
        results = [row(index,i) for i in range(start,stop)] if bool(jnp.any(covered)) else ()
        mass = math.fsum(weight for _,weight in axes[index][start:stop])
        value = math.fsum(v for v,_,_ in results)
        status = max((s for _,s,_ in results), default=Status.OK)
        source_slope = cutoff_slope = 0.
        if with_source and status <= Status.PHYSICAL_ZERO:
            fraction, cutoff = float(p[SRC_FRACTION]), float(p[CUTOFF])
            stock, stock_cutoff = parameters[SRC_FRACTION], parameters[CUTOFF]
            core_scale = (1-fraction)/(1-stock)
            rates, fraction_slopes, cutoff_slopes = [], [], []
            for _, _, (kf, (core_mass, core_rate), (tail_mass, tail_rate)) in results:
                # Accepted tail bins carry a common factor 1/(1/kF - 1/cutoff).
                tail_ratio = ((stock_cutoff-kf)/stock_cutoff) / ((cutoff-kf)/cutoff)
                tail_scale = (fraction/stock)*tail_ratio
                norm = core_scale*core_mass + tail_scale*tail_mass
                if norm <= 0.:
                    status = Status.INVALID_INPUT
                    value = math.nan
                    break
                rates.append((core_scale*core_rate + tail_scale*tail_rate)/norm)
                slope = (core_mass*tail_rate-tail_mass*core_rate)*tail_ratio/(stock*(1-stock)*norm**2)
                fraction_slopes.append(slope)
                cutoff_slopes.append(-slope*fraction*(1-fraction)*kf/(cutoff*(cutoff-kf)))
            else:
                value = math.fsum(rates)
                source_slope, cutoff_slope = math.fsum(fraction_slopes), math.fsum(cutoff_slopes)
        if status <= Status.PHYSICAL_ZERO:
            status = Status.PHYSICAL_ZERO if value == 0 else Status.OK
        flags = jnp.where(covered, status, jnp.where(jnp.isfinite(points[:, 0]) & (points[:, 0] > 0.), Status.UNSUPPORTED, Status.INVALID_INPUT))
        gradients = jnp.where(covered & (SCALE in adapter.free_parameters) & (p[SCALE] == 0.)
                              & (flags <= Status.PHYSICAL_ZERO),
                              Status.UNDEFINED_DERIVATIVE, flags)
        angle = p[CABIBBO]
        cosine_ratio = jnp.cos(angle)/reference_cosine
        amplitude = p[SCALE]*cosine_ratio**2
        slopes = {}
        if CABIBBO in response_columns:
            slopes[CABIBBO] = -2.*value*p[SCALE]*cosine_ratio*jnp.sin(angle)/reference_cosine
        if with_src:
            slopes[SRC_FRACTION] = source_slope*amplitude
            at_endpoint = (p[SRC_FRACTION] == 0.) | (p[SRC_FRACTION] == 1.)
            gradients = jnp.where(covered & at_endpoint & (gradients <= Status.PHYSICAL_ZERO),
                                  Status.UNDEFINED_DERIVATIVE, gradients)
        if with_cutoff:
            slopes[CUTOFF] = cutoff_slope*amplitude
            gradients = jnp.where(covered & (p[CUTOFF] == pmax) & (gradients <= Status.PHYSICAL_ZERO),
                                  Status.UNDEFINED_DERIVATIVE, gradients)
        value = value*amplitude
        columns = (jnp.stack([jnp.where(covered, slopes[k], jnp.nan) for k in response_columns], axis=1)
                   if response_columns else jnp.zeros((points.shape[0], 0)))
        return (jnp.where(covered, value, jnp.nan), columns,
                flags, gradients, jnp.full((points.shape[0],), mass))

    pieces.vertex_axes = tuple(axes)
    bound = replace(adapter, parameter_validator=validate, availability_kernel=None, boundary_kernel=None)
    identity = sha256(json.dumps((manifest, RADIAL_ORDERS, ((14, 22) if correlated else MOMENTUM_ORDER), TRANSFER_RULE),
                                sort_keys=True).encode()).hexdigest()
    return with_correlated_pieces(bound, piece_kernel=pieces, piece_sizes=tuple(map(len, axes)),
                                  response_coordinates=response_columns, piece_size=4, manifest_identity=identity)


def _momentum_rule(child, geometry, shape, radius, kf, mass, hbarc, edges):
    local = child.parameters.momentum
    rule = histogram.local_rule(local, geometry, child.target, mass, radius, shape,
                                order=MOMENTUM_ORDER, hbarc=hbarc, boundaries=edges)
    if bool(rule.valid):
        return [(float(p),float(w)) for p,w in zip(rule.momentum,rule.weights,strict=True) if w>0.]
    # At a thin contact interval the high-order moment recurrence can fail.
    # Integrate the same uniform native bins directly within that interval.
    raw = nuclear_general.local_histogram(local, kf, child.spec)
    if not bool(raw.valid):
        return ()
    lo, hi = raw.edges[:-1], raw.edges[1:]
    partition = sorted({0., float(raw.edges[-1]), *map(float, jnp.clip(edges, 0., raw.edges[-1]))})
    gauss, weights = np.polynomial.legendre.leggauss(MOMENTUM_ORDER)
    nodes=[]
    for a,b in zip(partition[:-1],partition[1:],strict=True):
        left = jnp.maximum(lo, a)
        right = jnp.maximum(left, jnp.minimum(hi, b))
        masses = raw.masses*(right-left)/(hi-lo)
        if not bool(jnp.any(masses > 0.)):
            continue
        interval = histogram.uniform_bins(left, right, masses, order=MOMENTUM_ORDER, fixed_support=True)
        if bool(interval.valid):
            nodes.extend((float(p),float(w)) for p,w in zip(interval.nodes,interval.weights,strict=True) if w>0.)
        else:
            for x,y,w in zip(left,right,masses,strict=True):
                if w > 0.:
                    nodes.extend(((float(x)+float(y)+(float(y)-float(x))*u)/2.,float(w)*v/2.)
                                 for u,v in zip(gauss,weights,strict=True))
    return nodes


def _positive_momentum_rule(child, kf, mass, boundaries, order):
    local = child.parameters.momentum
    hist = nuclear_general.local_histogram(local, kf, child.spec)
    if not bool(hist.valid):
        return ()
    low, high, prob, accepted = nuclear_general.positive_removal_histogram(
        hist, kf, mass, child.parameters.removal, momentum_dependent=True)
    if not bool(accepted > 0):
        return ()
    low, high, prob = map(np.asarray, (low, high, prob))
    cap = float(nuclear_general.positive_removal_cap(kf, mass, child.parameters.removal))
    fills = np.asarray(nuclear_general._native_fill_grid(jnp.asarray(local.pmax), child.spec))
    core = high[np.flatnonzero(fills <= kf)[-1]]
    cuts = np.unique(np.clip([0., cap, core, *boundaries], 0., cap))
    terms = []
    for left, right in zip(cuts[:-1], cuts[1:], strict=True):
        lo = np.maximum(low, left)
        hi = np.maximum(lo, np.minimum(high, right))
        weights = prob * np.divide(hi - lo, high - low, out=np.zeros_like(prob), where=high > low)
        active = weights > 0
        if not np.any(active):
            continue
        total = math.fsum(weights)
        u, v = (lo[active] - left) / (right - left), (hi[active] - left) / (right - left)
        padding = (0, (1 << (len(u) - 1).bit_length()) - len(u))
        rule = histogram.uniform_bins(np.pad(u, padding), np.pad(v, padding),
                                      np.pad(weights[active]/total, padding), order=order, fixed_support=True)
        if not bool(rule.valid):
            return ()
        tail = left >= core
        if np.any((fills[active] > kf) != tail):
            raise ValueError('Positive-removal quadrature crosses a native core/tail bin boundary')
        for node, weight in zip(rule.nodes, rule.weights, strict=True):
            terms.append((left + (right-left)*float(node), total*float(weight), tail))
    return terms
