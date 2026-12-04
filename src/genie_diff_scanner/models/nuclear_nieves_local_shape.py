"""Shape terms of the stock LocalFGM Nieves owner at regular bin counts."""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..core.contracts import Status
from . import nuclear_general as nuclear
from . import nuclear_measure as measure
from . import nuclear_nieves_state_rule as state_rule
from . import nuclear_nieves_transfer as transfer
from . import nuclear_radial as radial


class ShapeTerm(NamedTuple):
    value: object
    valid: object


def _require_stock(child):
    if (child.selection.algorithm.name!='genie::LocalFGM' or child.flags['momentum_dependent']
            or (child.flags['use_mb'] and not child.flags['force_positive'])):
        raise ValueError('The momentum-shape terms require deterministic stock LocalFGM removal')


def _weighted(nodes, weights, response):
    def one(entry):
        node, weight = entry
        return jax.lax.cond(weight > 0., lambda: response(node),
                            lambda: ShapeTerm(jnp.asarray(0.), jnp.asarray(True)))

    values, valid = jax.lax.map(one, (nodes, weights))
    return ShapeTerm(weights @ values, jnp.all(valid))


def _response_contacts(state, spec, energy, upper, kf, mi, mf, ml, q2_min):
    contacts = state_rule.spectral_response_contacts(state, spec, energy, upper,
        initial_mass=mi, final_mass=mf, lepton_mass=ml, q2_min=q2_min)
    fermi = transfer.zero_energy_recoil_contact(kf, mi, mf)
    return jnp.concatenate((contacts.edges, jnp.atleast_1d(fermi)))


def momentum_endpoint(child, template, spec, energy, radius, response, *, order,
                      initial_mass, final_mass, lepton_mass, q2_min, hbarc):
    """Return the signed endpoint numerator, before subtracting the moving mean.

    This stock SRC=0 identity applies to the ROOT bin law at a fixed radius.
    The callback integrates the held momentum response and reports validity.
    The weighted normalized moving mean must be subtracted once outside this
    term. The finite-empty atom has zero momentum endpoint contribution.
    """
    _require_stock(child)
    pmax = jnp.asarray(child.parameters.momentum.pmax)
    width = pmax / child.spec.nbins
    fills = nuclear._native_fill_grid(pmax, child.spec)[1:]
    kf = nuclear.local_fermi_momentum(radius, child.target, hbarc=hbarc)
    occupied = (fills <= kf) & (fills < pmax)
    indices = jnp.arange(1, child.spec.nbins, dtype=width.dtype)
    count = jnp.sum(occupied).astype(width.dtype)
    upper = (count + 1.) * width
    state = template._replace(removal=child.parameters.removal, pauli_kf=kf)

    def moving():
        norm = count * (count + 1.) * (2. * count + 1.) / 6.
        nodes = width * indices
        weights = jnp.where(occupied, indices * (2. * indices - 1.) / norm, 0.)
        upper_weight = (count + 1.) * count * count / norm
        endpoint = response(upper)
        contacts = _response_contacts(state, spec, energy, upper, kf,
            initial_mass, final_mass, lepton_mass, q2_min)
        edges = jnp.sort(jnp.clip(jnp.concatenate((jnp.array([0., upper]), contacts)), 0., upper))

        def panel(interval):
            low, high = interval
            selected = occupied & (nodes >= low) & (nodes < high)
            local_weights = jnp.where(selected, weights, 0.)
            mass = jnp.sum(local_weights)

            def nonempty():
                def compress():
                    rule = measure.gaussian_rule_from_measure(nodes, local_weights, low, high, order)
                    result = _weighted(rule.nodes, rule.weights, response)
                    return ShapeTerm(result.value * mass, result.valid & rule.valid)

                return jax.lax.cond(jnp.sum(selected) >= order, compress,
                                    lambda: _weighted(nodes, local_weights, response))

            return jax.lax.cond(mass > 0., nonempty,
                                lambda: ShapeTerm(jnp.asarray(0.), jnp.asarray(True)))

        lower, good = jax.lax.map(panel, (edges[:-1], edges[1:]))
        valid = (child.parameters.momentum.src_fraction==0.) & endpoint.valid & jnp.all(good)
        valid &= jnp.abs(upper_weight - jnp.sum(weights) - 1.) < 2e-14
        return ShapeTerm(upper_weight * endpoint.value - jnp.sum(lower), valid)

    return jax.lax.cond(count > 0., moving, lambda: ShapeTerm(jnp.asarray(0.),
        nuclear.local_empty_histogram(child.parameters.momentum, kf, child.spec) &
        (child.parameters.momentum.src_fraction==0.)))


def radial_fill_jump(child, template, spec, energy, index, end, normalization, response,
                     atom, *, prior_order, cell_order, initial_mass, final_mass,
                     lepton_mass, q2_min, hbarc):
    """Leibniz term at every simple interior radius for one native fill."""
    _require_stock(child)
    p = child.parameters.momentum
    pmax = jnp.asarray(p.pmax)
    width = pmax / child.spec.nbins
    fills = nuclear._native_fill_grid(pmax, child.spec)
    level = fills[index]
    roots = radial.fermi_crossings(level, child.target, end, hbarc=hbarc)
    prior = nuclear.local_histogram(p, (fills[index-1] + level) / 2., child.spec)

    def jump(radius):
        def active():
            def fermi(r):
                return nuclear.local_fermi_momentum(r, child.target, hbarc=hbarc)

            actual, slope = jax.value_and_grad(fermi)(radius)
            state = template._replace(removal=child.parameters.removal, pauli_kf=actual)
            cuts = _response_contacts(state, spec, energy, (index+1)*width, actual,
                                      initial_mass, final_mass, lepton_mass, q2_min)
            old_rule = measure.partitioned_histogram_rule(prior, boundaries=cuts, order=prior_order)
            entering = nuclear.Histogram(jnp.array([index*width, (index+1)*width]),
                                        jnp.ones(1), jnp.asarray(True), width)
            new_rule = measure.partitioned_histogram_rule(entering, boundaries=cuts, order=cell_order)
            evaluate = lambda momentum: response(radius, momentum)
            old = jax.lax.cond(index == 1, lambda: atom(radius), lambda: _weighted(
                old_rule.nodes, old_rule.weights, evaluate))
            new = _weighted(new_rule.nodes, new_rule.weights, evaluate)
            count = jnp.asarray(index, dtype=width.dtype)
            fraction = 6.*count/((count+1.)*(2.*count+1.))
            density = radius**2*nuclear.density(radius, child.target)
            regular = (jnp.abs(actual-level)<2e-15) & (slope!=0.) & (normalization>0.)
            den = jnp.where(regular, jnp.abs(slope)*normalization, 1.)
            value = -level/pmax*density/den*fraction*(new.value-old.value)
            good = (p.src_fraction==0.) & regular & (old_rule.valid | (index == 1))
            good &= new_rule.valid & old.valid & new.valid
            return ShapeTerm(value, good)

        return jax.lax.cond((radius > 0.) & (radius < end), active,
                            lambda: ShapeTerm(jnp.asarray(0.), jnp.asarray(True)))

    values, valid = jax.lax.map(jump, roots)
    return ShapeTerm(jnp.sum(values), jnp.all(valid))


def refined_vertex_rule(child, controls, config, mass, *, regular_order, first_order):
    """Use an independent higher rule in the sole broad first source shell."""
    from ..numerics.moving_boundary import gauss_legendre
    from . import nuclear_nieves_total as total
    from . import nuclear_vertex_policy as vertex_policy
    from types import SimpleNamespace

    if config.do_coulomb or config.vertex_method!='density':
        raise ValueError('Stock Local pmax shape uses the unclipped density vertex law')
    if type(regular_order) is not int or regular_order<1:
        raise ValueError('A positive static ordinary-shell radial order is required')
    target = child.target
    r0, hbarc = controls.vertex_r0, controls.coulomb_parameters.hbarc
    settings = radial.RadialSpec(child.spec, config.vertex_method,
                                child.flags['momentum_dependent'], child.flags['force_positive'])
    parameters = radial.RadialParameters(r0, child.parameters.removal)
    edges = radial.radial_partition(child.parameters.momentum, parameters, target, mass, settings,
        hbarc=hbarc, split_removal_zero=child.flags['use_mb'])
    first_end = jnp.min(jnp.where(edges > 0., edges, jnp.inf))
    if regular_order==1:
        envelope = vertex_policy.realistic_envelope(r0,target)
        midpoint = SimpleNamespace(nodes=jnp.asarray([.5]),weights=jnp.asarray([1.]))
        radius,weights,normalization = vertex_policy.clipped_rule(edges,target,midpoint,envelope)
        base = measure.VertexRule(radius,weights,normalization,envelope.valid,envelope.derivative_boundary)
    else:
        base = total.generated_vertex_rule(child, controls, config, total.Rule(radius=regular_order), mass)
    extra = gauss_legendre(first_order)
    first = first_end * extra.nodes
    raw_first = first_end * extra.weights * first**2 * nuclear.density(first, target)
    raw_rest = jnp.where(base.radius >= first_end, base.weights * base.normalization, 0.)
    raw = jnp.concatenate((raw_first, raw_rest))
    normalization = jnp.sum(raw)
    envelope = vertex_policy.realistic_envelope(r0, target)
    valid = base.valid & envelope.valid & ~envelope.clipped
    valid &= jnp.isfinite(first_end) & (first_end > 0.)
    valid &= jnp.isfinite(normalization) & (normalization > 0.)
    weights = raw / jnp.where(valid, normalization, 1.)
    return measure.VertexRule(jnp.concatenate((first, base.radius)), jnp.where(valid, weights, jnp.nan),
        jnp.where(valid, normalization, jnp.nan), valid, base.derivative_boundary)


def _sliced(values, start, size):
    padding = (-values.size) % size
    return jax.lax.dynamic_slice_in_dim(jnp.pad(values, (0, padding)), start, size)


def momentum_numerator_integral(child, template, spec, energy, controls, config,
                                response, *, regular_radius_order, first_radius_order,
                                endpoint_order, initial_mass, final_mass, lepton_mass,
                                q2_min, hbarc, part=None):
    """Sum the fixed-radius endpoint numerators in the full vertex law.

    A checkpoint slice retains the whole source normalization. Padding and
    inactive vertices never evaluate the physical response.
    """
    law = refined_vertex_rule(child, controls, config, initial_mass,
                              regular_order=regular_radius_order, first_order=first_radius_order)
    radius, weights = law.radius, law.weights
    if part is not None:
        start, width = part
        radius, weights = _sliced(radius, start, width), _sliced(weights, start, width)

    def active(row):
        r, weight = row

        def evaluate():
            return momentum_endpoint(child, template, spec, energy, r,
                lambda p: response(r, p), order=endpoint_order, initial_mass=initial_mass,
                final_mass=final_mass, lepton_mass=lepton_mass, q2_min=q2_min, hbarc=hbarc)

        return jax.lax.cond(weight > 0., evaluate,
                            lambda: ShapeTerm(jnp.asarray(0.), jnp.asarray(True)))

    values, valid = jax.lax.map(active, (radius, weights))
    return ShapeTerm(weights @ values, law.valid & jnp.all(valid))


def radial_jump_integral(child, template, spec, energy, r0, response, atom, *,
                         prior_order, cell_order, initial_mass, final_mass,
                         lepton_mass, q2_min, hbarc, part=None):
    """Sum all occupied native fill contacts in the unclipped density law."""
    from types import SimpleNamespace
    from .nuclear_qel_radial_boundary import vertex_normalization

    end = 3.*r0*child.target.a**(1./3.)
    norm = vertex_normalization(child.target, SimpleNamespace(method='density'), end)
    indices = jnp.arange(1, child.spec.nbins)
    if part is not None:
        indices = _sliced(indices, *part)

    def at(index):
        return jax.lax.cond(index > 0, lambda: radial_fill_jump(
            child, template, spec, energy, index, end, norm, response, atom,
            prior_order=prior_order, cell_order=cell_order, initial_mass=initial_mass,
            final_mass=final_mass, lepton_mass=lepton_mass, q2_min=q2_min, hbarc=hbarc),
            lambda: ShapeTerm(jnp.asarray(0.), jnp.asarray(True)))

    values, valid = jax.lax.map(at, indices)
    return ShapeTerm(jnp.sum(values), (norm > 0.) & jnp.isfinite(norm) & jnp.all(valid))
