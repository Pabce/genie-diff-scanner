"""Laboratory transfer integration on the native normalized histogram cells."""
import jax
import jax.numpy as jnp

from ..core.contracts import Status
from ..numerics.moving_boundary import gauss_legendre
from . import nuclear_effective as effective
from . import nuclear_general as general
from . import nuclear_map
from . import nuclear_nieves_fermi as fermi
from . import nuclear_nieves_state_rule as state_rule
from . import nuclear_nieves_transfer as transfer


@jax.custom_jvp
def _with_endpoint_column(value, momentum_max, column):
    return value


@_with_endpoint_column.defjvp
def _endpoint_jvp(primals, tangents):
    value,_,column = primals
    value_dot,momentum_dot,_ = tangents
    return value,value_dot+column*momentum_dot


def expectation(parameters, state, spec, energy, child, *, radius, rule,
                state_table, lindhard_table, initial_mass, final_mass, lepton_mass,
                _include_conditionals=False, _exact_momentum_endpoint=False, **options):
    """Integrate each original uniform bin with the certified moving support.

    The optional per-bin response excludes its histogram probability. It
    supports exact selected mass-only derivatives on fixed occupied bins.
    The optional momentum-maximum tangent uses the continuous endpoint
    formula for moving uniform-bin averages and keeps the XML masses live.
    """
    from .nuclear_nieves_total import _collapse, _status
    name = child.selection.algorithm.name
    if name=='genie::FGMBodekRitchie':
        kf,_ = nuclear_map.fermi_momenta(child,radius,state_table)
        source = general.br_histogram(child.parameters.momentum,kf,child.spec)
        removal = child.parameters.removal
        upper = child.parameters.momentum.pmax
    elif name=='genie::EffectiveSF':
        source = effective.histogram(child.parameters,child.spec)
        removal = effective.binding_energy(child.parameters)
        upper = child.parameters.pmax
    else:
        raise ValueError('The fixed-removal histogram transfer requires BR or EffectiveSF')
    geometry = jax.lax.stop_gradient(source.edges) if _exact_momentum_endpoint else source.edges
    support_end = jax.lax.stop_gradient(upper) if _exact_momentum_endpoint else upper
    held = state._replace(removal=removal)
    masses = dict(initial_mass=initial_mass,final_mass=final_mass,lepton_mass=lepton_mass)
    contacts = state_rule.spectral_response_contacts(held,spec,energy,support_end,
        q2_min=options['q2_min'],**masses)
    first,_ = fermi.table_species(lindhard_table,spec.target,True)
    zero_contact = transfer.zero_energy_recoil_contact(first,initial_mass,final_mass)
    edges = jnp.concatenate((contacts.edges,jnp.atleast_1d(zero_contact)))
    angular = rule.transfer_energy,rule.transfer_momentum,rule.transfer_scan
    incoming = gauss_legendre(rule.momentum)
    zero = _status(jnp.asarray(0.),True)

    def evaluate(p):
        return transfer.momentum_average(parameters,held,spec,energy,p,
            orders=angular,radius=radius,lindhard_table=lindhard_table,**masses,**options)

    def fold():
        def cell(item):
            left,right,mass = item

            def occupied():
                boundaries = jnp.sort(jnp.concatenate((jnp.asarray((left,right)),
                                                      jnp.clip(edges,left,right))))

                def panel(interval):
                    a,b = interval

                    def integrate():
                        rows = jax.lax.map(evaluate,a+(b-a)*incoming.nodes)
                        return _collapse(incoming.weights,rows)

                    return jax.lax.cond(b>a,integrate,lambda:zero)

                rows = jax.lax.map(panel,(boundaries[:-1],boundaries[1:]))
                return _collapse(jnp.diff(boundaries)/(right-left),rows)

            return jax.lax.cond(mass>0.,occupied,lambda:zero)

        rows = jax.lax.map(jax.checkpoint(cell),(geometry[:-1],geometry[1:],source.masses))
        result = _collapse(source.masses,rows)
        boundary = contacts.derivative_boundary|(result.gradient_status[0]==Status.UNDEFINED_DERIVATIVE)
        value = result.total
        if _exact_momentum_endpoint:
            occupied = source.masses>0.
            used = jnp.pad(occupied,(0,1))|jnp.pad(occupied,(1,0))

            def endpoint(item):
                p,active = item
                return jax.lax.cond(active & (p>0.),lambda:evaluate(p),lambda:zero)

            bounds = jax.lax.map(endpoint,(geometry,used))
            good = (jnp.all(bounds.value_status[:,0]<=Status.PHYSICAL_ZERO) &
                    ~used[0] & jnp.isfinite(upper) & (upper>0.))
            speed = geometry/jnp.where(upper>0.,upper,1.)
            correction = (jnp.diff(speed*bounds.values[:,0])-rows.values[:,0]*jnp.diff(speed))
            gain = jnp.sum(source.masses*correction/jnp.diff(geometry))
            good &= jnp.isfinite(gain)
            # This accounts only for moving bin geometry. Probability masses
            # and the other held response coordinates already enter raw AD.
            value = _with_endpoint_column(value,upper,jnp.where(good,gain,0.))
            boundary |= ~good
        result = _status(value,result.value_status[0]!=Status.INVALID_INPUT,
                         result.value_status[0],boundary)
        return (result,rows.values[:,0]) if _include_conditionals else result

    def invalid():
        prediction = _status(jnp.asarray(jnp.nan),False)
        fill = jnp.full_like(source.masses,jnp.nan)
        return (prediction,fill) if _include_conditionals else prediction

    return jax.lax.cond(source.valid,fold,invalid)
