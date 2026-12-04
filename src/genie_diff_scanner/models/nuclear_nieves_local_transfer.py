"""Stock LocalFGM expectation with exact normalized radial weights."""
from dataclasses import replace
from types import SimpleNamespace

import jax
import jax.numpy as jnp

from ..core.contracts import Status
from . import nuclear_binding_domain as domain
from . import nuclear_general as general
from . import nuclear_nieves_local_vertex_cdf as cdf
from . import nuclear_nieves_provider as provider
from . import nuclear_nieves_transfer as transfer
from . import nuclear_qel_radial_boundary as radial_boundary
from . import nuclear_vertex_policy


def stock_expectation(parameters, template, spec, energy, child, *, config, rule, r0,
                      relative_q_shift, endpoint, endpoint_vertex_derivative,
                      _include_atom=True, **options):
    """Integrate the native bins, including the stationary finite-empty atom."""
    from .nuclear_nieves_total import _collapse, _status, _with_vertex_endpoint, angular_integral, gauss_legendre

    p = child.parameters.momentum
    target = child.target
    hbarc = options['hbarc']
    zero = _status(jnp.asarray(0.),True)
    shift = relative_q_shift
    factor = 3 if config.vertex_method=='density' else 1
    speed = factor*target.a**(1/3)
    unclipped = (jnp.asarray(True) if config.vertex_method=='uniform_volume'
                 else ~nuclear_vertex_policy.realistic_envelope(r0,target).clipped)
    use_endpoint = endpoint_vertex_derivative & unclipped
    law_r0 = jnp.where(use_endpoint,jax.lax.stop_gradient(r0),r0)
    law = cdf.prepare(child,law_r0,method=config.vertex_method,hbarc=hbarc)
    minimum,maximum = domain._local_fermi_range(target,law_r0*speed,hbarc)
    initial = template._replace(momentum=jnp.zeros(3),removal=child.parameters.removal)
    weighted_spec = replace(spec,do_pauli=False)
    orders = rule.transfer_energy,rule.transfer_momentum,rule.transfer_scan
    nodes = gauss_legendre(rule.momentum)
    width = p.pmax/child.spec.nbins

    def bin_response(index):
        atom = index==0
        fill = law.fills[jnp.maximum(index-1,0)]
        low = jnp.where(atom,minimum,jnp.maximum(minimum,fill))
        high = jnp.where(atom,jnp.minimum(maximum,law.fills[0]),maximum)

        def weight(omega,transfer_momentum,mass,recoil):
            lower = cdf.symmetric_lindhard_lower(omega,transfer_momentum,mass,provider.NATIVE_SMALL)
            return law.interval(index,lower,recoil)

        def stationary():
            return angular_integral(parameters,initial,weighted_spec,energy,radius=0.,potential=0.,
                relative_q_shift=shift,config=config,rule=rule,
                _local_vertex_weight=weight,_local_vertex_limits=(low,high),**options)

        def moving():
            def at(momentum):
                return transfer.momentum_average(parameters,initial,weighted_spec,energy,momentum,radius=0.,
                    orders=orders,lindhard_table=None,vertex_limit=(low,high),vertex_weight=weight,
                    relative_q_shift=shift,split_vertex_lower=rule.split_vertex_lower,**options)
            return _collapse(nodes.weights,jax.lax.map(at,(index+nodes.nodes)*width))

        return jax.lax.cond(high>low,lambda:jax.lax.cond(atom,stationary,moving),lambda:zero)

    def average():
        indices = jnp.arange(0 if _include_atom else 1,child.spec.nbins+1)
        rows = jax.lax.map(jax.checkpoint(bin_response),indices)
        summary = _collapse(jnp.ones(indices.shape),rows)
        y = summary.total
        boundary = summary.gradient_status[0]==Status.UNDEFINED_DERIVATIVE

        def endpoint_column():
            edge = r0*speed
            norm = radial_boundary.vertex_normalization(target,SimpleNamespace(method=config.vertex_method),edge)
            raw = edge*edge*(general.density(edge,target) if config.vertex_method=='density' else 1.)
            held = endpoint(edge)
            valid = (norm>0.) & (held.value_status[0]<=Status.PHYSICAL_ZERO)
            coefficient = raw*speed*(held.total-y)/jnp.where(norm>0.,norm,1.)
            valid &= jnp.isfinite(coefficient)
            return jnp.where(valid,coefficient,0.),~valid

        column, failed = jax.lax.cond(use_endpoint & (summary.value_status[0]<=Status.PHYSICAL_ZERO),
            endpoint_column,lambda:(jnp.asarray(0.),jnp.asarray(False)))
        return _status(_with_vertex_endpoint(y,r0,column),
                       summary.value_status[0]!=Status.INVALID_INPUT,
                       summary.value_status[0],boundary|failed)

    representable = (law.valid & jnp.isfinite(shift) & (shift>-1.))
    return jax.lax.cond(representable,average,
        lambda:_status(jnp.asarray(jnp.nan),True,Status.UNSUPPORTED))
