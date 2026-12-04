"""Interior-SRC accepted source limits and both physical radial jump factors.

The caller must preserve the no-Coulomb/no-RPA equal-species
response identity before combining the two radius factors at one Fermi level.
No source-parameter derivative of these factors is substituted for the
first-order Leibniz term itself.
"""
from types import SimpleNamespace
from typing import NamedTuple
import jax
import jax.numpy as jnp
from . import nuclear_general as n,nuclear_measure as measure,nuclear_radial as radial
from . import nuclear_binding_domain as domain,nuclear_vertex_policy as vertex
from .nuclear_qel_radial_boundary import vertex_normalization
from ..numerics.moving_boundary import gauss_legendre

class LimitingRules(NamedTuple):
    core: object
    cell: object
    coefficient: object
    valid: object

class Contacts(NamedTuple):
    levels: object
    roots: object
    factors: object
    normalization: object
    valid: object
    derivative_boundary: object


def limiting_rules(child,index,*,initial_mass,order,contacts=()):
    """Exact inclusive-core limit and same native-bin conditional response."""
    if child.selection.algorithm.name!='genie::LocalFGM' or not child.flags['momentum_dependent'] or not child.flags['force_positive']:
        raise ValueError('Expected correlated ForcePositive LocalFGM')
    p=child.parameters;momentum=p.momentum
    kf=n._native_fill_grid(jnp.asarray(momentum.pmax),child.spec)[index]
    source=n.local_histogram(momentum,kf,child.spec)
    lo,hi,mass,acceptance=n.positive_removal_histogram(source,kf,initial_mass,p.removal,momentum_dependent=True)
    contacts=jnp.asarray(contacts)
    edges=jnp.sort(jnp.concatenate((lo[:,None],jnp.clip(contacts[None,:],lo[:,None],hi[:,None]),hi[:,None]),axis=1),axis=1)
    widths=edges[:,1:]-edges[:,:-1];width=hi-lo;gauss=gauss_legendre(order)
    nodes=edges[:,:-1,None]+widths[:,:,None]*gauss.nodes
    weights=(mass/jnp.where(width>0,width,1.))[:,None,None]*widths[:,:,None]*gauss.weights
    nodes=nodes.ravel();weights=weights.ravel()
    removal=n.local_removal_energy(nodes,kf,initial_mass,p.removal,momentum_dependent=True)
    physical_width=momentum.pmax/child.spec.nbins
    density_core=source.masses[index]*source.normalization/physical_width
    density_tail=momentum.src_fraction/(1/kf-1/momentum.cutoff)/kf**2
    delta=(density_core-density_tail)*(hi[index]-lo[index]);z_core=source.normalization*acceptance;z_tail=z_core-delta
    valid=(source.valid&(acceptance>0)&(index>0)&(index<child.spec.nbins)&(kf>0)&(kf<momentum.cutoff)&(momentum.src_fraction>0)&(momentum.src_fraction<1)&(mass[index]>0)&(z_tail>0)&jnp.isfinite(delta)&(jnp.abs(jnp.sum(weights)-1)<5e-14)&n.local_sampler_configuration_valid(momentum.src_fraction,p.src_removal_sigma))
    core=measure.StateRule(nodes,removal,weights,acceptance,valid)
    size=(1+contacts.size)*order;start=index*size
    cell_nodes=jax.lax.dynamic_slice(nodes,(start,),(size,));cell_removal=jax.lax.dynamic_slice(removal,(start,),(size,));cell_weights=jax.lax.dynamic_slice(weights,(start,),(size,))/jnp.where(mass[index]>0,mass[index],1.)
    cell_valid=valid&(jnp.abs(jnp.sum(cell_weights)-1)<5e-14)
    cell=measure.StateRule(cell_nodes,cell_removal,cell_weights,jnp.asarray(1.),cell_valid)
    return LimitingRules(core,cell,delta/jnp.where(z_tail>0,z_tail,1.),valid&cell_valid)


def radial_contacts(child,r0,*,hbarc):
    """All simple interior fill roots in the unclipped density vertex law."""
    target=child.target
    if target.a!=12 or target.z!=6:
        raise ValueError('This reviewed correlated source geometry is C12')
    end=3*r0*target.a**(1/3);p=child.parameters.momentum
    levels=n._native_fill_grid(jnp.asarray(p.pmax),child.spec)[1:]
    roots=radial.fermi_crossings(levels,target,end,hbarc=hbarc)
    def one(r):return jax.value_and_grad(lambda x:n.local_fermi_momentum(x,target,hbarc=hbarc))(r)
    actual,slope=jax.vmap(jax.vmap(one))(roots)
    interior=(roots>0)&(roots<end)
    norm=vertex_normalization(target,SimpleNamespace(method='density'),end)
    envelope=vertex.realistic_envelope(r0,target)
    _,maximum=domain._local_fermi_range(target,end,hbarc=hbarc)
    endpoint=n.local_fermi_momentum(end,target,hbarc=hbarc)
    boundary=jnp.any(levels==maximum)|jnp.any(levels==endpoint)|envelope.derivative_boundary
    regular=(jnp.abs(actual-levels[None,:])<2e-15)&(slope!=0)
    den=jnp.where(interior&regular,jnp.abs(slope)*norm,1.)
    factors=jnp.where(interior,-levels[None,:]/p.pmax*roots**2*n.density(roots,target)/den,0.)
    valid=(envelope.valid&~envelope.clipped&(norm>0)&jnp.isfinite(norm)&jnp.all(~interior|regular)&jnp.all(jnp.isfinite(factors)))
    return Contacts(levels,roots,factors,norm,valid,boundary)
