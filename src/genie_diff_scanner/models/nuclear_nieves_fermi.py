"""Developing native Nieves density and ordered Fermi-input dispatch.

The selector represents the actual IntegralNuclearModel::ModelType(Target())
result. A target-specific NuclearModelMap child must not determine it. The
nonlocal branch replaces only the ordered Lindhard pair with table values;
rho, central rho and the symmetric RPA Fermi momentum remain local densities.
"""
from typing import NamedTuple
import jax.numpy as jnp
from . import nuclear_general as nuclear,nuclear_nieves_rpa as rpa


class Inputs(NamedTuple):
    density: object
    central_density: object
    kf_initial: object
    kf_final: object
    symmetric_kf: object
    selected_table_key: object
    valid: object


def local_species(target,radius,neutron,*,hbarc):
    """The local native Fermi service also admits a zero-count species."""
    count=target.a-target.z if neutron else target.z
    if count==0:
        return jnp.asarray(0.)
    return (3*jnp.pi**2*count*nuclear.density(radius,target))**(1/3)*hbarc


def table_species(table,target,neutron):
    _,key=nuclear.table_fermi_momentum(table,target)
    return table[key][int(neutron)],key


def resolve(target,radius,*,local_branch,hbarc,table=None):
    """Resolve scalar CNCTCL inputs with live radius, hbarc and table cells.

    Table keys and the provider branch are discrete. The lookup is the native
    exact-PDG/closest-Z rule, including sorted-PDG tie order. The local branch
    does not inspect the inactive table. This helper does not describe binding,
    Pauli-blocker inputs, state generation, event weights or a nuclear average.
    """
    if not isinstance(target,nuclear.Target):raise TypeError('Explicit nuclear target required')
    if not isinstance(local_branch,bool):raise TypeError('Actual empty-target provider branch must be static bool')
    r=jnp.asarray(radius);h=jnp.asarray(hbarc)
    if r.ndim or h.ndim:raise ValueError('Scalar radius and hbarc required')
    valid=jnp.isfinite(r)&(r>=0)&jnp.isfinite(h)&(h>0)
    rr=jnp.where(valid,r,1.3);hh=jnp.where(valid,h,.19732698040000002)
    rho=target.a*nuclear.density(rr,target);rho0=target.a*nuclear.density(0.,target)
    if local_branch:
        first=local_species(target,rr,target.neutron,hbarc=hh)
        second=local_species(target,rr,not target.neutron,hbarc=hh);key=0
    else:
        if table is None:raise ValueError('Portable resolved Fermi table required for nonlocal branch')
        first,key=table_species(table,target,target.neutron)
        second,_=table_species(table,target,not target.neutron)
        first=jnp.asarray(first);second=jnp.asarray(second)
        if first.ndim or second.ndim:raise ValueError('Scalar table cells required')
        valid &= jnp.isfinite(first)&(first>=0)&jnp.isfinite(second)&(second>=0)
    symmetric=(1.5*jnp.pi*jnp.pi*rho)**(1/3)*hh
    values=jnp.asarray((rho,rho0,first,second,symmetric))
    valid &= jnp.all(jnp.isfinite(values))&(rho>=0)&(rho0>0)
    values=jnp.where(valid,values,jnp.nan)
    return Inputs(*values,jnp.asarray(key),valid)


def polarization(target,radius,q0,momentum,mass,*,local_branch,hbarc,
                 pion_mass,is_neutrino,table=None):
    """Compose the explicit native density/table branch with CN/CT/CL/imU.

    The prior initial/final species ordering remains intact before the native
    antineutrino swap inside relLindhardIm. The positive-imU veto and RPA=false
    coefficient reset belong to the consuming tensor, not this dependency.
    """
    inputs=resolve(target,radius,local_branch=local_branch,hbarc=hbarc,table=table)
    result=rpa.polarization(q0,momentum,inputs.density,inputs.central_density,
        inputs.kf_initial,inputs.kf_final,mass,hbarc=hbarc,pion_mass=pion_mass,
        is_neutrino=is_neutrino)
    valid=inputs.valid&result.valid
    return rpa.Polarization(jnp.where(valid,result.coefficients,jnp.nan),
        jnp.where(valid,result.imaginary,jnp.nan),jnp.where(valid,result.t0,jnp.nan),
        jnp.where(valid,result.r00,jnp.nan),valid,valid&result.tie)
