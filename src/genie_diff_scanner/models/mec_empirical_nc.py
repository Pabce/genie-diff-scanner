"""Empirical normal NC total with an explicit LocalFGM-type Ahrens dependency.

This profile follows NuclearUtils' ModelType(empty Target)==LocalFermiGas
branch: a fixed-radius density suppression, not a nuclear-state average.
Fermi-table and deuterium alternatives are deliberately unsupported here.
Native G21 resolution must establish the selected Ahrens/LocalFGM branches;
this pure kernel does not infer them from target identity or read native files.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Status
from . import free_weak, mec_empirical, nuclear_general, nuclear_qel_suppression


class NCResult(NamedTuple):
    value: object
    value_status: object
    gradient_status: object


def _ordered_edges(cuts):
    """Give numerically identical panel boundaries one common tangent."""
    edges=jnp.sort(cuts,stable=True)
    def follow(previous,cut):
        edge=jnp.where(cut==previous,previous,cut)
        return edge,edge
    _,tail=jax.lax.scan(follow,edges[0],edges[1:])
    return jnp.concatenate((edges[:1],tail))


def _target(target,hit_pdg):
    if target.kind!='nucleus' or target.A<3:
        raise NotImplementedError('This profile needs A>=3; deuterium uses a separate native suppression curve')
    if hit_pdg not in (2212,2112):raise ValueError('A proton or neutron hit is required')
    return nuclear_general.Target(target.A,target.Z,hit_pdg==2112)


def ahrens_local_density(parameters,energy,q2,*,target,probe_pdg,hit_pdg,radius,
                         mass,hbarc,gf=free_weak.FERMI_CONSTANT):
    """Native fixed-state nuclear Ahrens dσ/dQ² in GeV^-4.

    The explicit mass is the on-shell nucleon mass; the declared profile uses
    it for both the raw factors and the hit four-vector. Species multiplicity
    and analytic suppression are retained. LocalFGM sampling/XML histogram
    controls are inactive in this source path; density service constants are
    the separately implemented native defaults, not fitted XML coordinates.
    """
    species=_target(target,hit_pdg)
    if set(parameters)!=set(free_weak.AHRENS_KEYS):raise ValueError('Exactly the seven Ahrens XML controls required')
    if abs(probe_pdg) not in (12,14,16):raise ValueError('Neutrino/antineutrino NC probe required')
    e,q,r,m,h,g=map(jnp.asarray,(energy,q2,radius,mass,hbarc,gf))
    valid=jnp.isfinite(e)&jnp.isfinite(q)&jnp.isfinite(r)&jnp.isfinite(m)&jnp.isfinite(h)&jnp.isfinite(g)
    valid &= (e>=0)&(q>=0)&(r>=0)&(m>0)&(h>0)&(g>0)
    for v in parameters.values():valid &= jnp.isfinite(v)
    valid &= (parameters['QEL-Ma']>0)&(parameters['QEL-Mv']>0)
    se,sm,sr,sh=jnp.where(valid,e,1.),jnp.where(valid,m,.938),jnp.where(valid,r,0.),jnp.where(valid,h,.197)
    low,high,above=free_weak.weak_q2_limits(se,sm,sm,0.)
    supported=valid&above&(q>=low)&(q<=high)
    pp={k:jnp.where(supported,v,1.) for k,v in parameters.items()}
    kf=nuclear_general.local_fermi_momentum(sr,species,hbarc=sh)
    suppression=nuclear_qel_suppression.rqefg(jnp.where(supported,q,.1),sm,kf,kf,pmax=.5)
    bare=free_weak.ahrens_nc(pp,jnp.where(supported,e,1.),jnp.where(supported,q,.1),
                           probe_pdg=probe_pdg,hit_pdg=hit_pdg,mass=sm,gf=jnp.where(valid,g,1.))
    value=jnp.where(supported,bare*suppression.value*species.count,0.)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~supported,Status.PHYSICAL_ZERO,
        jnp.where((suppression.value_status>Status.PHYSICAL_ZERO)|~jnp.isfinite(value)|(value<0),Status.UNQUALIFIED,
                  jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK))))
    boundary=supported&((q==low)|(q==high))
    gradient=jnp.where(supported&(suppression.gradient_status>Status.PHYSICAL_ZERO),suppression.gradient_status,status)
    gradient=jnp.where(boundary,Status.UNDEFINED_DERIVATIVE,gradient)
    return NCResult(jnp.where(valid,value,jnp.nan),status,gradient)


def ahrens_local_total(parameters,energy,rule,*,target,probe_pdg,hit_pdg,radius,
                       mass,hbarc,gf=free_weak.FERMI_CONSTANT):
    """Deterministic fixed-state QELXSec-domain NC integral, GeV^-2.

    All Fermi-suppression joins and dipole construction scales are explicit
    live Q² panels. Raw status checks domains/finite values, not convergence.
    """
    species=_target(target,hit_pdg)
    guard=ahrens_local_density(parameters,energy,.1,target=target,probe_pdg=probe_pdg,
        hit_pdg=hit_pdg,radius=radius,mass=mass,hbarc=hbarc,gf=gf)
    valid=guard.value_status!=Status.INVALID_INPUT
    e=jnp.where(valid,energy,1.);m=jnp.where(valid,mass,.938)
    low,high,above=free_weak.weak_q2_limits(e,m,m,0.)
    kf=nuclear_general.local_fermi_momentum(jnp.where(valid,radius,0.),species,hbarc=jnp.where(valid,hbarc,.197))
    pmax=.5
    momenta=jnp.array([kf,pmax-kf,pmax+kf,2*kf])
    qjoins=2*momenta*momenta/(jnp.sqrt(1+(momenta/m)**2)+1)
    qjoins=jnp.where(momenta>=0,qjoins,low)
    scales=jnp.array([parameters['QEL-Ma']**2,parameters['QEL-Mv']**2])
    upper=jnp.maximum(low,high)
    cuts=jnp.concatenate((qjoins,scales))
    # A redundant panel at an endpoint follows that endpoint. clip's 1/2
    # tangent at equality would lose a boundary term when zero panels vanish.
    cuts=jnp.where(cuts<=low,low,jnp.where(cuts>=upper,upper,cuts))
    edges=_ordered_edges(jnp.concatenate((jnp.array([low,upper]),cuts)))
    logwidth=jnp.log(edges[1:]/edges[:-1])
    nodes=edges[:-1,None]*jnp.exp(logwidth[:,None]*rule.nodes)
    weights=logwidth[:,None]*rule.weights*nodes
    def point(q):return ahrens_local_density(parameters,energy,q,target=target,probe_pdg=probe_pdg,
        hit_pdg=hit_pdg,radius=radius,mass=mass,hbarc=hbarc,gf=gf)
    results=jax.vmap(point)(nodes.ravel());active=(weights.ravel()>0)&valid&above
    value=jnp.sum(jnp.where(active,weights.ravel()*results.value,0.))
    accepted=jnp.all((~active)|(results.value_status<=Status.PHYSICAL_ZERO))&jnp.isfinite(value)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~accepted,Status.UNQUALIFIED,
                     jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    gaccepted=jnp.all((~active)|(results.gradient_status<=Status.PHYSICAL_ZERO))
    gradient=jnp.where((status<=Status.PHYSICAL_ZERO)&~gaccepted,Status.UNDEFINED_DERIVATIVE,status)
    return NCResult(jnp.where(valid,value,jnp.nan),status,gradient)


def normal_nc_total(parameters,energy,rule,*,target,probe_pdg,cluster,hbarc,
                    proton_mass=free_weak.PROTON_MASS,neutron_mass=free_weak.NEUTRON_MASS,
                    gf=free_weak.FERMI_CONSTANT):
    """Normal empirical NC total with its two live nuclear Ahrens children.

    Requires the explicit LocalFGM-type suppression profile above. Native
    Empirical::Integral constructs fresh p/n QE states at radius zero, then
    uses (Z*σp+N*σn)/A even though each child already has its species count.
    """
    if set(parameters)!={'ahrens','empirical'}:raise ValueError('Distinct ahrens and empirical parameter consumers required')
    children=[ahrens_local_total(parameters['ahrens'],energy,rule,target=target,probe_pdg=probe_pdg,
        hit_pdg=hit,radius=0.,mass=mass,hbarc=hbarc,gf=gf)
        for hit,mass in ((2212,proton_mass),(2112,neutron_mass))]
    result=mec_empirical.combine_selected_qe(parameters['empirical'],target=target,probe=probe_pdg,
        current='NC',cluster=cluster,proton_total=children[0].value,neutron_total=children[1].value)
    status=result.value_status;gradient=result.gradient_status
    for child in children:
        status=jnp.where(child.value_status>Status.PHYSICAL_ZERO,child.value_status,status)
        gradient=jnp.where(child.gradient_status>Status.PHYSICAL_ZERO,child.gradient_status,gradient)
    invalid=(result.value_status==Status.INVALID_INPUT)
    for child in children:
        invalid |= child.value_status==Status.INVALID_INPUT
    status=jnp.where(invalid,Status.INVALID_INPUT,status)
    gradient=jnp.where(invalid,Status.INVALID_INPUT,gradient)
    return NCResult(result.value,status,gradient)
