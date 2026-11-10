"""Clipped ordinary AR lepton-energy/cosine measure with live wavefields."""
import jax
import jax.numpy as jnp

from ..core.contracts import Status
from . import coherent_ar_prepared as prepared, coherent_ar_projection as projection
from . import coherent_ar_total_geometry as geometry, coherent_ar_total_panels as panels


def _cosine_roots(energy, mass, cosine, x, nucleon_mass):
    """Candidates where Q²(El,cosine) touches a native x cut."""
    a = 2*(energy+nucleon_mass*x)
    b = mass*mass+2*nucleon_mass*x*energy
    c = (2*energy*cosine)**2
    coefficient = a*a-c
    radicand = b*b-coefficient*mass*mass
    valid = (coefficient > 0) & (radicand >= 0)
    root = jnp.sqrt(jnp.where(valid,radicand,1.))
    numerator = a*b+jnp.sqrt(c)*root
    upper = numerator/jnp.where(valid,coefficient,1.)
    lower = (b*b+c*mass*mass)/jnp.where(numerator != 0,numerator,1.)
    return jnp.where(valid,jnp.stack((lower,upper)),jnp.inf)


def domain_edges(energy, bounds, **options):
    """Retain all full-support edges and add every rectangular crossing."""
    edges,status = panels.energy_edges(energy,**options)
    el0,el1,c0,c1 = bounds
    lo,hi = jnp.clip(jnp.stack((el0,el1)),edges[0],edges[-1])
    ml=options['lepton_mass']; c=options['wrapper_constants']
    roots=jnp.concatenate([_cosine_roots(energy,ml,cosine,x,c.nucleon_mass)
                           for cosine in (c0,c1) for x in (c.epsilon,1-c.epsilon)])
    return jnp.sort(jnp.clip(jnp.concatenate((edges,roots)),lo,hi),stable=True),status



def transfer_edges(low, high, nu, *, pion_mass, nucleon_mass):
    """Q² interfaces where the pion polar cone or Delta panels change topology."""
    pion=jnp.sqrt(jnp.maximum(nu*nu-pion_mass*pion_mass,0.))
    switch=(2.-pion)**2-nu*nu
    switch=jnp.where(pion<2.,switch,high)
    resonance=4*((nucleon_mass+jnp.asarray([nu,-nu]))**2-(nucleon_mass+pion_mass)**2)
    root=jnp.sqrt(jnp.maximum(resonance,0.))
    radii=jnp.concatenate((root+pion,root-pion,pion-root))
    cones=jnp.where(jnp.tile(resonance>=0,3)&(radii>0),radii*radii-nu*nu,high)
    clipped=(resonance+4.)/2-pion*pion-nu*nu
    return jnp.sort(jnp.clip(jnp.concatenate((jnp.stack((low,high,switch)),cones,clipped)),low,high),stable=True)


def _reduce(values,statuses,weights):
    value=jnp.sum(values*weights)
    worst=jnp.where(jnp.any(statuses==Status.INVALID_INPUT),Status.INVALID_INPUT,jnp.max(statuses))
    worst=jnp.where((worst<=Status.PHYSICAL_ZERO)&~jnp.isfinite(value),Status.NONCONVERGED,worst)
    return value,jnp.where(worst<=Status.PHYSICAL_ZERO,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK),worst)


def _zero(_):
    return jnp.asarray(0.),jnp.asarray(Status.PHYSICAL_ZERO,dtype=jnp.int64)


def transfer_integral(energy, el, transfer_rule, *, cosine_lower=-1., cosine_upper=1.,
                      polar_mapping='quadratic',transfer_scale=.02,transfer_mapping='reciprocal',
                      split_transfer=False, clip_cosine=False, **options):
    """Ordinary dσ/dEl with complete current-state transfer support."""
    e=jnp.asarray(energy)
    base=panels._geometry_options(options)
    q=geometry.transfer_bounds(e,el,**base)
    ml=options['lepton_mass']; c=options['constants'].optical; hb=c.hbar
    den=2*e*q.momentum; centre=2*e*el-ml*ml
    low,high=q.lower,q.upper
    if clip_cosine:
        low=jnp.maximum(low,centre-den*cosine_upper)
        high=jnp.minimum(high,centre-den*cosine_lower)
    qn,qw=transfer_rule

    def transfer(_):
        fields=prepared.prepare(e/hb-el/hb,mass_number=options['mass_number'],
                charge=options['charge'],pion_mass=options['pion_mass'],geometry=options['geometry'],
                constants=options['constants'],normalization_rule=options['normalization_rule'])
        if split_transfer:
            edges=transfer_edges(low,high,e-el,pion_mass=hb*options['pion_mass'],nucleon_mass=hb*c.nucleon_mass)
        else:
            edges=jnp.stack((low,high))
        def by_panel(bounds):
            lo,hi=bounds
            def nonempty(_):
                def at_q(v):
                    if transfer_mapping=='reciprocal':
                        q2,jac=panels.transfer_point(lo,hi,v,transfer_scale)
                    elif transfer_mapping=='log':
                        scale=jnp.maximum(transfer_scale,lo)
                        width=jnp.log1p((hi-lo)/scale)
                        q2=lo+scale*jnp.expm1(width*v)
                        jac=scale*width*jnp.exp(width*v)
                    else:
                        raise ValueError('Explicit reciprocal or shifted logarithmic transfer map required')
                    value=projection.outgoing_density(e,el,(centre-q2)/den,**options,
                               polar_mapping=polar_mapping,_prepared_fields=fields)
                    return value.value*jac/den,value.value_status
                values,statuses=jax.lax.map(at_q,qn)
                return _reduce(values,statuses,qw)
            return jax.lax.cond(hi>lo,nonempty,_zero,None)
        values,statuses=jax.lax.map(by_panel,jnp.stack((edges[:-1],edges[1:]),axis=1))
        return _reduce(values,statuses,jnp.ones_like(values))
    value,status=jax.lax.cond((q.value_status==Status.OK)&(high>low),transfer,_zero,None)
    status=jnp.where(q.value_status>1,q.value_status,status)
    return value,status

def integral(energy, energy_rule, transfer_rule, *, bounds=None, polar_mapping='quadratic',
             transfer_scale=.02, panel_index=None, transfer_mapping='reciprocal',
             split_transfer=False, energy_mapping='linear', resolution_panels=1, **options):
    """GeV^-2 per nucleus over the full ordinary measure or its rectangle.

    A prepared wave is constructed once at each live pion energy and passed to
    all transfer nodes of that energy. No state survives an integral call.
    """
    e=jnp.asarray(energy)
    if bounds is None:
        edges,chart_status=panels.energy_edges(e,**options)
        c0,c1=-1.,1.
        valid=jnp.isfinite(e)&(e>0)
    else:
        bounds=jnp.asarray(bounds)
        if bounds.shape!=(4,):
            raise ValueError('Expected El lower/upper and cosine lower/upper')
        el0,el1,c0,c1=bounds
        valid=(jnp.isfinite(e)&(e>0)&jnp.all(jnp.isfinite(bounds))&(el0>=0)&(el0<=el1)
               &(c0>=-1)&(c1<=1)&(c0<=c1))
        edges,chart_status=domain_edges(e,bounds,**options)
    if type(resolution_panels) is not int or resolution_panels<1:
        raise ValueError('Static positive number of AR energy resolution panels required')
    en,ew=energy_rule
    if resolution_panels!=1:
        en=((jnp.arange(resolution_panels)[:,None]+en[None,:])/resolution_panels).reshape(-1)
        ew=jnp.tile(ew/resolution_panels,resolution_panels)
    def by_panel(item):
        index,left,right=item
        def active_panel(_):
            def at_energy(u):
                if energy_mapping=='linear':
                    el=left+(right-left)*u
                    jac=right-left
                elif energy_mapping=='nu-log':
                    nu_low=e-right
                    logarithm=jnp.log((e-left)/nu_low)
                    nu=nu_low*jnp.exp(logarithm*u)
                    el=e-nu
                    jac=nu*logarithm
                else:
                    raise ValueError('Explicit linear or logarithmic energy transfer map required')
                value,status=transfer_integral(e,el,transfer_rule,cosine_lower=c0,cosine_upper=c1,
                       polar_mapping=polar_mapping,transfer_scale=transfer_scale,transfer_mapping=transfer_mapping,
                       split_transfer=split_transfer,clip_cosine=bounds is not None,**options)
                return value*jac,status
            values,statuses=jax.lax.map(at_energy,en)
            return _reduce(values,statuses,ew)
        use=(right>left)&((index==panel_index) if panel_index is not None else True)
        return jax.lax.cond(use,active_panel,_zero,None)

    def integrate(_):
        values,statuses=jax.lax.map(by_panel,(jnp.arange(edges.size-1),edges[:-1],edges[1:]))
        return _reduce(values,statuses,jnp.ones_like(values))
    value,status=jax.lax.cond(valid&(chart_status==Status.OK),integrate,_zero,None)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(chart_status>1,chart_status,status))
    return projection.Result(jnp.where(status<=1,value,jnp.nan),status,
                             jnp.where(status<=1,Status.UNQUALIFIED,status),jnp.nan)
