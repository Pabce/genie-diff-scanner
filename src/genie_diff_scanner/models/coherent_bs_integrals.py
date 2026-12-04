"""Live Q²/y integration of the non-FM Berger–Sehgal native point rule.

The owning density keeps its 100 logarithmic t cells. This outer deterministic
rule integrates the same rectangular COHXSec measure with physical support
and pion-response changes made explicit. Raw results require independent
refinement; arbitrary geometry/asset derivatives are not qualified.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.core.contracts import Status
from . import coherent_bs as point
from .coherent_rs import Result,_edges,limits

PARAMETER_KEYS=point.PARAMETER_KEYS+('integrator::COH-Q2-max',)

class Geometry(NamedTuple):
    nu:object
    weights:object
    opened:object


def _curves(parameters,energy,mass,pion,epsilon,table,use_rs,*,floor=None):
    """Affine Q² curves, bounds first to own exact-equality tangents."""
    a=jnp.asarray([0.,2*mass*epsilon,0.,2*mass*(1-epsilon),2*mass,-4*energy])
    b=jnp.asarray([epsilon if floor is None else floor,0.,parameters['integrator::COH-Q2-max'],0.,-2*mass*pion-pion*pion,4*energy*energy])
    if not use_rs:
        # Tpi=1 is an actual branch switch, distinct from the table knots.
        kinetic=jnp.concatenate((jnp.asarray([1.]),jnp.asarray(table.kinetic_energy)))
        a=jnp.concatenate((a,jnp.full_like(kinetic,2*mass)))
        b=jnp.concatenate((b,-2*mass*(pion+kinetic)-pion*pion))
    return a,b


def _pcac_crossings(a,b,energy,lepton_mass,fallback):
    """Both roots of affine Q²=ml² ν/(E−ν), with safe inactive branches."""
    bb=b+lepton_mass*lepton_mass-a*energy;cc=-b*energy
    disc=bb*bb-4*a*cc;real=(a!=0)&(disc>0)
    root=jnp.sqrt(jnp.where(real,disc,1.));den=jnp.where(a!=0,2*a,1.)
    lo=jnp.where(real,(-bb-root)/den,fallback)
    hi=jnp.where(real,(-bb+root)/den,fallback)
    linear=(a==0)&(bb!=0)
    lin=-cc/jnp.where(bb!=0,bb,1.)
    return jnp.concatenate((jnp.where(linear,lin,lo),hi))


def geometry(parameters,energy,*,target_mass,lepton_mass,current,fit,nucleus_table,
             constants,use_rs_pion_xsec,y_order=12,y_panels=8,floor=None,y_bounds=None):
    """Live ν=E y panels; weights include dν/E, so no hidden Jacobian."""
    if any(type(n) is not int or n<2 for n in (y_order,y_panels)):
        raise ValueError('Static y order and panel counts >=2 required')
    c=constants;e=jnp.asarray(energy);en=jnp.where(e>0,e,5.)
    _,_,yl,yh,above,_=limits(en,target_mass,lepton_mass,current=current,constants=c)
    if y_bounds is not None:
        yl,yh=jnp.maximum(yl,y_bounds[0]),jnp.minimum(yh,y_bounds[1])
    opened=above&(e>0)&(yh>yl)
    low=jnp.where(opened,en*yl,1.);high=jnp.where(opened,en*yh,1.)
    mpi=c.pion_mass if current=='CC' else c.neutral_pion_mass
    a,b=_curves(parameters,en,target_mass,mpi,c.epsilon,nucleus_table,use_rs_pion_xsec,floor=floor)
    cuts=[jnp.asarray([low,high]),jnp.hypot(jnp.asarray(fit.high_threshold),mpi)]
    # All intersections that can change the lower/upper support or placement
    # of a response cut. Parallel table lines never cross one another.
    for i in range(6):
        den=a[i]-a[i+1:];cross=(b[i+1:]-b[i])/jnp.where(den!=0,den,1.)
        cuts.append(jnp.where(den!=0,cross,low))
    if current=='CC':cuts.append(_pcac_crossings(a,b,en,lepton_mass,low))
    cuts.append(jnp.exp(jnp.linspace(jnp.log(low),jnp.log(high),y_panels+1))[1:-1])
    edges=_edges(jnp.clip(jnp.concatenate(cuts),low,high))
    z,w=np.polynomial.legendre.leggauss(y_order);width=edges[1:]-edges[:-1]
    nu=(edges[:-1,None]+width[:,None]*jnp.asarray((z+1)/2)).ravel()
    weights=(width[:,None]*jnp.asarray(w/2)/en).ravel()
    return Geometry(nu,jnp.where(opened,weights,0.),opened)


def q_nodes(parameters,nu,energy,*,target_mass,lepton_mass,current,nucleus_table,
            constants,use_rs_pion_xsec,q_order=12,q_panels=6,floor=None):
    """Live logarithmic Q² nodes, including all active carbon response cuts."""
    if any(type(n) is not int or n<2 for n in (q_order,q_panels)):
        raise ValueError('Static Q² order and panel counts >=2 required')
    c=constants;e=jnp.asarray(energy);mpi=c.pion_mass if current=='CC' else c.neutral_pion_mass
    a,b=_curves(parameters,e,target_mass,mpi,c.epsilon,nucleus_table,use_rs_pion_xsec,floor=floor)
    bound=a[:6]*nu+b[:6]
    low=jnp.maximum(bound[0],bound[1])
    if current=='CC':low=jnp.maximum(low,lepton_mass*lepton_mass*nu/(e-nu))
    high=jnp.min(bound[2:]);opened=high>low
    lo=jnp.where(opened,low,c.epsilon);hi=jnp.where(opened,high,c.epsilon)
    cuts=[jnp.asarray([lo,hi])]
    if not use_rs_pion_xsec:cuts.append(a[6:]*nu+b[6:])
    cuts.append(jnp.exp(jnp.linspace(jnp.log(lo),jnp.log(hi),q_panels+1))[1:-1])
    edges=_edges(jnp.clip(jnp.concatenate(cuts),lo,hi));logs=jnp.log(edges);width=logs[1:]-logs[:-1]
    z,w=np.polynomial.legendre.leggauss(q_order)
    q=jnp.exp(logs[:-1,None]+width[:,None]*jnp.asarray((z+1)/2))
    weights=q*width[:,None]*jnp.asarray(w/2)
    return q.ravel(),jnp.where(opened,weights,0.).ravel()


def q_cap_face(parameters, energy, *, mass_number, target_mass, lepton_mass,
               current, use_rs_pion_xsec, fit, nucleus_table, constants, y_order):
    """Leibniz face of the native non-FM COHXSec upper-Q² cap."""
    nodes = geometry(parameters,energy,target_mass=target_mass,lepton_mass=lepton_mass,
                     current=current,fit=fit,nucleus_table=nucleus_table,constants=constants,
                     use_rs_pion_xsec=use_rs_pion_xsec,y_order=y_order)
    p = {key:parameters[key] for key in point.PARAMETER_KEYS}
    cap = parameters['integrator::COH-Q2-max']
    safe_e = jnp.where(nodes.opened,energy,5.)
    y = jnp.where(nodes.weights != 0,nodes.nu/safe_e,.5)
    value = point.density(p,safe_e,cap,y,mass_number=mass_number,target_mass=target_mass,
                          lepton_mass=lepton_mass,current=current,use_rs_pion_xsec=use_rs_pion_xsec,
                          fit=fit,nucleus_table=nucleus_table,constants=constants).value
    return jnp.sum(jnp.where(nodes.weights != 0,nodes.weights*value,0.))


def integral(parameters,energy,*,mass_number,target_mass,lepton_mass,current,
             use_rs_pion_xsec,fit,nucleus_table,constants,y_order=12,q_order=12,
             y_panels=8,q_panels=6,owner_cut=True,bounds=None):
    """Fixed-rule total in GeV^-2/nucleus, integrating native dQ²dy density.

    The four continuous controls include the separate COHXSec upper Q² cap.
    Its Q²-min and t-max reads are inactive in this non-FM native integrator.
    A single rule has unknown numerical error and no derivative certificate.
    """
    if set(parameters)!=set(PARAMETER_KEYS):raise ValueError('All four BS total consumer coordinates are required')
    if current not in ('CC','NC') or type(mass_number) is not int or mass_number<=1:
        raise NotImplementedError('Weak coherent nuclear target profile required')
    if type(use_rs_pion_xsec) is not bool:raise TypeError('Explicit pion response selector required')
    if fit is None or (not use_rs_pion_xsec and nucleus_table is None):
        return Result(jnp.nan,Status.MISSING_ASSET,Status.MISSING_ASSET,jnp.nan)
    pp={k:parameters[k] for k in point.PARAMETER_KEYS};e,mt,ml=map(jnp.asarray,(energy,target_mass,lepton_mass));c=constants
    good=point._valid(pp,e,mt,ml,c,fit,None if use_rs_pion_xsec else nucleus_table)
    if owner_cut:
        good &= jnp.isfinite(parameters['integrator::COH-Q2-max'])&(parameters['integrator::COH-Q2-max']>c.epsilon)
    if bounds is not None:
        bounds=jnp.asarray(bounds)
        if bounds.shape!=(4,):
            raise ValueError('BS bin requires [Q² lower, Q² upper, y lower, y upper]')
        good &= jnp.all(jnp.isfinite(bounds))&(bounds[0]<=bounds[1])&(bounds[2]<=bounds[3])
        bounds=jnp.where(good,bounds,jnp.zeros(4))
    en=jnp.where(good,e,5.);mass=jnp.where(good,mt,12.);lepton=jnp.where(good,ml,0.)
    safe={k:jnp.where(good,v,1.) for k,v in parameters.items()};pointp={k:safe[k] for k in point.PARAMETER_KEYS}
    floor=None; y_bounds=None
    if not owner_cut:
        safe['integrator::COH-Q2-max']=2*mass*en
        floor=0.
    if bounds is not None:
        floor=jnp.maximum(c.epsilon if floor is None else floor,bounds[0])
        safe['integrator::COH-Q2-max']=jnp.minimum(safe['integrator::COH-Q2-max'],bounds[1])
        y_bounds=bounds[2:]
    nd=geometry(safe,en,target_mass=mass,lepton_mass=lepton,current=current,fit=fit,nucleus_table=nucleus_table,constants=c,use_rs_pion_xsec=use_rs_pion_xsec,y_order=y_order,y_panels=y_panels,floor=floor,y_bounds=y_bounds)
    def ordinate(pair):
        nu,weight=pair
        def evaluate(_):
            q,w=q_nodes(safe,nu,en,target_mass=mass,lepton_mass=lepton,current=current,nucleus_table=nucleus_table,constants=c,use_rs_pion_xsec=use_rs_pion_xsec,q_order=q_order,q_panels=q_panels,floor=floor)
            raw=point.density(pointp,en,q,nu/en,mass_number=mass_number,target_mass=mass,lepton_mass=lepton,current=current,use_rs_pion_xsec=use_rs_pion_xsec,fit=fit,nucleus_table=nucleus_table,constants=c)
            return weight*jnp.sum(jnp.where(w!=0,w*raw.value,0.))
        return jax.lax.cond(weight!=0,evaluate,lambda _:jnp.asarray(0.,dtype=jnp.float64),None)
    value=jnp.sum(jax.lax.map(jax.checkpoint(ordinate),(nd.nu,nd.weights)))
    status=jnp.where(~good,Status.INVALID_INPUT,jnp.where(~jnp.isfinite(value)|(value<0),Status.UNQUALIFIED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    return Result(jnp.where(good,value,jnp.nan),status,jnp.where(status>1,status,Status.UNQUALIFIED),jnp.nan)
