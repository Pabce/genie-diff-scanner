"""Developing pure HEDIS LO channel-table construction; not yet qualified.

The pinned GENIE implementation serializes each generated SF to six significant
digits. ``native_text6`` models that discontinuous map explicitly: its local
coupling derivatives are generally zero, not derivatives of an unrounded model.
``continuous`` exposes the mathematical pre-serialization construction as a
separate profile. Neither raw profile supplies an acceptance certificate.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from genie_diff_scanner.assets import lhagrid

CKM_KEYS=tuple('M'+u+d for u in 'uct' for d in 'dsb')
KEYS=('MassW','MassZ','Rho','Sin2ThW',*CKM_KEYS,'XGrid-Min','Q2Grid-Min','Q2Grid-Max')


class Channel(NamedTuple):
    current:str
    probe:int
    hit:int
    initial:int
    sea:bool
    final:int


class Constants(NamedTuple):
    proton_mass:float=.938272081
    neutron_mass:float=.939565413
    quark_masses:tuple=(0.,0.,0.,1.3,4.5,180.)


class Tables(NamedTuple):
    x:jax.Array
    q2:jax.Array
    values:jax.Array  # channel, Q2, x, F1/F2/F3
    defined:jax.Array


def channels(current,probe,hit):
    """Enumerate the native weak LO channels in one nucleon/sign profile."""
    if current not in ('CC','NC') or probe not in (12,-12,14,-14,16,-16) or hit not in (2212,2112):
        raise ValueError('Explicit weak neutrino/nucleon HEDIS channel required')
    if current=='NC':
        initial=[(1,False),(2,False)]+[(q,True) for q in (1,2,3,4,5,-1,-2,-3,-4,-5)]
    else:
        initial=([(1,False),(1,True),(3,True),(5,True),(-2,True),(-4,True)] if probe>0
                 else [(2,False),(2,True),(4,True),(-1,True),(-3,True),(-5,True)])
    out=[]
    for q,sea in initial:
        final=(q,) if current=='NC' else tuple(f*(1 if q>0 else -1) for f in ((1,3,5) if abs(q) in (2,4) else (2,4,6)))
        out.extend(Channel(current,probe,hit,q,sea,f) for f in final)
    return tuple(out)


def midpoint_axis(lower,upper,size):
    """Native log10 midpoint grid with successive addition, not linspace."""
    if type(size) is not int or size<2:raise ValueError('Static grid size>=2 required')
    start=jnp.log10(lower);step=jnp.abs(start-jnp.log10(upper))/size
    def next_point(logvalue,_):return logvalue+step,10**(logvalue+.5*step)
    return jax.lax.scan(next_point,start,None,length=size)[1]


def round_text6(value):
    """Six-significant-digit decimal quantization; no straight-through AD.

    Ordinary double arithmetic can differ at decimal rounding ties. Exact ties
    and nearby rounding uncertainty require separate derivative disposition.
    """
    absolute=jnp.abs(value);safe=jnp.where((absolute>0)&jnp.isfinite(absolute),absolute,1.)
    scale=10**(jnp.floor(jnp.log10(safe))-5)
    rounded=jnp.round(value/scale)*scale
    return jnp.where(absolute==0,0.,rounded)


def structure_tables(parameters,pdf,channel_list,*,nx=16,nq2=16,threshold=0,
                     serialization='continuous',constants=Constants()):
    """Rebuild all requested channel SF tables with live XML dependencies.

    PDF metadata and quark masses are explicit fixed asset inputs. The table
    generation masses are the native on-shell p/n masses, even if a later
    density interaction uses a different hit-nucleon four-momentum.
    """
    if set(parameters)!=set(KEYS):raise ValueError('Complete HEDIS-SF parameter closure required')
    if threshold not in (0,1,2,3):raise ValueError('Native quark threshold selector must be0..3')
    if serialization not in ('continuous','native_text6'):raise ValueError('Explicit SF serialization profile required')
    if not channel_list:raise ValueError('At least one channel required')
    for c in channel_list:
        if c not in channels(c.current,c.probe,c.hit):raise ValueError('Invalid native HEDIS quark channel')
    p=parameters
    valid=(jnp.all(jnp.isfinite(jnp.array(tuple(p.values()))))&(p['MassW']>0)&(p['MassZ']>0)
           &(p['Rho']!=-1)&(p['XGrid-Min']>0)&(p['XGrid-Min']<1)
           &(p['Q2Grid-Min']>0)&(p['Q2Grid-Max']>p['Q2Grid-Min'])
           &jnp.all(jnp.isfinite(jnp.array(constants.quark_masses)))
           &jnp.all(jnp.array(constants.quark_masses)>=0)
           &jnp.isfinite(constants.proton_mass)&jnp.isfinite(constants.neutron_mass)
           &(constants.proton_mass>0)&(constants.neutron_mass>0))
    sx=jnp.where(valid,p['XGrid-Min'],1e-6)
    qlo=jnp.where(valid,p['Q2Grid-Min'],.1);qhi=jnp.where(valid,p['Q2Grid-Max'],1e10)
    x=midpoint_axis(sx,1.,nx);q2=midpoint_axis(qlo,qhi,nq2)
    xx=x[None,None,:];qq=q2[None,:,None]
    rho=p['Rho'];safe_rho=jnp.where(rho!=-1,rho,0.)
    angle=jnp.where(rho==0,p['Sin2ThW'],1-p['MassW']**2/p['MassZ']**2/(1+safe_rho))
    pids=[];subtract=[];c2=[];c3=[];mn=[];mf=[]
    for c in channel_list:
        iq=c.initial;aq=abs(iq)
        mapped=(3-aq if c.hit==2112 else aq) if aq<=2 else aq
        pid=(-mapped if c.sea else mapped) if aq<=2 else iq
        pids.append(pid);subtract.append(not c.sea)
        if c.current=='CC':
            up=aq if aq in (2,4,6) else abs(c.final)
            down=aq if aq in (1,3,5) else abs(c.final)
            coupling=2*p['M'+'uct'[(up-2)//2]+'dsb'[(down-1)//2]]**2
            even=coupling;odd=coupling
        else:
            vector=(.5-4*angle/3) if aq in (2,4) else (-.5+2*angle/3)
            even=vector**2+.25
            odd=(.5-4*angle/3) if aq in (2,4) else (.5-2*angle/3)
        c2.append(even);c3.append(odd*(1 if iq>0 else -1)*(1 if c.probe>0 else -1))
        mn.append(constants.proton_mass if c.hit==2212 else constants.neutron_mass)
        mf.append(constants.quark_masses[abs(c.final)-1])
    mn=jnp.asarray(mn)[:,None,None];mf=jnp.asarray(mf)[:,None,None]
    accepted=jnp.ones((len(channel_list),nq2,nx),dtype=bool)
    if threshold in (1,2):accepted &= qq*(1/xx-1)+mn*mn>(mn+mf)**2
    z=xx*(1+mf*mf/qq) if threshold in (2,3) else jnp.broadcast_to(xx,accepted.shape)
    # A vetoed native cell never queries LHAPDF. Keep traced inactive values
    # finite, but an active slow-rescaled x>1 remains unsupported/NaN.
    zs=jnp.where(accepted,z,xx)
    xp=jnp.maximum(zs,pdf.x[0]);qp=jnp.clip(qq,pdf.q2[0],pdf.q2[-1])
    pid=jnp.asarray(pids)[:,None,None]
    first=jnp.maximum(lhagrid.xfx_q2(pdf,pid,xp,qp)/zs,0.)
    second=jnp.maximum(lhagrid.xfx_q2(pdf,-jnp.abs(pid),xp,qp)/zs,0.)
    density=first-jnp.where(jnp.asarray(subtract)[:,None,None],second,0.)
    cp2=jnp.asarray(c2)[:,None,None];cp3=jnp.asarray(c3)[:,None,None]
    values=jnp.stack((density*cp2/2,density*cp2*zs,density*cp3),axis=-1)
    values=jnp.where(accepted[...,None],values,0.)
    if serialization=='native_text6':values=round_text6(values)
    defined=valid&jnp.all(jnp.isfinite(values))
    return Tables(x,q2,jnp.where(valid,values,jnp.nan),defined)


def evaluate_tables(tables,x,q2):
    """Native BLI2D physical-coordinate clamping and left-sided knot interval.

    Return (...,channel,3). Exact knots/clamp boundaries need explicit gradient
    status in a future checked wrapper; this function is raw numerical algebra.
    """
    x,q2=jnp.broadcast_arrays(jnp.asarray(x),jnp.asarray(q2))
    valid=tables.defined&jnp.isfinite(x)&jnp.isfinite(q2)
    x=jnp.clip(x,tables.x[0],tables.x[-1]);q2=jnp.clip(q2,tables.q2[0],tables.q2[-1])
    ix=jnp.clip(jnp.searchsorted(tables.x,x,side='left')-1,0,len(tables.x)-2)
    iq=jnp.clip(jnp.searchsorted(tables.q2,q2,side='left')-1,0,len(tables.q2)-2)
    tx=(x-tables.x[ix])/(tables.x[ix+1]-tables.x[ix]);tq=(q2-tables.q2[iq])/(tables.q2[iq+1]-tables.q2[iq])
    values=jnp.transpose(tables.values,(1,2,0,3))
    lo=(1-tq[...,None,None])*values[iq,ix]+tq[...,None,None]*values[iq+1,ix]
    hi=(1-tq[...,None,None])*values[iq,ix+1]+tq[...,None,None]*values[iq+1,ix+1]
    result=(1-tx[...,None,None])*lo+tx[...,None,None]*hi
    return jnp.where(valid[...,None,None],result,jnp.nan)
