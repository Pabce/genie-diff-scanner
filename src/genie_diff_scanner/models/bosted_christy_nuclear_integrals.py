"""Developing regular-box integral of the native nuclear Bosted density.

GENIE b230cbdd BostedChristyEMPXSec, Igor Kakorin / GENIE. This explicit
profile excludes all shifted-node response thresholds, the D20/D200 switch,
EMC clamps and the A>2 MEC2009 cutoff from its integration rectangle. It does
not represent a native Integral or a box crossing those physical surfaces.
"""
import jax
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.core.contracts import Status
from . import bosted_christy as response,bosted_christy_nuclear as n,bosted_christy_nuclear_xsec as point
from .bosted_christy_xsec import Result


def regular_box(parameters,wlow,whigh,qlow,qhigh,*,mass_number,tables):
    """Conservative sufficient smooth-box domain, with all bounds live.

    For the99-node rule, each shifted invariant increases with W when
    |offset*pF|+Er<PM; its minimum over all nodes/Q² is the least offset at
    Wlow,Qhigh. For the20-node rule K=MD-sqrt(AM²+p²), K>|pz| gives monotone W.
    When K<AM, negative-pz nodes decrease with Q² and positive-pz nodes are
    concave in Q²; hence each node's minimum is at one of the Q² endpoints.
    """
    p=lambda k:jnp.asarray(parameters[response.PREFIX+k]);pm=p('PM');am=p('AM');mp=p('MP')
    good=(wlow>jnp.maximum(pm,am))&(whigh>wlow)&(qlow>0)&(qhigh>qlow)&(qhigh<.3)
    threshold=jnp.maximum((mp+p('Meta'))**2,(mp+2*p('Mpi0'))**2)
    if mass_number==2:
        p2=jnp.asarray(tables.deuterium_p2_20);pz=jnp.asarray(tables.deuterium_pz20)
        k=p('MD')-jnp.sqrt(jnp.where(am*am+p2>0,am*am+p2,1.))
        qs=jnp.asarray([qlow,qhigh]);nu=(wlow*wlow-am*am+qs)/(2*am)
        shifted=k[:,None]**2-qs-p2[:,None]+2*k[:,None]*nu+2*pz[:,None]*jnp.sqrt(nu*nu+qs)
        good &= (wlow*wlow>1.30)&jnp.all(p2>=0)&jnp.all((k>jnp.abs(pz))&(k<am))
        good &= jnp.min(shifted)>jnp.maximum(1.155,threshold)
    else:
        kf=n.selected_map(parameters,point.MAP_PREFIXES[0],mass_number,positive_clip=True)
        er=n.selected_map(parameters,point.MAP_PREFIXES[1],mass_number,positive_clip=True)
        b=jnp.asarray(tables.nuclear_offsets)*kf/2;least=jnp.min(b)
        nu=(wlow*wlow-pm*pm+qhigh)/(2*pm)
        shifted=wlow*wlow+2*least*jnp.sqrt(nu*nu+qhigh)-2*er*(nu+pm)
        good &= (least<=0)&(jnp.max(jnp.abs(b))+er<pm)&(shifted>jnp.maximum(1.159,threshold))
        xmin=qlow/(whigh*whigh-pm*pm+qlow);xmax=qhigh/(wlow*wlow-pm*pm+qhigh)
        good &= (xmin>.0085)&(xmax<.70)
        # A positive product upper bound proves the literal1e-9 cutoff is
        # inactive-zero throughout the box, rather than merely at ordinates.
        c=p('MEC2009');p18=n.selected_map(parameters,point.MAP_PREFIXES[2],mass_number,positive_clip=False)
        nmin=(wlow*wlow-am*am+qlow)/(2*am);xm=qlow/(whigh*whigh-am*am+qlow)
        upper=c[0]*jnp.exp(-(wlow-c[1])**2/c[2])/(1+.3/c[3])**c[4]*nmin**c[5]*(1+p18*mass_number**(c[6]+c[7]*xm))
        good &= (c[0]>=0)&(c[2]>0)&(c[3]>0)&(c[4]>=0)&(c[5]<=0)&(c[7]<=0)&(p18>=0)&(wlow>c[1])&(nmin>0)&(upper<1e-9)
    return good


def integral(parameters,energy,*,mass_number,charge,probe,use_mec,constants,tables,
             w_lower,w_upper,q2_lower,q2_upper,w_order=16,q2_order=16):
    """Raw supported-box integral, GeV^-2 per nucleus; no refinement certificate.

    Four configured cuts remain live. Outside the conservative smooth-box
    profile this function returns UNQUALIFIED/NaN; it never silently drops
    shifted-node boundaries. General derivatives remain unqualified even
    inside this profile until selected-coordinate receipts establish them.
    """
    if type(w_order) is not int or type(q2_order) is not int or min(w_order,q2_order)<2:raise ValueError('Static Gaussian orders>=2 required')
    e,wl,wh,ql,qh=map(jnp.asarray,(energy,w_lower,w_upper,q2_lower,q2_upper))
    valid=jnp.all(jnp.isfinite(jnp.asarray([e,wl,wh,ql,qh])))&(e>0)&(wl<=wh)&(ql<=qh)
    p=lambda k:jnp.asarray(parameters[response.PREFIX+k])
    lo=jnp.maximum(wl,p('Wmin'));hi=jnp.minimum(wh,p('Wmax'))
    qlo=jnp.maximum(ql,p('Q2min'));qhi=jnp.minimum(qh,p('Q2max'))
    opened=(hi>lo)&(qhi>qlo)
    regular=regular_box(parameters,lo,hi,qlo,qhi,mass_number=mass_number,tables=tables)
    regular &= e>(hi*hi-p('PM')**2+qhi)/(2*p('PM'))
    preflight=point.density(parameters,e,2.3,.15,mass_number=mass_number,charge=charge,probe=probe,use_mec=use_mec,constants=constants,tables=tables)
    valid &= preflight.value_status!=Status.INVALID_INPUT
    active=valid&opened&regular
    a=jnp.where(active,lo,2.2);b=jnp.where(active,hi,2.4)
    c=jnp.where(active,qlo,.1);d=jnp.where(active,qhi,.2)
    wz,ww=np.polynomial.legendre.leggauss(w_order);qz,qw=np.polynomial.legendre.leggauss(q2_order)
    ws=a+(b-a)*jnp.asarray((wz+1)/2);weights=(b-a)*jnp.asarray(ww/2)
    span=jnp.log(d/c);qs=c*jnp.exp(span*jnp.asarray((qz+1)/2));qweights=span*qs*jnp.asarray(qw/2)
    def ordinate(pair):
        w,weight=pair
        raw=point.density(parameters,e,w,qs,mass_number=mass_number,charge=charge,probe=probe,use_mec=use_mec,constants=constants,tables=tables)
        good=jnp.all(raw.value_status<=Status.PHYSICAL_ZERO);bad=jnp.any(raw.value_status==Status.INVALID_INPUT)
        return weight*jnp.sum(qweights*raw.value),good,bad
    values,success,invalid=jax.lax.map(jax.checkpoint(ordinate),(ws,weights))
    value=jnp.where(opened,jnp.where(regular,jnp.sum(values),jnp.nan),0.)
    valid &= ~jnp.any(invalid)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(opened&(~regular|~jnp.all(success)|~jnp.isfinite(value)|(value<0)),Status.UNQUALIFIED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    return Result(jnp.where(valid,value,jnp.nan),status,jnp.where(status>1,status,Status.UNQUALIFIED),jnp.nan)
