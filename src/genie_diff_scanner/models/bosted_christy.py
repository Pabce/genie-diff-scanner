"""Literal Bosted–Christy electromagnetic response dependencies, unqualified.

Source: GENIE b230cbdd BostedChristyEMPXSec.cxx, Igor Kakorin / GENIE
Collaboration, based on the Christy–Bosted proton and deuterium fits.
XML vectors are live arrays. Numeric constants/table data are separate inputs.
This module does not silently repair the owning class's undefined total or
free-target low-W paths; native comparison is required before promotion.
"""
from typing import NamedTuple
import jax.numpy as jnp

PREFIX='BostedChristyFitEM-'
RESPONSE_SCALARS=('MP','Mpi0','Meta')
RESPONSE_VECTORS={
    'PionBRp':7,'PionBRD':7,'EtaBR':7,'ResMass':7,'ResWidth':7,
    'ResAT0p':7,'Resap':7,'Resbp':7,'Rescp':7,
    'ResAT0D':7,'ResaD':7,'ResbD':7,'RescD':7,
    'ResAL0':7,'Resd':7,'Rese':7,
    'NRXSecT1p':5,'NRXSecT2p':5,'NRXSecT1D':5,'NRXSecT2D':5,'NRXSecL':6,
}


class Constants(NamedTuple):
    microbarn:float
    angular_momenta:tuple
    transverse_scale:float=.91
    damping_other:float=.215
    damping_proton_delta:float=.14462
    damping_deuterium_delta:float=.1446
    nr_transverse_m0:float=.125
    nr_longitudinal_m0:float=4.2802
    nr_transverse_q0:float=.05
    nr_longitudinal_q0:float=.125
    nr_log_scale:float=.330


def _positive_root(rad):
    """Native max-zero value, with a finite inactive-branch AD calculation."""
    return jnp.where(rad>0,jnp.sqrt(jnp.where(rad>0,rad,1.)),0.)


def _momenta(w,mp,mpi,meta):
    w2=w*w;mp2=mp*mp
    def momentum(mass):
        energy=(w2+mass*mass-mp2)/(2*w)
        return _positive_root(energy*energy-mass*mass)
    return momentum(mpi),momentum(2*mpi),momentum(meta)


def sigma_resonance(parameters,q2,w,*,constants,polarization=0,is_deuterium=False):
    """Unchecked native sigmaR, GeV^-2; sf0 transverse, sf1 longitudinal.

    The deuterium selector forces transverse response, exactly as native.
    Resonance/meson threshold derivatives need their own domain qualification.
    """
    if polarization not in (0,1) or type(is_deuterium) is not bool:raise ValueError('Static response selectors required')
    if len(constants.angular_momenta)!=7:raise ValueError('Seven native angular momenta required')
    p=lambda key:jnp.asarray(parameters[PREFIX+key]);c=constants
    q,w=jnp.broadcast_arrays(jnp.asarray(q2),jnp.asarray(w));mp=p('MP');mpi=p('Mpi0');eta=p('Meta')
    w2=w*w;mp2=mp*mp;k=(w2-mp2)/(2*mp);kcm=(w2-mp2)/(2*w)
    pion,two,etap=_momenta(w,mp,mpi,eta);suffix='D' if is_deuterium else 'p'
    sf=0 if is_deuterium else polarization;result=jnp.zeros_like(q+w)
    for i in range(7):
        mr=p('ResMass')[i];width=p('ResWidth')[i];ell=constants.angular_momenta[i];mr2=mr*mr
        damping=(c.damping_deuterium_delta if is_deuterium else c.damping_proton_delta) if i==0 else c.damping_other
        kr=(mr2-mp2)/(2*mp);kcmr=(mr2-mp2)/(2*mr)
        pir,twor,etar=_momenta(mr,mp,mpi,eta)
        pw0=width*(pion/pir)**(1+2*ell)*((pir*pir+damping*damping)/(pion*pion+damping*damping))**ell
        if is_deuterium and i==1:
            # Literal eta numerator with two-pion damping denominator.
            pw1=width*(etap/etar)**(1+2*ell)*((twor*twor+damping*damping)/(two*two+damping*damping))**ell
        else:
            pw1=w/mr*width*(two/twor)**(4+2*ell)*((twor*twor+damping*damping)/(two*two+damping*damping))**(2+ell)
        pw2=0.
        if not is_deuterium and i in (1,4):
            pw2=width*(etap/etar)**(1+2*ell)*((etar*etar+damping*damping)/(etap*etap+damping*damping))**ell
        brpi=p('PionBR'+suffix)[i];breta=0. if is_deuterium else p('EtaBR')[i]
        running=brpi*pw0+(1-brpi-breta)*pw1+breta*pw2
        pgamma=width*(kcm/kcmr)**2*(kcmr*kcmr+damping*damping)/(kcm*kcm+damping*damping)
        if sf==0:
            amplitude=p('ResAT0'+suffix)[i]*(1+p('Resa'+suffix)[i]*q/(1+p('Resb'+suffix)[i]*q))/(1+q/c.transverse_scale)**p('Resc'+suffix)[i]
        else:
            amplitude=p('ResAL0')[i]*q/(1+p('Resd')[i]*q)*jnp.exp(-p('Rese')[i]*q)
        bw=kr/k*kcmr/kcm/width*running*pgamma/((w2-mr2)**2+mr2*running*running)
        result += bw*amplitude*amplitude
    return w*result*c.microbarn


def sigma_nonresonance(parameters,q2,w,*,constants,polarization=0,is_deuterium=False):
    """Unchecked native sigmaNR, GeV^-2, preserving fitted signed coefficients."""
    if polarization not in (0,1) or type(is_deuterium) is not bool:raise ValueError('Static response selectors required')
    p=lambda key:jnp.asarray(parameters[PREFIX+key]);c=constants
    q,w=jnp.broadcast_arrays(jnp.asarray(q2),jnp.asarray(w));mp=p('MP');mpi=p('Mpi0');sf=0 if is_deuterium else polarization
    m0=c.nr_transverse_m0 if sf==0 else c.nr_longitudinal_m0
    q0=c.nr_transverse_q0 if sf==0 else c.nr_longitudinal_q0
    xprime=1/(1+(w*w-(mp+mpi)**2)/(q+q0));result=jnp.zeros_like(q+w)
    if sf==0:
        suffix='D' if is_deuterium else 'p'
        for i in range(2):
            coef=p('NRXSecT'+str(i+1)+suffix)
            result += coef[0]/(q+coef[1])**(coef[2]+coef[3]*q+coef[4]*q*q)*(w-(mp+mpi))**(1.5+i)
        result *= xprime
    else:
        coef=p('NRXSecL');xb=q/(q+w*w-mp*mp)
        t=jnp.log(jnp.log((q+m0)/c.nr_log_scale/c.nr_log_scale)/jnp.log(m0/c.nr_log_scale/c.nr_log_scale))
        result=coef[0]*(1-xprime)**(coef[2]+coef[1]*t)/(1-xb)/(q+q0)*(q/(q+q0))**coef[3]*xprime**(coef[4]+coef[5]*t)
    return result*c.microbarn
