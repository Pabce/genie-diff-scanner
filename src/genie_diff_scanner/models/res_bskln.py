"""Free BSKLN weak resonance equations (qualification tracked separately).

Pinned GENIE BSKLNBaseRESPXSec2014; GENIE Collaboration, S. Dytman, J. Nowak,
G. Perdue, C. Andreopoulos, A. Papadopoulou, A. Ashkenazi and I. Kakorin.
All continuous XML coefficients remain live; selectors are static choices.
"""
from dataclasses import dataclass
import jax.numpy as jnp
import numpy as np
from .free_weak import weak_q2_limits
from . import res_weak as rs,res_em
from .free_weak import LEPTON_MASSES


@dataclass(frozen=True)
class Profile:
    lepton_model: str='BRS'
    vector_model: str='MiniBooNE'
    axial_model: str='MiniBooNE'

    def __post_init__(self):
        if self.lepton_model not in ('BRS','KLN'):raise ValueError('Unknown finite-mass lepton prescription')
        if self.vector_model not in ('Dipole','MiniBooNE','SaritaSchwinger'):raise ValueError('Unknown vector prescription')
        if self.axial_model not in ('Dipole','MiniBooNE','SaritaSchwinger'):raise ValueError('Unknown axial prescription')


def parameter_keys(current,profile=Profile()):
    keys=rs.parameter_keys(current)
    if profile.vector_model!='Dipole':keys+=('GVCAL-Cv3','GVCAL-Cv4','GVCAL-Cv51','GVCAL-Cv52')
    if profile.axial_model!='Dipole':keys+=('RES-CA50',)
    if profile.axial_model=='SaritaSchwinger':keys+=('GAcII','RES-Mb')
    return keys


def form_factors(p,w,q2,m,index,profile):
    """Native weak vector and axial factors for all three static choices."""
    go=(1+q2/(4*m*m))**(.5-index)
    gv=go/(1+q2/p['RES-Mv']**2)**2;ga=go/(1+q2/p['RES-Ma']**2)**2
    if profile.vector_model!='Dipole':
        cv0=1/(1+q2/(4*p['RES-Mv']**2));dip=(1+q2/p['RES-Mv']**2)**-2
        cv3=p['GVCAL-Cv3']*cv0*dip;cv4=-p['GVCAL-Cv4']*cv0*dip
        cv5=p['GVCAL-Cv51']*cv0/(1+q2/(p['RES-Mv']**2*p['GVCAL-Cv52']))**2
        gv3=(cv3*(w+m)/m+cv4*(w*w-q2-m*m)/(2*m*m)+cv5*(w*w+q2-m*m)/(2*m*m))/(2*jnp.sqrt(3.))
        gv1=-(cv3*(m*m+q2+m*w)/(w*m)+cv4*(w*w-q2-m*m)/(2*m*m)+cv5*(w*w+q2-m*m)/(2*m*m))/(2*jnp.sqrt(3.))
        pref=(1+q2/(m+w)**2)**(.5-index) if profile.vector_model=='MiniBooNE' else (1+q2/((m+w)*(m+m)))**(-index)
        gv=.5*pref*jnp.sqrt(3*gv3*gv3+gv1*gv1)
    if profile.axial_model!='Dipole':
        ca5=p['RES-CA50']/(1+q2/p['RES-Ma']**2)**2
        if profile.axial_model=='MiniBooNE':pref=(1+q2/(m+w)**2)**(.5-index)
        else:
            ca5/=1+p['GAcII']*q2/p['RES-Mb']**2
            pref=jnp.sqrt(1+q2/(m+w)**2)*(1+q2/(4*m*m))**(-index)
        ga=.5*jnp.sqrt(3.)*pref*(1-(w*w-q2-m*m)/(8*m*m))*ca5
    return gv,ga


def lepton_factors(energy,w,q2,m,ml,probe):
    """Squared native helicity coefficients and effective starred transfer."""
    v=(w*w-m*m+q2)/(2*m);ep=energy-v;pl=jnp.sqrt(ep*ep-ml*ml);q=jnp.sqrt(v*v+q2)
    cosine=(2*energy*ep-q2-ml*ml)/(2*energy*pl)
    ap=jnp.sqrt(energy*(ep-pl));am=jnp.sqrt(energy*(ep+pl))
    cm,cp=jnp.sqrt(1-cosine),jnp.sqrt(1+cosine)
    j0=jnp.stack((ap/w*cm*(m-ep-pl),am/w*cp*(m-ep+pl)),axis=-1)
    jx=jnp.stack((ap/q*cp*(pl-energy),am/q*cm*(pl+energy)),axis=-1)
    jy=jnp.stack((ap*cp,-am*cm),axis=-1)
    jz=jnp.stack((ap/(w*q)*cm*((energy+pl)*(m-ep)+pl*(energy+2*energy*cosine-pl)),
                  am/(w*q)*cp*((energy-pl)*(m-ep)+pl*(-energy+2*energy*cosine-pl))),axis=-1)
    if probe<0:j0,jx,jy,jz=(x[...,::-1] for x in (j0,jx,jy,jz))
    delta=jnp.abs(j0*j0-jz*jz);normalizer=jnp.sqrt(delta);rootq=jnp.sqrt(q2)
    qstar=rootq[...,None]*j0/normalizer;vstar=rootq[...,None]*jz/normalizer
    k=q/(energy*jnp.sqrt(2*q2));sign=1 if probe>0 else -1
    cl2=.5*k[...,None]**2*(jx-sign*jy)**2;cr2=.5*k[...,None]**2*(jx+sign*jy)**2;cs2=k[...,None]**2*delta
    return cl2,cr2,cs2,qstar,vstar


def raw(parameters,constants,energy,w,q2,*,current,probe,hit,resonance,norm,
        profile=Profile(),charged_pion_mass=.13957018):
    # Native rejects this charge/isospin channel before evaluating FKR or
    # lepton currents. Preserve that early zero, including reverse derivatives
    # at coordinates where an inactive massive-current expression is undefined.
    same=(probe>0 and hit==2212) or (probe<0 and hit==2112)
    if current=='CC' and not rs.DELTA[resonance] and same:
        return jnp.zeros_like(jnp.asarray(energy)+jnp.asarray(w)+jnp.asarray(q2),dtype=jnp.float64)
    p,c=parameters,constants;m=c.proton_mass if hit==2212 else c.neutron_mass;ir=res_em.INDEX[resonance]
    v=(w*w-m*m+q2)/(2*m);qq=v*v+q2;q=jnp.sqrt(qq);d=(w+m)**2+q2
    root=jnp.sqrt(2/jnp.asarray(p['RES-Omega']));mq=m*q/w;lam=root*mq;nomg=ir*p['RES-Omega'];zeta=p['RES-Zeta']
    gv,ga=form_factors(p,w,q2,m,ir,profile)
    tv=gv/(3*w*root);rv=jnp.sqrt(2.)*mq*(w+m)*gv/d;s=q2/qq*(3*w*m-q2-m*m)*gv/(6*m*m)
    ta=2/3*zeta/root*mq*ga/d;ra=jnp.sqrt(2.)/6*zeta*ga/w*(w+m+2*nomg*w/d)
    b=zeta/(3*w*root)*(1+(w*w-m*m-q2)/d)*ga
    cc=zeta/(6*q)*(w*w-m*m+nomg*(w*w-m*m-q2)/d)*ga/m
    fields=jnp.stack((-(rv-ra),-(rv+ra),-(tv-ta),-(tv+ta),s,b,cc,rv,tv),axis=-1)
    coupling=c.fermi_constant**2*(p['CKM-Vud']**2 if current=='CC' else 1.)
    pref=coupling/(8*jnp.pi)*q2/qq*w/m
    if current=='CC':
        cl2,cr2,cs2,qeff,veff=lepton_factors(energy,w,q2,m,LEPTON_MASSES[abs(probe)],probe)
        vs=(m*v-q2)/w;qs=jnp.sqrt(q2+vs*vs);a=1+(w*w+q2+m*m)/(2*m*w)
        expand=lambda value:jnp.asarray(value)[...,None]
        seff=(veff*expand(vs)-qeff*expand(qs))*expand((m*m+q2-3*w*m)*gv/(6*m*m*qq))
        beff=expand(zeta*ga/(3*w*root*qs))*(qeff+veff*expand(qs/(a*m)))
        ceff=((qeff*expand(qs)-veff*expand(vs))*expand(1/3+vs/(a*m))+veff*expand(2/3*w-q2/(a*m)+nomg/(3*a*m)))*expand(zeta*ga/(2*w*qs))
        if profile.lepton_model=='BRS':
            pole=expand(zeta*ga/(2*w*qs)/(charged_pion_mass**2+q2))*(qeff*expand(vs)-veff*expand(qs))
            beff+=pole*expand(2/(3*root)*(vs+qs*qs/(m*a)))
            ceff+=pole*expand(qs*(2/3*w-q2/(m*a)+nomg/(3*a*m)))
        ff=jnp.broadcast_to(fields[...,None,:],fields.shape[:-1]+(2,9)).at[...,4].set(seff).at[...,5].set(beff).at[...,6].set(ceff)
        amp=rs._amplitudes('CC',resonance,lam[...,None],ff,0.)
        left=expand(w/m)*(amp[...,1]**2+amp[...,3]**2);right=expand(w/m)*(amp[...,0]**2+amp[...,2]**2)
        scalar=expand(m/w*qq/q2)*(amp[...,4]**2+amp[...,5]**2)
        rate=pref*jnp.sum(cl2*left+cr2*right+cs2*scalar,axis=-1)
    else:
        amp=rs._amplitudes('NCp' if hit==2212 else 'NCn',resonance,lam,fields,jnp.sin(p['WeinbergAngle'])**2)
        left=w/m*(amp[...,1]**2+amp[...,3]**2);right=w/m*(amp[...,0]**2+amp[...,2]**2);scalar=m/w*qq/q2*(amp[...,4]**2+amp[...,5]**2)
        u=(2*energy-v+q)/(2*energy);vv=(2*energy-v-q)/(2*energy)
        rate=jnp.maximum(pref*((vv*vv*right+u*u*left if probe>0 else u*u*right+vv*vv*left)+2*u*vv*scalar),0.)
    same=(probe>0 and hit==2212) or (probe<0 and hit==2112)
    mult=3. if current=='CC' and rs.DELTA[resonance] and same else 1.
    mr,wr=c.masses[resonance],c.widths[resonance]
    line=res_em.line_shape(w,mr,wr,res_em.ORBITAL[resonance],c)
    rate*=mult*line/norm*p[f'RES-{current}-XSecScale']
    cap=mr+jnp.minimum(p[rs.WIDTH_KEYS[ir]],p[rs.WIDTH_KEYS[1]])*wr
    channel=not(current=='CC' and not rs.DELTA[resonance] and same)
    return jnp.where(channel&(w<=cap)&(w<p['Wcut']),rate,0.)


def _angular_boundary(p,c,energy,w,q2,*,current,probe,hit,resonance):
    """Exclude massive-current 0/0 endpoints, allowing roundoff-size ties.

    Native effective longitudinal currents divide by sqrt(abs(j0²-jz²)).
    A vanished helicity current at a physical angular endpoint is undefined;
    native floating arithmetic alternates between NaN and incidental finite
    values there. This profile qualifies only the open angular domain.
    """
    if current!='CC':return jnp.asarray(False)
    same=(probe>0 and hit==2212) or (probe<0 and hit==2112)
    if same and not rs.DELTA[resonance]:return jnp.asarray(False)
    m=c.proton_mass if hit==2212 else c.neutron_mass
    lo,hi,_=weak_q2_limits(energy,m,w,LEPTON_MASSES[abs(probe)],q2_min=0.)
    interior=(jnp.maximum(lo,c.q2_min)+hi)/2
    window=rs.support(c,energy,w,interior,current=current,probe=probe,hit=hit)
    ir=res_em.INDEX[resonance];cap=c.masses[resonance]+jnp.minimum(p[rs.WIDTH_KEYS[ir]],p[rs.WIDTH_KEYS[1]])*c.widths[resonance]
    near=lambda bound:jnp.abs(q2-bound)<=16*jnp.finfo(jnp.float64).eps*jnp.maximum(1.,jnp.maximum(jnp.abs(q2),jnp.abs(bound)))
    return window&(w<p['Wcut'])&(w<=cap)&(near(lo)|near(hi))


def density(parameters,energy,w,q2,*,current,probe,hit,resonance,counts,
            constants=rs.Constants(),profile=Profile(),charged_pion_mass=.13957018):
    """Free BSKLN density, GeV^-5, on the open physical angular domain.

    Exact angular endpoints and roundoff-size ties return NaN because native
    longitudinal currents are undefined there; Q²-floor endpoints inside that
    domain remain supported. No RS tau reduction table is applied.
    """
    rs._selectors(current,probe,hit,resonance);p=parameters;c=constants
    if set(p)!=set(parameter_keys(current,profile)):raise ValueError('Wrong active BSKLN XML controls')
    if len(counts)!=18 or any(type(n) is not int or n<3 or n%2!=1 for n in counts):raise ValueError('Invalid native normalization counts')
    energy,w,q2=map(jnp.asarray,(energy,w,q2));allowed=rs.support(c,energy,w,q2,current=current,probe=probe,hit=hit)
    norm=rs.normalization(p,c,resonance,counts[resonance]);valid=rs._valid(p,c,energy,w,q2)&jnp.isfinite(norm)&(norm>0)
    valid &= jnp.isfinite(charged_pion_mass)&(charged_pion_mass>0)
    if profile.axial_model=='SaritaSchwinger':valid &= p['RES-Mb']>0
    valid &= ~_angular_boundary(p,c,energy,w,q2,current=current,probe=probe,hit=hit,resonance=resonance)
    safe_e=jnp.where(allowed,energy,10.);safe_w=jnp.where(allowed,w,1.3);safe_q=jnp.where(allowed,q2,1.)
    value=raw(p,c,safe_e,safe_w,safe_q,current=current,probe=probe,hit=hit,resonance=resonance,norm=norm,profile=profile,charged_pion_mass=charged_pion_mass)
    return jnp.where(valid,jnp.where(allowed,value,0.),jnp.nan)


def integral(parameters,energy,*,current,probe,hit,resonance,counts,
             constants=rs.Constants(),profile=Profile(),charged_pion_mass=.13957018,
             w_lower=None,w_upper=None,
             w_order=32,q_order=48):
    """Pure free BSKLN total (GeV^-2), with live W bounds and log-Q² quadrature.

    The W measure is split at the pion-width branch point and resonance peak,
    with a sine mapping in each panel. User bounds restrict the native support.
    Orders are numerical choices requiring refinement for each declared domain.
    """
    rs._selectors(current,probe,hit,resonance);p=parameters;c=constants
    if set(p)!=set(parameter_keys(current,profile)):raise ValueError('Wrong active BSKLN XML controls')
    if len(counts)!=18 or any(type(n) is not int or n<3 or n%2!=1 for n in counts):raise ValueError('Invalid native normalization counts')
    if w_order<2 or q_order<2:raise ValueError('Quadrature orders must be >=2')
    m=c.proton_mass if hit==2212 else c.neutron_mass;ml=LEPTON_MASSES[abs(probe)] if current=='CC' else 0.
    energy=jnp.asarray(energy);s=m*m+2*m*energy;root=jnp.sqrt(jnp.where(s>0,s,1.))
    lower=c.neutron_mass+c.photon_test+c.small_number
    upper=root-ml-c.small_number
    # A Q² floor above the unconstrained maximum-W transfer trims the W
    # interval. Solve that boundary analytically, keeping its E dependence.
    safe_energy=jnp.where(energy>0,energy,1.)
    q_at_max_w=-ml*ml+2*m*safe_energy*ml/root
    min_lepton=(c.q2_min+ml*ml)/(4*safe_energy)+safe_energy*ml*ml/(c.q2_min+ml*ml)
    cut_w2=m*m+2*m*(safe_energy-min_lepton)-c.q2_min
    cut_w=jnp.where(cut_w2>0,jnp.sqrt(jnp.where(cut_w2>0,cut_w2,1.)),0.)
    upper=jnp.minimum(upper,jnp.where(c.q2_min>q_at_max_w,cut_w,upper))
    ir=res_em.INDEX[resonance];mr,wr=c.masses[resonance],c.widths[resonance]
    upper=jnp.minimum(upper,jnp.minimum(p['Wcut'],mr+jnp.minimum(p[rs.WIDTH_KEYS[ir]],p[rs.WIDTH_KEYS[1]])*wr))
    if w_lower is not None:lower=jnp.maximum(lower,w_lower)
    if w_upper is not None:upper=jnp.minimum(upper,w_upper)
    nonempty=upper>lower;upper=jnp.maximum(upper,lower)
    threshold=jnp.maximum(0.,(((c.proton_mass+c.neutron_mass)/2+c.photon_test+ml)**2-m*m)/(2*m))
    nonempty &= energy>threshold
    # Evaluate the inactive interior on a harmless coordinate without changing
    # any live endpoint or derivative in the supported integration domain.
    esafe=jnp.where(nonempty,energy,10.)
    edge1=jnp.clip((c.proton_mass+c.neutron_mass)/2+c.neutral_pion_mass,lower,upper)
    edge2=jnp.clip(mr,edge1,upper)
    edges=jnp.array([lower,edge1,edge2,upper]);width=edges[1:]-edges[:-1]
    xn,wn=np.polynomial.legendre.leggauss(w_order);qn,qw=np.polynomial.legendre.leggauss(q_order)
    t=jnp.asarray((xn+1)/2);weight=jnp.asarray(wn/2)
    u=(1-jnp.cos(jnp.pi*t))/2
    w=edges[:-1,None]+width[:,None]*u;wj=width[:,None]*jnp.pi*jnp.sin(jnp.pi*t)/2
    w=jnp.where(nonempty,w,1.3)
    low,high,allowed=weak_q2_limits(esafe,m,w,ml,q2_min=c.q2_min)
    low=jnp.where(allowed,low,1.);high=jnp.where(allowed,high,1.)
    logwidth=jnp.log(high/low);q=low[...,None]*jnp.exp(logwidth[...,None]*jnp.asarray((qn+1)/2))
    norm=rs.normalization(p,c,resonance,counts[resonance])
    # Empty panels and invalid Q² intervals carry zero measure. Evaluate their
    # massive-lepton contraction at a finite interior coordinate so inactive
    # 0*NaN terms cannot turn a physical zero or its derivative into NaN.
    active=nonempty&(width[:,None]>0)&allowed
    eval_e=jnp.where(active,esafe,10.)[...,None]
    eval_w=jnp.where(active,w,1.3)[...,None]
    eval_q=jnp.where(active[...,None],q,1.)
    values=raw(p,c,eval_e,eval_w,eval_q,current=current,probe=probe,hit=hit,resonance=resonance,norm=norm,profile=profile,charged_pion_mass=charged_pion_mass)
    result=jnp.sum(values*q*logwidth[...,None]*jnp.asarray(qw/2)*wj[...,None]*weight[None,:,None])
    valid=rs._valid(p,c,energy,jnp.asarray(1.2),jnp.asarray(.2))&jnp.isfinite(norm)&(norm>0)
    valid &= jnp.isfinite(charged_pion_mass)&(charged_pion_mass>0)
    if profile.axial_model=='SaritaSchwinger':valid &= p['RES-Mb']>0
    for bound in (w_lower,w_upper):
        if bound is not None:valid &= jnp.isfinite(bound)&(bound>0)
    if w_lower is not None and w_upper is not None:valid &= w_lower<=w_upper
    return jnp.where(valid,jnp.where(nonempty,result,0.),jnp.nan)
