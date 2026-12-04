"""Free Rein-Sehgal weak resonance equations, with exact native conventions.

GENIE b230cbdd ReinSehgalRESPXSec, BaryonResUtils and BWFunc; authorship belongs
to the GENIE Collaboration. Pure JAX, natural units: d²sigma/dW dQ² is GeV^-5.
Qualification is profile-specific; the helicity dependency receipt alone does
not qualify this cross-section layer.
"""
from typing import NamedTuple
import math
import jax.numpy as jnp
import numpy as np
from . import res_weak_helicity as helicity,res_em
from .free_weak import weak_q2_limits,LEPTON_MASSES
from genie_diff_scanner.numerics.cubic import not_a_knot,evaluate

DELTA=(True,False,False,False,False,False,True,True,False,True,False,False,True,True,True,True,False,False)
WIDTH_KEYS=('MaxNWidthForN0Res','MaxNWidthForGNRes','MaxNWidthForN2Res')


class Constants(NamedTuple):
    fermi_constant: float=1.16639e-5
    proton_mass: float=.938272081
    neutron_mass: float=.939565413
    neutral_pion_mass: float=.1349766
    photon_test: float=1e-6
    small_number: float=1e-6
    q2_min: float=1e-4
    masses: tuple=res_em.Parameters().masses
    widths: tuple=res_em.Parameters().widths


def parameter_keys(current):
    common=('RES-Zeta','RES-Omega','RES-Ma','RES-Mv','Wcut')+WIDTH_KEYS
    if current=='CC':return common+('RES-CC-XSecScale','CKM-Vud')
    if current=='NC':return common+('RES-NC-XSecScale','WeinbergAngle')
    raise ValueError('Weak resonance current must be CC or NC')


def normalization_counts(parameters,constants=Constants()):
    """Host preparation of native Simpson grid topology, not model values.

    Counts are discrete and held only inside their native rounding cells. All
    nodes, endpoints and normalization values are recomputed inside AD. Crossing
    a count cell requires recompilation with the returned counts; exact count
    transitions have no ordinary two-sided derivative.
    """
    return tuple(1000*math.floor((m+float(parameters[WIDTH_KEYS[index]])*w-.001)/w+.5)+1
                 for m,w,index in zip(constants.masses,constants.widths,res_em.INDEX))


def normalization(parameters,constants,resonance,count):
    m=constants.masses[resonance];width=constants.widths[resonance];index=res_em.INDEX[resonance]
    high=m+parameters[WIDTH_KEYS[index]]*width
    expected=1000*jnp.floor((high-.001)/width+.5)+1
    i=jnp.arange(count);x=.001+(high-.001)*i/(count-1)
    weights=jnp.where((i==0)|(i==count-1),1.,jnp.where(i%2,4.,2.))
    value=(high-.001)/(3*(count-1))*jnp.sum(weights*res_em.line_shape(x,m,width,res_em.ORBITAL[resonance],constants))
    return jnp.where((expected==count)&(high>.001),value,jnp.nan)


def radiative_delta_line_shape(w,m,width,c):
    """Native BWLGamma: 0.994 pion +0.006 radiative widths, for every Delta.

    Its pion exponent is always three; the orbital label is ignored natively.
    BWNorm nevertheless uses ordinary BWL, a separate preserved convention.
    """
    mn=(c.proton_mass+c.neutron_mass)/2;above=w>mn+c.neutral_pion_mass
    a=(w*w-(mn+c.neutral_pion_mass)**2)*(w*w-(mn-c.neutral_pion_mass)**2)
    pion=jnp.where(above,jnp.sqrt(jnp.where(above,a,1.))/(2*w),0.)
    pion0=jnp.sqrt((m*m-(mn+c.neutral_pion_mass)**2)*(m*m-(mn-c.neutral_pion_mass)**2))/(2*m)
    photon=(w*w-mn*mn)/(2*w);photon0=(m*m-mn*mn)/(2*m)
    rad=(photon/photon0)**3*((1+photon0**2/.706)/(1+photon**2/.706))**4
    gamma=width*(.994*(pion/pion0)**3+.006*rad)
    value=gamma/(2*jnp.pi*((w-m)**2+gamma*gamma/4))
    return jnp.where(w>=mn,value,0.)


def tau_reduction(energy,table):
    """Native Spline's zero-neighbor rule and RS E>=last-knot return to one.

    Table is an explicit fixed (energies,factors) asset supplied by the caller.
    This includes native's asymmetric single-zero-neighbor interpolation.
    """
    x,y=map(jnp.asarray,table)
    if x.ndim!=1 or y.shape!=x.shape or x.size<4:raise ValueError('Tau reduction table must have >=4 matching knots')
    i=jnp.clip(jnp.searchsorted(x,energy,side='left')-1,0,x.size-2)
    fraction=(energy-x[i])/(x[i+1]-x[i])
    zero=(y[i]==0)|(y[i+1]==0)
    linear=jnp.where(y[i]==0,y[i+1],y[i])*fraction
    value=jnp.where(zero,linear,evaluate(not_a_knot(x,y),energy))
    value=jnp.where(energy>=x[-1],1.,jnp.where(energy>=x[0],value,0.))
    valid=jnp.all(jnp.isfinite(x))&jnp.all(jnp.isfinite(y))&jnp.all(jnp.diff(x)>0)
    return jnp.where(valid,value,jnp.nan)


def _selectors(current,probe,hit,resonance):
    if current not in ('CC','NC') or abs(probe) not in LEPTON_MASSES or hit not in (2212,2112):raise ValueError('Unsupported weak free process')
    if type(resonance) is not int or not 0<=resonance<18:raise ValueError('Invalid static resonance index')


def support(c,energy,w,q2,*,current,probe,hit):
    m=c.proton_mass if hit==2212 else c.neutron_mass;ml=LEPTON_MASSES[abs(probe)] if current=='CC' else 0.
    low,high,allowed=weak_q2_limits(energy,m,w,ml,q2_min=c.q2_min)
    s=m*m+2*m*energy;root=jnp.sqrt(jnp.where(s>0,s,1.))
    wmin=c.neutron_mass+c.photon_test+c.small_number;wmax=root-ml-c.small_number
    threshold=jnp.maximum(0.,(((c.proton_mass+c.neutron_mass)/2+c.photon_test+ml)**2-m*m)/(2*m))
    return allowed&(energy>threshold)&(w>=wmin)&(w<=wmax)&(q2>=low)&(q2<=high)


def _amplitudes(current,resonance,lam,fields,xi):
    records=[r for r in helicity.COEFFICIENTS[current] if r[0]==resonance]
    if not records:return jnp.zeros(fields.shape[:-1]+(6,),dtype=fields.dtype)
    _,a,f,l,x,c=zip(*records);a,f,l,x=map(jnp.array,(a,f,l,x))
    terms=fields[...,f]*lam[...,None]**l*xi**x*jnp.array(c)
    return jnp.zeros(terms.shape[:-1]+(6,),dtype=terms.dtype).at[...,a].add(terms)


def _raw(p,c,energy,w,q2,*,current,probe,hit,resonance,norm,tau_table):
    m=c.proton_mass if hit==2212 else c.neutron_mass;ir=res_em.INDEX[resonance]
    v=(w*w-m*m+q2)/(2*m);qq=v*v+q2;q=jnp.sqrt(qq)
    u=(2*energy-v+q)/(2*energy);vv=(2*energy-v-q)/(2*energy)
    go=(1+q2/(4*m*m))**(.5-ir);gv=go/(1+q2/p['RES-Mv']**2)**2;ga=go/(1+q2/p['RES-Ma']**2)**2
    d=(w+m)**2+q2;root=jnp.sqrt(2/jnp.asarray(p['RES-Omega']));mq=m*q/w;lam=root*mq;zeta=p['RES-Zeta'];nomg=ir*p['RES-Omega']
    tv=gv/(3*w*root);rv=jnp.sqrt(2.)*mq*(w+m)*gv/d;s=q2/qq*(3*w*m-q2-m*m)*gv/(6*m*m)
    ta=2/3*zeta/root*mq*ga/d;ra=jnp.sqrt(2.)/6*zeta*ga/w*(w+m+2*nomg*w/d)
    b=zeta/(3*w*root)*(1+(w*w-m*m-q2)/d)*ga
    cc=zeta/(6*q)*(w*w-m*m+nomg*(w*w-m*m-q2)/d)*ga/m
    fields=jnp.stack((-(rv-ra),-(rv+ra),-(tv-ta),-(tv+ta),s,b,cc,rv,tv),axis=-1)
    name='CC' if current=='CC' else 'NCp' if hit==2212 else 'NCn';xi=0. if current=='CC' else jnp.sin(p['WeinbergAngle'])**2
    ampl=_amplitudes(name,resonance,lam,fields,xi)
    left=w/m*(ampl[...,1]**2+ampl[...,3]**2);right=w/m*(ampl[...,0]**2+ampl[...,2]**2)
    scalar=m/w*qq/q2*(ampl[...,4]**2+ampl[...,5]**2)
    coupling=c.fermi_constant**2*(p['CKM-Vud']**2 if current=='CC' else 1.)
    rate=coupling/(8*jnp.pi)*q2/qq*w/m*((vv*vv*right+u*u*left if probe>0 else u*u*right+vv*vv*left)+2*u*vv*scalar)
    same=(probe>0 and hit==2212) or (probe<0 and hit==2112)
    multiplicity=3. if current=='CC' and DELTA[resonance] and same else 1.
    rate=jnp.maximum(rate,0.)*multiplicity
    mr,wr=c.masses[resonance],c.widths[resonance]
    line=radiative_delta_line_shape(w,mr,wr,c) if DELTA[resonance] else res_em.line_shape(w,mr,wr,res_em.ORBITAL[resonance],c)
    reduction=tau_reduction(energy,tau_table) if current=='CC' and abs(probe)==16 else 1.
    rate*=line/norm*reduction*p[f'RES-{current}-XSecScale']
    cap=mr+jnp.minimum(p[WIDTH_KEYS[ir]],p[WIDTH_KEYS[1]])*wr
    channel=not(current=='CC' and not DELTA[resonance] and same)
    return jnp.where(channel&(w<=cap)&(w<p['Wcut']),rate,0.)


def _valid(p,c,energy,w,q2):
    valid=jnp.isfinite(energy)&jnp.isfinite(w)&jnp.isfinite(q2)&(energy>0)&(w>0)&(q2>=0)
    for value in (*p.values(),*c[:7],*c.masses,*c.widths):valid &= jnp.isfinite(value)
    valid &= jnp.all(jnp.asarray(c[:7])>0)&jnp.all(jnp.asarray(c.widths)>0)&jnp.all(jnp.asarray(c.masses)>0)
    for key in ('RES-Omega','RES-Ma','RES-Mv','Wcut',*WIDTH_KEYS):valid &= p[key]>0
    return valid


def density(parameters,energy,w,q2,*,current,probe,hit,resonance,counts,
            constants=Constants(),tau_table=None):
    """Single-resonance free RS d²sigma/(dW dQ²), GeV^-5.

    Counts are from normalization_counts; mismatch is invalid, including below
    threshold. For CC tau beams the exact explicit native reduction table is
    required. A nuclear target or inferred nuclear multiplicity is not accepted.
    """
    _selectors(current,probe,hit,resonance);p=parameters;c=constants
    if set(p)!=set(parameter_keys(current)):raise ValueError('Wrong active weak RS XML parameter set')
    if current=='CC' and abs(probe)==16 and tau_table is None:raise ValueError('Native RS tau profile requires an explicit reduction table')
    if len(counts)!=18 or any(type(n) is not int or n<3 or n%2!=1 for n in counts):raise ValueError('Invalid native normalization counts')
    energy,w,q2=map(jnp.asarray,(energy,w,q2));allowed=support(c,energy,w,q2,current=current,probe=probe,hit=hit)
    norm=normalization(p,c,resonance,counts[resonance]);valid=_valid(p,c,energy,w,q2)&jnp.isfinite(norm)&(norm>0)
    if current=='CC' and abs(probe)==16:valid &= jnp.isfinite(tau_reduction(5.,tau_table))
    safe_e=jnp.where(allowed,energy,5.);safe_w=jnp.where(allowed,w,1.2);safe_q=jnp.where(allowed,q2,.2)
    value=_raw(p,c,safe_e,safe_w,safe_q,current=current,probe=probe,hit=hit,resonance=resonance,norm=norm,tau_table=tau_table)
    return jnp.where(valid,jnp.where(allowed,value,0.),jnp.nan)


def integral(parameters,energy,*,current,probe,hit,resonance,counts,
             constants=Constants(),tau_table=None,w_lower=None,w_upper=None,
             w_order=32,q_order=48):
    """Pure free RS total (GeV^-2), with live W bounds and log-Q² quadrature.

    The W measure is split at the pion-width branch point and resonance peak,
    with a sine mapping in each panel. User bounds restrict the native support.
    Orders are numerical choices requiring refinement for each declared domain.
    """
    _selectors(current,probe,hit,resonance);p=parameters;c=constants
    if set(p)!=set(parameter_keys(current)):raise ValueError('Wrong active weak RS XML parameter set')
    if current=='CC' and abs(probe)==16 and tau_table is None:raise ValueError('Native RS tau profile requires an explicit reduction table')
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
    upper=jnp.minimum(upper,jnp.minimum(p['Wcut'],mr+jnp.minimum(p[WIDTH_KEYS[ir]],p[WIDTH_KEYS[1]])*wr))
    if w_lower is not None:lower=jnp.maximum(lower,w_lower)
    if w_upper is not None:upper=jnp.minimum(upper,w_upper)
    nonempty=upper>lower;upper=jnp.maximum(upper,lower)
    threshold=jnp.maximum(0.,(((c.proton_mass+c.neutron_mass)/2+c.photon_test+ml)**2-m*m)/(2*m))
    nonempty &= energy>threshold
    # Evaluate the inactive interior on a harmless coordinate without changing
    # any live endpoint or derivative in the supported integration domain.
    esafe=jnp.where(nonempty,energy,5.)
    edge1=jnp.clip((c.proton_mass+c.neutron_mass)/2+c.neutral_pion_mass,lower,upper)
    edge2=jnp.clip(mr,edge1,upper)
    edges=jnp.array([lower,edge1,edge2,upper]);width=edges[1:]-edges[:-1]
    xn,wn=np.polynomial.legendre.leggauss(w_order);qn,qw=np.polynomial.legendre.leggauss(q_order)
    t=jnp.asarray((xn+1)/2);weight=jnp.asarray(wn/2)
    u=(1-jnp.cos(jnp.pi*t))/2
    w=edges[:-1,None]+width[:,None]*u;wj=width[:,None]*jnp.pi*jnp.sin(jnp.pi*t)/2
    w=jnp.where(nonempty,w,1.2)
    low,high,allowed=weak_q2_limits(esafe,m,w,ml,q2_min=c.q2_min)
    low=jnp.where(allowed,low,1.);high=jnp.where(allowed,high,1.)
    logwidth=jnp.log(high/low);q=low[...,None]*jnp.exp(logwidth[...,None]*jnp.asarray((qn+1)/2))
    norm=normalization(p,c,resonance,counts[resonance])
    values=_raw(p,c,esafe,w[...,None],q,current=current,probe=probe,hit=hit,resonance=resonance,norm=norm,tau_table=tau_table)
    result=jnp.sum(values*q*logwidth[...,None]*jnp.asarray(qw/2)*wj[...,None]*weight[None,:,None])
    valid=_valid(p,c,energy,jnp.asarray(1.2),jnp.asarray(.2))&jnp.isfinite(norm)&(norm>0)
    if current=='CC' and abs(probe)==16:valid &= jnp.isfinite(tau_reduction(5.,tau_table))
    for bound in (w_lower,w_upper):
        if bound is not None:valid &= jnp.isfinite(bound)&(bound>0)
    if w_lower is not None and w_upper is not None:valid &= w_lower<=w_upper
    return jnp.where(valid,jnp.where(nonempty,result,0.),jnp.nan)
