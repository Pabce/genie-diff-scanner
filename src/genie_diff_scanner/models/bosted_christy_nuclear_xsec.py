"""Developing per-nucleus Bosted-Christy WQ2 density; unqualified.

Literal A=2 and A>2 branches in GENIE b230cbdd BostedChristyEMPXSec::XSec,
Igor Kakorin / GENIE, Christy--Bosted fits. Histogram tables and all XML
coefficients/maps are explicit inputs. No nuclear momentum fold is added.
"""
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Status
from . import bosted_christy as response,bosted_christy_xsec as free,bosted_christy_nuclear as nucleus

MAP_PREFIXES=('BostedChristy-FermiMomentum@Pdg=','BostedChristy-SeparationE@Pdg=','BostedChristy-p18@Pdg=')
FIXED_KEYS=free.PARAMETER_KEYS|frozenset(response.PREFIX+k for k in (*nucleus.NUCLEAR_SCALARS,*nucleus.NUCLEAR_VECTORS))


def raw(parameters,energy,w,q2,*,mass_number,charge,use_mec,constants,tables):
    """Unchecked d²sigma/dW dQ², GeV^-5 per nucleus, literal mass conventions."""
    if type(mass_number) is not int or mass_number<2 or type(charge) is not int or not 0<=charge<=mass_number:raise ValueError('Static nuclear A>=2 and0<=Z<=A required')
    if type(use_mec) is not bool:raise TypeError('Static native UseMEC selector required')
    e,w,q=jnp.broadcast_arrays(jnp.asarray(energy),jnp.asarray(w),jnp.asarray(q2));p=lambda k:jnp.asarray(parameters[response.PREFIX+k]);c=constants
    mn=p('PM');nu=(w*w-mn*mn+q)/(2*mn);x=q/(2*mn*nu)
    if mass_number==2:
        proton=nucleus.smear_d(parameters,q,w,constants=c.response,tables=tables,alpha=c.alpha,is_deuterium=False,use_mec=use_mec)
        deuterium=nucleus.smear_d(parameters,q,w,constants=c.response,tables=tables,alpha=c.alpha,is_deuterium=True,use_mec=use_mec)
        w1=2*deuterium.f1/mn;ratio=proton.ratio
    else:
        kf=nucleus.selected_map(parameters,MAP_PREFIXES[0],mass_number,positive_clip=True)
        removal=nucleus.selected_map(parameters,MAP_PREFIXES[1],mass_number,positive_clip=True)
        smeared=nucleus.smear_a(parameters,q,w,.5*kf,removal,constants=c.response,tables=tables,alpha=c.alpha)
        ratio=jnp.where(smeared.sigma_t>0,smeared.sigma_l/jnp.where(smeared.sigma_t>0,smeared.sigma_t,1.),0.)
        w1=(2*charge*smeared.f1d+(mass_number-2*charge)*(2*smeared.f1d-smeared.f1p))/mn
        a=p('Afit');w1 *= a[0]+x*(a[1]+x*(a[2]+x*(a[3]+x*(a[4]+x*a[5]))))
        factor=(a[6]+(a[7]*w+a[8]*w*w)/(a[9]+a[10]*q))**2
        w1 *= jnp.where(w>0,factor,1.)
        w1 += nucleus.mec2009(parameters,mass_number,q,w)
        ratio *= jnp.where(w*w>0,a[11]+a[12]*mass_number,1.)
    w1 *= nucleus.emc(parameters,x,mass_number)
    ep=e-nu;sin2=q/(4*e*ep);cos2=1-sin2;w2=w1*(1+ratio)/(1+nu*nu/q)
    lab=4*ep*ep*c.alpha*c.alpha/(q*q)*(2*w1*sin2+w2*cos2)
    value=lab*w*jnp.pi/(e*ep*mn)
    return value,w1,ratio,ep


def density(parameters,energy,w,q2,*,mass_number,charge,probe,use_mec,constants,tables):
    """Raw named-Fit nuclear density with only native configured W/Q² cuts.

    No ordinary gradient or quadrature status is granted by this wrapper.
    Native zero denominators are not cancelled to create finite extensions.
    The source's per-nucleus composition is included once, with no extra hit
    count. Nuclear A=2 uses its own20/200-node branch; A>2 uses99 nodes.
    """
    if probe not in (11,-11,13,-13,15,-15):raise NotImplementedError('Explicit charged-lepton nuclear electromagnetic profile required')
    if not FIXED_KEYS.issubset(parameters) or any(k not in FIXED_KEYS and not k.startswith(MAP_PREFIXES) for k in parameters):raise ValueError('All fixed nuclear XML coordinates and explicit recognized A-maps required')
    if any(jnp.shape(parameters[response.PREFIX+k])!=(n,) for k,n in nucleus.NUCLEAR_VECTORS.items()):raise ValueError('Native nuclear vector dimensions required')
    e,w,q=jnp.broadcast_arrays(jnp.asarray(energy),jnp.asarray(w),jnp.asarray(q2));p=lambda k:jnp.asarray(parameters[response.PREFIX+k]);c=constants
    free_parameters={k:parameters[k] for k in free.PARAMETER_KEYS}
    preflight=free.density(free_parameters,e,w,q,target_z=1,probe=probe,constants=c)
    valid=(preflight.value_status!=Status.INVALID_INPUT)&jnp.all(jnp.stack([jnp.all(jnp.isfinite(v)) for v in parameters.values()]))&(p('AM')>0)&(p('MD')>0)
    expected_shapes=(99,99,20,20,20,200,200)
    if len(tables)!=len(expected_shapes) or any(jnp.shape(v)!=(n,) for v,n in zip(tables,expected_shapes)):raise ValueError('Explicit native99/20/200-node tables required')
    valid &= jnp.all(jnp.stack([jnp.all(jnp.isfinite(v)) for v in tables]))
    supported=valid&(w>=p('Wmin'))&(w<=p('Wmax'))&(q>=p('Q2min'))&(q<=p('Q2max'))
    mapped=supported&(w>0)&(q>0)
    value,w1,ratio,ep=raw(parameters,jnp.where(mapped,e,10.),jnp.where(mapped,w,1.3),jnp.where(mapped,q,.7),mass_number=mass_number,charge=charge,use_mec=use_mec,constants=c,tables=tables)
    defined=mapped&(ep!=0)&jnp.isfinite(value)&jnp.isfinite(w1)&jnp.isfinite(ratio)
    value=jnp.where(supported,jnp.where(defined,value,jnp.nan),0.)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~jnp.isfinite(value)|(value<0),Status.UNQUALIFIED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    return free.Result(jnp.where(valid,value,jnp.nan),status,jnp.where(status>1,status,Status.UNQUALIFIED),jnp.nan)


def native_total(*args,**kwargs):
    raise NotImplementedError('Pinned native Integral dereferences an uninitialized integrator; no nuclear total profile is qualified')
