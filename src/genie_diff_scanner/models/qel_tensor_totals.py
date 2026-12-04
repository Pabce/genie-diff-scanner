"""Developing deterministic QE tensor projection over the native MECXSec domain.

NSV-Q3Max constructs an outgoing-kinetic-energy/cosine rectangle; it is not a
sharp transfer cut. This preserves that domain and source QE threshold while
remaining separate from native VEGAS/MISER execution or cached total splines.
All raw numerical values and derivatives need independent qualification.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Status,Measure
from . import qel_susav2_general as susa,qel_crpa_hybrid as microscopic
from .qel_susav2_integrals import _ordered_edges

MEASURE=Measure((),'GeV^-2','per_nucleus',kind='integral',support_description='stationary QE projection over native MECXSec outgoing-lepton rectangle')

class Domain(NamedTuple):
    q0_upper:object
    cosine_lower:object
    threshold:object
    valid:object
    supported:object
    boundary:object


def domain(energy,final_mass,q3max,*,hit_mass,recoil_mass):
    """Stationary native QE threshold and exact MECXSec rectangle.

    Native QE Threshold omits incident mass squared even for EM. That literal
    source convention is retained; the incident mass still enters the tensor.
    At E==NSV-Q3Max the upper-energy branch has cosine lower bound zero.
    """
    e,ml,qm,mi,mr=map(jnp.asarray,(energy,final_mass,q3max,hit_mass,recoil_mass))
    valid=jnp.all(jnp.isfinite(jnp.asarray([e,ml,qm,mi,mr])))&(e>0)&(ml>=0)&(qm>0)&(mi>0)&(mr>0)
    e,ml,qm,mi,mr=[jnp.where(valid,x,f) for x,f in ((e,1.),(ml,.1),(qm,1.2),(mi,.94),(mr,.94))]
    threshold=jnp.maximum(0.,((mr+ml)**2-mi*mi)/(2*mi))
    truncated=e>=qm
    low=jnp.where(truncated,jnp.sqrt(ml*ml+(e-qm)**2),ml)
    radicand=1-(qm/e)**2
    # Outside the truncated branch the square root has no derivative role.
    cosine=jnp.where(truncated,jnp.sqrt(jnp.where(radicand>0,radicand,1.)), -1.)
    cosine=jnp.where(truncated&(radicand==0),0.,cosine)
    supported=valid&(e>threshold)&(e>low)
    return Domain(jnp.maximum(0.,e-low),cosine,threshold,valid,supported,(e==threshold)|(e==qm))


def integral(tensors,profile,parameters,energy,rule,*,incident_mass,final_mass,
             hit_mass,recoil_mass,alpha=1/137.03599976,fermi_constant=1.16639e-5):
    """Raw stationary per-nucleus total-domain projection, not a native sampler.

    ``parameters`` contains every selected point XML control plus NSV-Q3Max.
    A config1 Profile takes one Tensor; a microscopic Profile takes its Tensors
    bank. Inputs, all selected assets and rule validity precede threshold zeros.
    """
    if isinstance(profile,susa.Profile):
        point=susa;is_susa=True;assets=[tensors]
    elif isinstance(profile,microscopic.Profile):
        point=microscopic;is_susa=False;assets=list(tensors[:3]) if profile.needs_microscopic else []
        if profile.needs_blend:assets.append(tensors.blend)
    else:raise TypeError('Explicit named QE tensor profile required')
    if 'NSV-Q3Max' not in parameters:raise ValueError('Live selected MECXSec NSV-Q3Max required')
    p={k:v for k,v in parameters.items() if k!='NSV-Q3Max'}
    if set(p)!=point.parameter_keys(profile,p):raise ValueError('Exactly selected point XML controls and NSV-Q3Max required')
    nodes,weights=map(jnp.asarray,rule)
    if nodes.ndim!=1 or nodes.size==0 or weights.shape!=nodes.shape:raise ValueError('Nonempty matching interior scalar rule required')
    e,mi,mf=map(jnp.asarray,(energy,incident_mass,final_mass));d=domain(e,mf,parameters['NSV-Q3Max'],hit_mass=hit_mass,recoil_mass=recoil_mass)
    valid=d.valid&jnp.all(jnp.stack([jnp.all(jnp.isfinite(jnp.asarray(x))) for x in jax.tree_util.tree_leaves((p,mi,alpha,fermi_constant,nodes,weights))]))
    valid&=(mi>=0)&(e>mi)&(alpha>0)&(fermi_constant>0)&jnp.all((nodes>0)&(nodes<1))&jnp.all(weights>0)
    cut=p['EM-Q2-min'] if is_susa and profile.em else 1e-4
    valid&=cut>0
    for k,v in p.items():
        if k.startswith('FermiMomentumTable::'):valid&=v>0
    regular=jnp.asarray(True)
    if not is_susa and profile.hybrid:regular=jnp.asarray(p['q0-Blend-Start']!=p['q0-Blend-End'] if profile.blend_mode==1 else p['q-Blend-del']!=0)
    if any(t is None for t in assets):return susa._prediction(jnp.nan,jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~regular,Status.UNSUPPORTED,Status.MISSING_ASSET)))
    valid&=jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for t in assets for x in t]))
    valid&=jnp.all(jnp.stack([jnp.all(jnp.diff(x)>0) for t in assets for x in (t.q0,t.q3)]))
    shift=point.energy_shift(profile,p)
    def calculate(_):
        ki=jnp.sqrt(e*e-mi*mi)
        lower=jnp.maximum(0.,shift+tensors.q0[0]) if is_susa else jnp.asarray(0.)
        upper=jnp.maximum(lower,jnp.minimum(d.q0_upper,shift+tensors.q0[-1])) if is_susa else d.q0_upper
        q0knots=jnp.concatenate([t.q0+shift for t in assets]);q3knots=jnp.concatenate([t.q3 for t in assets])
        sq=lambda x:jnp.where(x>0,jnp.sqrt(jnp.where(x>0,x,1.)),0.)
        physical=jnp.asarray([.060,.150]) if not is_susa and profile.needs_microscopic else jnp.empty((0,))
        if not is_susa and profile.hybrid and profile.blend_mode==1:physical=jnp.concatenate((physical,jnp.asarray([p['q0-Blend-Start'],p['q0-Blend-End']])))
        # Every grid/rectangle crossing is an extra panel only; density and
        # direct support comparisons independently define the physical domain.
        def angular_roots(momentum,radii,cosine):
            disc=radii*radii-momentum*momentum*(1-cosine*cosine)
            k=momentum*cosine+sq(disc)[:,None]*jnp.asarray([-1.,1.])
            roots=e-sq(k*k+mf*mf)
            return jnp.where((disc[:,None]>=0)&(k>=0),roots,lower).ravel()
        angular=jnp.concatenate([angular_roots(momentum,q3knots,c) for momentum in (e,ki) for c in (jnp.asarray(1.),d.cosine_lower)])
        tensor_disc=q3knots*q3knots+(1-ki/e)*mf*mf-ki/e*cut
        tensor_cut=e-ki+sq(tensor_disc)[:,None]*jnp.asarray([-1.,1.]);tensor_cut=jnp.where(tensor_disc[:,None]>=0,tensor_cut,lower)
        guard_cut=jnp.where(q3knots*q3knots>=cut,sq(q3knots*q3knots-cut),lower)
        delta=(cut+mf*mf)/(2*e);forward=e-(mf*mf+delta*delta)/(2*delta)
        # Q² cut crossing with the rectangle angular edge solves a quadratic
        # in outgoing total lepton energy. Both roots are harmless partitions.
        aa=e*e*(1-d.cosine_lower*d.cosine_lower);dd=cut+mf*mf;disc=e*e*d.cosine_lower*d.cosine_lower*(dd*dd-4*aa*mf*mf)
        den=jnp.where(aa>0,2*aa,1.);el=(e*dd+jnp.asarray([-1.,1.])*sq(disc))/den
        cut_angle=jnp.where((aa>0)&(disc>=0),e-el,forward)
        candidates=jnp.concatenate((q0knots,angular,tensor_cut.ravel(),guard_cut,jnp.asarray([forward]),cut_angle))
        edges=_ordered_edges(jnp.concatenate((jnp.asarray([lower,upper]),jnp.clip(physical,lower,upper),jnp.clip(candidates,lower,upper))))
        def at_q0(q0):
            kinetic=e-q0-mf;kf=jnp.sqrt(kinetic*kinetic+2*mf*kinetic)
            lo=jnp.maximum(jnp.abs(e-kf),jnp.sqrt(q0*q0+cut))
            hi=jnp.sqrt(jnp.maximum(0.,e*e+kf*kf-2*e*kf*d.cosine_lower))
            if is_susa:lo=jnp.maximum(lo,tensors.q3[0]);hi=jnp.minimum(hi,tensors.q3[-1])
            def nonempty(_):
                transformed=e/ki*q3knots*q3knots+e*e+kf*kf-e/ki*(ki*ki+kf*kf)
                knots=jnp.where(transformed>0,sq(transformed),lo)
                inner=_ordered_edges(jnp.concatenate((jnp.asarray([lo,hi]),jnp.clip(knots,lo,hi))))
                widths=jnp.diff(inner);q=inner[:-1,None]+widths[:,None]*nodes;q=jnp.where(widths[:,None]>0,q,(lo+hi)/2)
                def density(q3):
                    # These nodes were constructed inside the analytic rectangle.
                    # Recover its angle without rejecting endpoint roundoff.
                    forward_q3=jnp.abs(e-kf)
                    cosine=1-(q3-forward_q3)*(q3+forward_q3)/(2*e*kf)
                    cosine=jnp.clip(cosine,d.cosine_lower,1.)
                    return point.differential(tensors,profile,p,e,kinetic,cosine,incident_mass=mi,final_mass=mf,alpha=alpha,fermi_constant=fermi_constant).total*q3/(e*kf)
                values=jax.vmap(density)(q.ravel()).reshape(q.shape)
                return jnp.einsum('i,j,ij->',widths,weights,values)
            return jax.lax.cond(hi>lo,nonempty,lambda _:jnp.asarray(0.),None)
        def panel(pair):
            a,b=pair
            return jax.lax.cond(b>a,lambda _:(b-a)*jnp.dot(weights,jax.vmap(at_q0)(a+(b-a)*nodes)),lambda _:jnp.asarray(0.),None)
        return jnp.sum(jax.lax.map(jax.checkpoint(panel),jnp.stack((edges[:-1],edges[1:]),axis=-1)))
    value=jax.lax.cond(valid&regular&d.supported,calculate,lambda _:jnp.asarray(0.),None)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~regular,Status.UNSUPPORTED,jnp.where(~jnp.isfinite(value),Status.UNQUALIFIED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK))))
    # Numerical and geometric derivative acceptance is deliberately external.
    return susa._prediction(jnp.where(status<=1,value,jnp.nan),status)
