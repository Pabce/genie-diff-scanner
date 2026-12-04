"""Deterministic inclusive SuSAv2 MEC EM projection over the native MECXSec domain.

NSV-Q3Max constructs an outgoing-kinetic-energy/cosine rectangle; it is not a
sharp transfer cut. This preserves that domain and source hit-unset MEC threshold while
remaining separate from native VEGAS/MISER execution or cached total splines.
All raw numerical values and derivatives need independent qualification.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Status,Measure
from . import mec_general as point
from .qel_susav2_integrals import _ordered_edges

MEASURE=Measure((),'GeV^-2','per_nucleus',kind='integral',support_description='inclusive hit-unset MEC projection over native MECXSec outgoing-lepton rectangle')

class Domain(NamedTuple):
    q0_upper:object
    cosine_lower:object
    threshold:object
    valid:object
    supported:object
    boundary:object


def domain(energy,final_mass,q3max):
    """Hit-unset native MEC threshold and literal MECXSec rectangle.

    G21 EM-Default produces one inclusive interaction with no hit cluster.
    NSV-Q3Max changes the outgoing rectangle; it is not a transfer veto.
    """
    e,ml,qm=map(jnp.asarray,(energy,final_mass,q3max))
    valid=jnp.all(jnp.isfinite(jnp.asarray([e,ml,qm])))&(e>0)&(ml>=0)&(qm>0)
    e,ml,qm=[jnp.where(valid,x,f) for x,f in ((e,1.),(ml,.1),(qm,1.2))]
    truncated=e>=qm
    low=jnp.where(truncated,jnp.sqrt(ml*ml+(e-qm)**2),ml)
    radicand=1-(qm/e)**2
    cosine=jnp.where(truncated,jnp.sqrt(jnp.where(radicand>0,radicand,1.)),-1.)
    cosine=jnp.where(truncated&(radicand==0),0.,cosine)
    return Domain(jnp.maximum(0.,e-low),cosine,ml,valid,valid&(e>ml)&(e>low),(e==ml)|(e==qm))


def integral(tensor,profile,parameters,energy,rule,*,incident_mass,final_mass,
             alpha=1/137.03599976,fermi_constant=1.16639e-5):
    """Raw per-nucleus full-domain integral, explicitly unqualified gradients.

    Baseline EM only; optional QvalueShifter and MECScaleVsW remain separate.
    The inclusive tensor is evaluated once, with no pair or species factor.
    """
    if not isinstance(profile,point.Profile) or not profile.em:
        raise NotImplementedError('Explicit SuSAv2 MEC electron profile required')
    if profile.qvalue_shifter or profile.scale_vs_w:
        raise NotImplementedError('Optional MEC shifter/W-map domains need separate qualification')
    assets=[tensor]
    if 'NSV-Q3Max' not in parameters:raise ValueError('Live selected MECXSec NSV-Q3Max required')
    p={k:v for k,v in parameters.items() if k!='NSV-Q3Max'}
    if set(p)!=point.parameter_keys(profile,p):raise ValueError('Exactly selected point XML controls and NSV-Q3Max required')
    nodes,weights=map(jnp.asarray,rule)
    if nodes.ndim!=1 or nodes.size==0 or weights.shape!=nodes.shape:raise ValueError('Nonempty matching interior scalar rule required')
    e,mi,mf=map(jnp.asarray,(energy,incident_mass,final_mass));d=domain(e,mf,parameters['NSV-Q3Max'])
    valid=d.valid&jnp.all(jnp.stack([jnp.all(jnp.isfinite(jnp.asarray(x))) for x in jax.tree_util.tree_leaves((p,mi,alpha,fermi_constant,nodes,weights))]))
    valid&=(mi>=0)&(e>mi)&(alpha>0)&(fermi_constant>0)&jnp.all((nodes>0)&(nodes<1))&jnp.all(weights>0)
    cut=p['EM-Q2-min']
    valid &= p[profile.scale_key]>=0
    valid&=cut>0
    for k,v in p.items():
        if k.startswith('FermiMomentumTable::'):valid&=v>0
    if tensor is None:
        failure=jnp.where(~valid,Status.INVALID_INPUT,Status.MISSING_ASSET)
        return point._prediction(jnp.nan,failure,failure)
    valid&=jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for t in assets for x in t]))
    valid&=jnp.all(jnp.stack([jnp.all(jnp.diff(x)>0) for t in assets for x in (t.q0,t.q3)]))
    shift=point.energy_shift(profile,p)
    def calculate(_):
        ki=jnp.sqrt(e*e-mi*mi)
        lower=jnp.maximum(0.,shift+tensor.q0[0])
        upper=jnp.maximum(lower,jnp.minimum(d.q0_upper,shift+tensor.q0[-1]))
        q0knots=jnp.concatenate([t.q0+shift for t in assets]);q3knots=jnp.concatenate([t.q3 for t in assets])
        sq=lambda x:jnp.where(x>0,jnp.sqrt(jnp.where(x>0,x,1.)),0.)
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
        edges=_ordered_edges(jnp.concatenate((jnp.asarray([lower,upper]),jnp.clip(candidates,lower,upper))))
        def at_q0(q0):
            kinetic=e-q0-mf;kf=jnp.sqrt(kinetic*kinetic+2*mf*kinetic)
            lo=jnp.maximum(jnp.abs(e-kf),jnp.sqrt(q0*q0+cut))
            hi=jnp.sqrt(jnp.maximum(0.,e*e+kf*kf-2*e*kf*d.cosine_lower))
            lo=jnp.maximum(lo,tensor.q3[0]);hi=jnp.minimum(hi,tensor.q3[-1])
            def nonempty(_):
                transformed=e/ki*q3knots*q3knots+e*e+kf*kf-e/ki*(ki*ki+kf*kf)
                knots=jnp.where(transformed>0,sq(transformed),lo)
                inner=_ordered_edges(jnp.concatenate((jnp.asarray([lo,hi]),jnp.clip(knots,lo,hi))))
                widths=jnp.diff(inner);q=inner[:-1,None]+widths[:,None]*nodes;q=jnp.where(widths[:,None]>0,q,(lo+hi)/2)
                def density(q3):
                    cosine=(e*e+kf*kf-q3*q3)/(2*e*kf)
                    return point.differential(tensor,profile,p,e,kinetic,cosine,incident_mass=mi,final_mass=mf,alpha=alpha,fermi_constant=fermi_constant).total*q3/(e*kf)
                values=jax.vmap(density)(q.ravel()).reshape(q.shape)
                return jnp.einsum('i,j,ij->',widths,weights,values)
            return jax.lax.cond(hi>lo,nonempty,lambda _:jnp.asarray(0.),None)
        def panel(pair):
            a,b=pair
            return jax.lax.cond(b>a,lambda _:(b-a)*jnp.dot(weights,jax.vmap(at_q0)(a+(b-a)*nodes)),lambda _:jnp.asarray(0.),None)
        return jnp.sum(jax.lax.map(jax.checkpoint(panel),jnp.stack((edges[:-1],edges[1:]),axis=-1)))
    value=jax.lax.cond(valid&d.supported,calculate,lambda _:jnp.asarray(0.),None)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~jnp.isfinite(value),Status.UNQUALIFIED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    return point._prediction(jnp.where(status<=1,value,jnp.nan),status,jnp.where(status<=1,Status.UNQUALIFIED,status))
