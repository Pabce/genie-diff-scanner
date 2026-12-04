"""Developing finite outgoing-lepton bins of the ordinary-chart AR projection.

This uses the separately qualified angular density, with fresh live optical
fields at every node. It does not implement literal COHXSecAR::Integral.
"""
import jax
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Prediction,Status
from . import coherent_ar_projection as projection


def supported_forward_box(energy,lower,upper,cosine_lower,cosine_upper,*,
                          target_mass,lepton_mass,direct_lepton_mass,pion_mass,
                          constants,wrapper_constants,current,**unused):
    """Sufficient wholly-supported regular forward box, including live limits.

    The x-upper inequality is convex in outgoing energy for positive cosine,
    so its endpoint maximum suffices. The exact minimum Q² on the box divided
    by the largest transfer denominator gives a conservative x-lower proof.
    Failure means outside this numerical profile, not necessarily physical zero.
    """
    e,lo,hi,cl,ch=map(jnp.asarray,(energy,lower,upper,cosine_lower,cosine_upper))
    m=lepton_mass;wc=wrapper_constants;hb=constants.optical.hbar
    produced=wc.pion_mass if current=='CC' else wc.neutral_pion_mass
    threshold=m+produced+(m+produced)**2/(2*target_mass)
    regular=((cl>=0)&(ch<1)&(e>threshold)&(lo>m+e*wc.epsilon)
             &(hi<e-wc.pion_mass-e*wc.epsilon)&(lo>hb*direct_lepton_mass)
             &(hi<e-hb*pion_mass)&(e>hb*(direct_lepton_mass+pion_mass)))
    safe_lo=jnp.maximum(lo,m+1.);safe_hi=jnp.maximum(hi,safe_lo)
    lo=jnp.where(regular,lo,safe_lo);hi=jnp.where(regular,hi,safe_hi)
    ch=jnp.where(regular,ch,.5);cl=jnp.where(regular,cl,.25)
    def q2(el,c):return 2*e*(el-c*jnp.sqrt(el*el-m*m))-m*m
    stationary=m/jnp.sqrt(1-ch*ch)
    minimum_at=jnp.clip(stationary,lo,hi)
    qmin=q2(minimum_at,ch)
    lower_ok=qmin>2*wc.nucleon_mass*wc.epsilon*(e-lo)
    # x <= 1-epsilon at the smallest cosine is the restrictive upper bound.
    upper_ok=jnp.all(jnp.stack([q2(el,cl)<2*wc.nucleon_mass*(1-wc.epsilon)*(e-el)
                               for el in (lo,hi)]))
    return regular&lower_ok&upper_ok


def integral(energy,lepton_energy_lower,lepton_energy_upper,cosine_lower,
             cosine_upper,rule,**options):
    """Raw GeV^-2 per nucleus over dEl dcos(theta_l), without bin averaging.

    Only wholly-supported forward boxes are accepted. Every continuous input,
    both pairs of bounds and all wave preparation remain live. A scalar result
    has the required leading component axis. Error and derivative acceptance
    require external refinement; raw errors are NaN and gradients UNQUALIFIED.
    """
    a,z=options['mass_number'],options['charge'];current=options['current']
    if type(a) is not int or a<2 or type(z) is not int or not 0<=z<=a:
        raise ValueError('Integer nucleus required')
    if current not in ('CC','NC') or options['probe_sign'] not in (-1,1):
        raise ValueError('Weak signed current required')
    e,lo,hi,cl,ch=map(jnp.asarray,(energy,lepton_energy_lower,lepton_energy_upper,cosine_lower,cosine_upper))
    if any(x.ndim for x in (e,lo,hi,cl,ch)):raise ValueError('Scalar energy and bin bounds required')
    rules=[tuple(map(jnp.asarray,r)) for r in (rule,options['polar_rule'],options['normalization_rule'])]
    for nodes,weights in rules:
        if nodes.ndim!=1 or nodes.size==0 or weights.shape!=nodes.shape:
            raise ValueError('Nonempty matching one-dimensional rules required')
    leaves=jax.tree_util.tree_leaves((e,lo,hi,cl,ch,rule,{k:v for k,v in options.items()
                  if k not in ('current','mass_number','charge','probe_sign')}))
    valid=jnp.all(jnp.stack([jnp.all(jnp.isfinite(jnp.asarray(x))) for x in leaves]))
    c=options['constants'];wc=options['wrapper_constants'];g=options['geometry'];ml=options['lepton_mass']
    valid &= ((e>0)&(lo>=0)&(hi>=lo)&(ch>=cl)&(cl>=-1)&(ch<=1)&(options['target_mass']>0)
              &(ml>=0)&(options['direct_lepton_mass']>=0)&(options['pion_mass']>0))
    valid &= jnp.all(jnp.asarray(c.optical)>0)&jnp.all(jnp.asarray(wc)>0)&(wc.epsilon<.5)
    valid &= ((c.axial_mass_nucleon_GeV>0)&(c.vector_mass_nucleon_GeV>0)
              &(c.axial_mass_delta_GeV>0)&(c.vector_mass_delta_GeV>0)
              &(c.pion_decay_constant>0)&(c.ca5_b>0)&(g.radius>0)&(g.radius_max>0)
              &(g.diffuseness>=0)&(g.mean_radius_squared>=0))
    for index,(nodes,weights) in enumerate(rules):
        valid &= jnp.all(weights>0)&jnp.all((nodes>=0)&(nodes<=1))
        if index<2:valid &= jnp.all((nodes>0)&(nodes<1))
    if current=='NC':valid &= (ml==0)&(options['direct_lepton_mass']==0)
    empty=(hi==lo)|(ch==cl)
    supported=supported_forward_box(e,lo,hi,cl,ch,**options)
    nodes,weights=rules[0]
    def calculate(_):
        def at_energy(el):
            def at_cosine(cosine):
                r=projection.outgoing_density(e,el,cosine,**options)
                return r.value,r.value_status
            values,statuses=jax.lax.map(at_cosine,cl+(ch-cl)*nodes)
            return jnp.sum(values*weights)*(ch-cl),statuses
        values,statuses=jax.lax.map(jax.checkpoint(at_energy),lo+(hi-lo)*nodes)
        value=jnp.sum(values*weights)*(hi-lo)
        status=jnp.where(jnp.any(statuses==Status.INVALID_INPUT),Status.INVALID_INPUT,jnp.max(statuses))
        status=jnp.where((status<=Status.PHYSICAL_ZERO)&~jnp.isfinite(value),Status.UNQUALIFIED,status)
        status=jnp.where(status<=Status.PHYSICAL_ZERO,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK),status)
        return value,status
    value,status=jax.lax.cond(valid&~empty&supported,calculate,
        lambda _:(jnp.asarray(0.),jnp.asarray(Status.PHYSICAL_ZERO,dtype=jnp.int64)),None)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~empty&~supported,Status.UNQUALIFIED,status))
    value=jnp.where(status<=Status.PHYSICAL_ZERO,value,jnp.nan)
    return Prediction(value[None],status[None],
        jnp.where(status<=Status.PHYSICAL_ZERO,Status.UNQUALIFIED,status)[None],jnp.asarray([jnp.nan]))
