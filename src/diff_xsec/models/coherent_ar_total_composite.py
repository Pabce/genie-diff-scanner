"""Raw full-support AR total with per-panel deterministic energy rules.

The chart is the versioned linear/reciprocal continuation; a zero padded weight
skips its child evaluation exactly. No support is discarded. Different rules
are numerical policy, never a model normalization or qualification certificate.
"""
import jax
import jax.numpy as jnp
from ..core.contracts import Prediction,Status
from . import coherent_ar_total_geometry as geometry,coherent_ar_projection as projection
from .coherent_ar_total_panels import _geometry_options,energy_edges,transfer_point
from ..numerics.moving_boundary import gauss_legendre


def panel_rule(orders):
    """Construct positive per-panel rules, zero padded without child evaluation.

    Orders correspond to the nine sorted chart intervals, including any empty
    intervals. Construct this fixed numerical policy outside differentiation.
    """
    if len(orders)!=9 or any(type(n) is not int or not 2<=n<=128 for n in orders):
        raise ValueError('Nine integer panel orders in [2,128] required')
    width=max(orders);nodes=[];weights=[]
    for n in orders:
        x,w=gauss_legendre(n)
        nodes.append(jnp.pad(x,(0,width-n),constant_values=.5))
        weights.append(jnp.pad(w,(0,width-n)))
    return jnp.stack(nodes),jnp.stack(weights)


def _evaluate(energy,energy_rule,transfer_rule,selected_panels,*,transfer_scale=.02,**options):
    """Raw scalar GeV^-2 per nucleus, dEl dcos, including the angular density.

    Outgoing energy uses a live linear map. Q² uses a shifted reciprocal map
    retaining both finite live endpoints and its exact Jacobian. Rules use
    open [0,1] nodes; no extra azimuth factor belongs in this outer measure.
    """
    a,z=options['mass_number'],options['charge'];current=options['current']
    if type(a) is not int or a<2 or type(z) is not int or not 0<=z<=a:
        raise ValueError('Integer nucleus required')
    if current not in ('CC','NC') or options['probe_sign'] not in (-1,1):
        raise ValueError('Weak signed current required')
    e=jnp.asarray(energy)
    if e.ndim:raise ValueError('Scalar energy required')
    rules=[tuple(map(jnp.asarray,r)) for r in (energy_rule,transfer_rule,options['polar_rule'],options['normalization_rule'])]
    for nodes,weights in rules:
        if nodes.ndim not in (1,2) or nodes.size==0 or weights.shape!=nodes.shape:
            raise ValueError('Nonempty matching rules required')
    leaves=jax.tree_util.tree_leaves((e,rules,{k:v for k,v in options.items() if k not in ('current','mass_number','charge','probe_sign')}))
    valid=jnp.all(jnp.stack([jnp.all(jnp.isfinite(jnp.asarray(x))) for x in leaves]))
    c=options['constants'];wc=options['wrapper_constants'];g=options['geometry'];ml=options['lepton_mass']
    valid &= jnp.isfinite(transfer_scale)&(transfer_scale>0)
    valid &= ((e>0)&(options['target_mass']>0)&(ml>=0)&(options['direct_lepton_mass']>=0)&(options['pion_mass']>0))
    valid &= jnp.all(jnp.asarray(c.optical)>0)&jnp.all(jnp.asarray(wc)>0)&(wc.epsilon<.5)
    valid &= ((c.axial_mass_nucleon_GeV>0)&(c.vector_mass_nucleon_GeV>0)&(c.axial_mass_delta_GeV>0)&(c.vector_mass_delta_GeV>0)
              &(c.pion_decay_constant>0)&(c.ca5_b>0)&(g.radius>0)&(g.radius_max>0)&(g.diffuseness>=0)&(g.mean_radius_squared>=0))
    for i,(nodes,weights) in enumerate(rules):
        if i>0 and nodes.ndim!=1:raise ValueError('Inner rules must be one dimensional')
        valid &= (jnp.all(weights>=0)&jnp.all(jnp.sum(weights,axis=-1)>0) if i==0 else jnp.all(weights>0))&jnp.all((nodes>=0)&(nodes<=1))
        if i<3:valid &= jnp.all((nodes>0)&(nodes<1))
    if current=='NC':valid &= (ml==0)&(options['direct_lepton_mass']==0)
    edges,bstatus=energy_edges(e,**options);o=_geometry_options(options)
    def reduce_status(statuses,value):
        status=jnp.where(jnp.any(statuses==Status.INVALID_INPUT),Status.INVALID_INPUT,jnp.max(statuses))
        status=jnp.where((status<=Status.PHYSICAL_ZERO)&~jnp.isfinite(value),Status.UNQUALIFIED,status)
        return jnp.where(status<=Status.PHYSICAL_ZERO,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK),status)
    en,ew=rules[0];qn,qw=rules[1]
    if en.ndim==1:
        en=jnp.broadcast_to(en,(len(edges)-1,len(en)));ew=jnp.broadcast_to(ew,en.shape)
    if en.shape[0]!=len(edges)-1:raise ValueError('Energy rule must match the nine chart intervals')
    def calculate(_):
        def panel(bounds):
            bounds,local_en,local_ew,selected=bounds
            left,right=bounds
            def nonempty(_):
                width=right-left
                def at_energy(u):
                    el=left+width*u;q=geometry.transfer_bounds(e,el,**o)
                    def transfer(_):
                        def at_q(v):
                            q2,jacobian=transfer_point(q.lower,q.upper,v,transfer_scale)
                            cosine=(2*e*el-ml*ml-q2)/(2*e*q.momentum)
                            r=projection.outgoing_density(e,el,cosine,**options)
                            return r.value*jacobian/(2*e*q.momentum),r.value_status
                        values,statuses=jax.lax.map(at_q,qn);value=jnp.sum(values*qw)
                        return value,reduce_status(statuses,value)
                    value,status=jax.lax.cond(q.value_status==Status.OK,transfer,
                        lambda _:(jnp.where(q.value_status==Status.PHYSICAL_ZERO,0.,jnp.nan),q.value_status),None)
                    return value*width,status
                def weighted(item):
                    node,weight=item
                    return jax.lax.cond(weight>0,lambda _:at_energy(node),
                        lambda _:(jnp.asarray(0.),jnp.asarray(Status.PHYSICAL_ZERO,dtype=jnp.int64)),None)
                values,statuses=jax.lax.map(jax.checkpoint(weighted),(local_en,local_ew));value=jnp.sum(values*local_ew)
                return value,reduce_status(statuses,value)
            return jax.lax.cond((right>left)&selected,nonempty,
                lambda _:(jnp.asarray(0.),jnp.asarray(Status.PHYSICAL_ZERO,dtype=jnp.int64)),None)
        values,statuses=jax.lax.map(panel,(jnp.stack((edges[:-1],edges[1:]),axis=-1),en,ew,selected_panels));value=jnp.sum(values)
        return value,reduce_status(statuses,value)
    value,status=jax.lax.cond(valid&(bstatus==Status.OK),calculate,
        lambda _:(jnp.where(bstatus<=Status.PHYSICAL_ZERO,0.,jnp.nan),bstatus),None)
    status=jnp.where(~valid,Status.INVALID_INPUT,status)
    value=jnp.where(status<=Status.PHYSICAL_ZERO,value,jnp.nan)
    return Prediction(value[None],status[None],jnp.where(status<=Status.PHYSICAL_ZERO,Status.UNQUALIFIED,status)[None],jnp.asarray([jnp.nan]))



def integral(energy,energy_rule,transfer_rule,*,transfer_scale=.02,**options):
    """Full support total; all nine live chart intervals are always included."""
    return _evaluate(energy,energy_rule,transfer_rule,jnp.ones(9,dtype=bool),
                     transfer_scale=transfer_scale,**options)


def panel_contribution(energy,panel_index,energy_rule,transfer_rule,*,transfer_scale=.02,**options):
    """One explicitly partial contribution for checkpointed total assembly.

    This is never a full total. Assemble every nonempty interval, preserving
    individual failures, before reporting the sum. Live edges and Jacobians
    remain inside the differentiated graph, including moving formula joins.
    """
    if type(panel_index) is not int or not 0<=panel_index<9:
        raise ValueError('A static chart-panel index in [0,8] is required')
    return _evaluate(energy,energy_rule,transfer_rule,jnp.arange(9)==panel_index,
                     transfer_scale=transfer_scale,**options)


def incident_energy_operator(energy_rule,transfer_rule,*,panel=None,transfer_scale=.02,**options):
    """Bind an exact scalar incident-energy operator with efficient reverse AD.

    The custom JVP computes the raw live function's derivative by forward AD;
    its transpose is scalar multiplication. No derivative is detached, and
    higher incident-energy derivatives remain live. This selected-coordinate
    operator binds the supplied constants; use ``integral`` for derivatives
    with respect to the general continuous-physics input tree.
    """
    if panel is None:
        raw=lambda energy:integral(energy,energy_rule,transfer_rule,
            transfer_scale=transfer_scale,**options).total
    else:
        raw=lambda energy:panel_contribution(energy,panel,energy_rule,transfer_rule,
            transfer_scale=transfer_scale,**options).total
    @jax.custom_jvp
    def selected(energy):return raw(energy)
    @selected.defjvp
    def rule(primals,tangents):
        energy,=primals;tangent,=tangents
        value,derivative=jax.jvp(raw,(energy,),(jnp.ones_like(energy),))
        return value,derivative*tangent
    return selected
