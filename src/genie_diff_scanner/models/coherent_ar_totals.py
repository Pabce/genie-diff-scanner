"""Raw deterministic full-support ordinary-chart Alvarez--Ruso total.

The energy/transfer chart and angular density are separate reviewed inputs.
This does not reproduce the stochastic/default COHXSecAR integrator. All
quadrature choices and geometry derivatives require external qualification.
"""
import jax
import jax.numpy as jnp
from ..core.contracts import Prediction,Status
from . import coherent_ar_total_geometry as geometry,coherent_ar_projection as projection


def _geometry_options(options):
    return dict(target_mass=options['target_mass'],lepton_mass=options['lepton_mass'],
                direct_lepton_mass=options['direct_lepton_mass'],
                direct_pion_mass=options['pion_mass'],hbar=options['constants'].optical.hbar,
                current=options['current'],constants=options['wrapper_constants'])


def energy_edges(energy,**options):
    """Live bounds plus redundant roots of the physical/x-limit intersections.

    Squaring 2E(El +/- p)-ml²=2Mn*c*(E-El) gives the displayed quadratic.
    Both roots are only numerical panel candidates: the original support
    remains authoritative at every node. Exact duplicate numerical edges share
    one tangent; near cuts are not snapped and raw gradients stay unqualified.
    """
    e=jnp.asarray(energy);o=_geometry_options(options);b=geometry.energy_bounds(e,**o)
    ml=options['lepton_mass'];wc=options['wrapper_constants']
    c=jnp.asarray([wc.epsilon,1-wc.epsilon]);m=wc.nucleon_mass
    a=4*m*c*(2*e+m*c);A=2*(e+m*c);B=ml*ml+2*m*c*e
    rad=B*B-a*ml*ml;regular=rad>0
    root=jnp.sqrt(jnp.where(regular,rad,1.))
    numerator=A*B+2*e*root
    rlo=(B*B+4*e*e*ml*ml)/jnp.where(numerator!=0,numerator,1.)
    rhi=numerator/jnp.where(a!=0,a,1.)
    candidates=jnp.concatenate((rlo,rhi));good=jnp.tile(regular,2)
    candidates=jnp.where(good&(candidates>b.lower)&(candidates<b.upper),candidates,b.upper)
    edges=jnp.sort(jnp.concatenate((jnp.asarray([b.lower,b.upper]),candidates)),stable=True)
    def common(previous,value):
        current=jnp.where(value==previous,previous,value)
        return current,current
    _,tail=jax.lax.scan(common,edges[0],edges[1:])
    return jnp.concatenate((edges[:1],tail)),b.value_status


def integral(energy,energy_rule,transfer_rule,**options):
    """Raw scalar GeV^-2 per nucleus, dEl dcos, including the angular density.

    Positive energy and Q² limits use live logarithmic maps. Native epsilon
    ensures positive logarithm arguments inside supported panels. Rules use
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
        if nodes.ndim!=1 or nodes.size==0 or weights.shape!=nodes.shape:
            raise ValueError('Nonempty matching one-dimensional rules required')
    leaves=jax.tree_util.tree_leaves((e,rules,{k:v for k,v in options.items() if k not in ('current','mass_number','charge','probe_sign')}))
    valid=jnp.all(jnp.stack([jnp.all(jnp.isfinite(jnp.asarray(x))) for x in leaves]))
    c=options['constants'];wc=options['wrapper_constants'];g=options['geometry'];ml=options['lepton_mass']
    valid &= ((e>0)&(options['target_mass']>0)&(ml>=0)&(options['direct_lepton_mass']>=0)&(options['pion_mass']>0))
    valid &= jnp.all(jnp.asarray(c.optical)>0)&jnp.all(jnp.asarray(wc)>0)&(wc.epsilon<.5)
    valid &= ((c.axial_mass_nucleon_GeV>0)&(c.vector_mass_nucleon_GeV>0)&(c.axial_mass_delta_GeV>0)&(c.vector_mass_delta_GeV>0)
              &(c.pion_decay_constant>0)&(c.ca5_b>0)&(g.radius>0)&(g.radius_max>0)&(g.diffuseness>=0)&(g.mean_radius_squared>=0))
    for i,(nodes,weights) in enumerate(rules):
        valid &= jnp.all(weights>0)&jnp.all((nodes>=0)&(nodes<=1))
        if i<3:valid &= jnp.all((nodes>0)&(nodes<1))
    if current=='NC':valid &= (ml==0)&(options['direct_lepton_mass']==0)
    edges,bstatus=energy_edges(e,**options);o=_geometry_options(options)
    def reduce_status(statuses,value):
        status=jnp.where(jnp.any(statuses==Status.INVALID_INPUT),Status.INVALID_INPUT,jnp.max(statuses))
        status=jnp.where((status<=Status.PHYSICAL_ZERO)&~jnp.isfinite(value),Status.UNQUALIFIED,status)
        return jnp.where(status<=Status.PHYSICAL_ZERO,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK),status)
    en,ew=rules[0];qn,qw=rules[1]
    def calculate(_):
        def panel(bounds):
            left,right=bounds
            def nonempty(_):
                width=jnp.log(right/left)
                def at_energy(u):
                    el=left*jnp.exp(width*u);q=geometry.transfer_bounds(e,el,**o)
                    def transfer(_):
                        qwidth=jnp.log(q.upper/q.lower)
                        def at_q(v):
                            q2=q.lower*jnp.exp(qwidth*v)
                            cosine=(2*e*el-ml*ml-q2)/(2*e*q.momentum)
                            r=projection.outgoing_density(e,el,cosine,**options)
                            return r.value*q2*qwidth/(2*e*q.momentum),r.value_status
                        values,statuses=jax.lax.map(at_q,qn);value=jnp.sum(values*qw)
                        return value,reduce_status(statuses,value)
                    value,status=jax.lax.cond(q.value_status==Status.OK,transfer,
                        lambda _:(jnp.where(q.value_status==Status.PHYSICAL_ZERO,0.,jnp.nan),q.value_status),None)
                    return value*el*width,status
                values,statuses=jax.lax.map(jax.checkpoint(at_energy),en);value=jnp.sum(values*ew)
                return value,reduce_status(statuses,value)
            return jax.lax.cond(right>left,nonempty,
                lambda _:(jnp.asarray(0.),jnp.asarray(Status.PHYSICAL_ZERO,dtype=jnp.int64)),None)
        values,statuses=jax.lax.map(panel,jnp.stack((edges[:-1],edges[1:]),axis=-1));value=jnp.sum(values)
        return value,reduce_status(statuses,value)
    value,status=jax.lax.cond(valid&(bstatus==Status.OK),calculate,
        lambda _:(jnp.where(bstatus<=Status.PHYSICAL_ZERO,0.,jnp.nan),bstatus),None)
    status=jnp.where(~valid,Status.INVALID_INPUT,status)
    value=jnp.where(status<=Status.PHYSICAL_ZERO,value,jnp.nan)
    return Prediction(value[None],status[None],jnp.where(status<=Status.PHYSICAL_ZERO,Status.UNQUALIFIED,status)[None],jnp.asarray([jnp.nan]))
