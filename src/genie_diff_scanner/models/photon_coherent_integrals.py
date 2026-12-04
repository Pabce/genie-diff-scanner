"""Deterministic PhotonCOHPXSec native-chart projections in GeV^-2/nucleus.

No additional kinematic Jacobian, species factor or fold belongs here: the
owning density is already d^3 sigma/(dn1 dn2 dn3). Numerical accuracy and
kinematic derivatives require independent profile qualification.
"""
import jax
import jax.numpy as jnp
import numpy as np
from . import photon_coherent_stable as density
from ..core.contracts import Prediction, Status

MAP_VERSION='positive-invariant-v1'


def propagator_complement(s,q2,lepton_mass,mass_w,offset,slope):
    """Exact C-B via a positive physical invariant, without cancellation.

    C²-B² = b*S + Q/S*((a+b)*(S-a-b)+4*a*b+a*Q), where
    a=mW², b=ml², S=s, Q=q². Every term is nonnegative on massive support.
    No continuation outside that support is defined by this helper.
    """
    a=mass_w*mass_w;b=lepton_mass*lepton_mass
    numerator=b*s+q2/s*((a+b)*(s-a-b)+4*a*b+a*q2)
    return numerator/(offset+slope)


def nodes(bounds=((-1.,1.),(0.,1.),(0.,1.)), *, orders=(8,8,8),
          panels=((0.,1.),(0.,1.)),threshold_map=False):
    """Interior tensor Gaussian nodes and exact dn1 dn2 dn3 weights.

    Bounds remain live JAX inputs. Invalid/reversed/out-of-chart bounds are
    reported, never clipped into a different physical observable.
    """
    if len(orders)!=3 or any(type(n)is not int or n<2 for n in orders):
        raise ValueError('Three static quadrature orders >=2 required')
    if type(threshold_map)is not bool:raise ValueError('Explicit static threshold-map bit required')
    if len(panels)!=2:raise ValueError('Two static relative chart partitions required')
    for edges in panels:
        edges=np.asarray(edges,dtype=float)
        if edges.ndim!=1 or len(edges)<2 or edges[0]!=0 or edges[-1]!=1 or not np.all(np.isfinite(edges)) or not np.all(np.diff(edges)>0):
            raise ValueError('Each static partition must strictly cover [0,1]')
    b=jnp.asarray(bounds)
    if b.shape!=(3,2):raise ValueError('Three pairs of chart bounds required')
    valid=jnp.all(jnp.isfinite(b)) & jnp.all(b[:,1]>=b[:,0])
    valid &= jnp.all(b[:,0]>=jnp.asarray([-1.,0.,0.])) & jnp.all(b[:,1]<=1.)
    axes=[];weights=[]
    for i,n in enumerate(orders):
        z,w=np.polynomial.legendre.leggauss(n)
        width=b[i,1]-b[i,0]
        edges=np.asarray((0.,1.) if i==0 else panels[i-1]);span=np.diff(edges)
        u=(z+1)/2
        fractions=edges[:-1,None]+span[:,None]*u
        weights_i=span[:,None]*w/2
        if threshold_map and i==1:
            fractions[0]=edges[0]+span[0]*u*u
            weights_i[0]=span[0]*w*u
        fractions=fractions.ravel();weights_i=weights_i.ravel()
        axes.append(b[i,0]+width*jnp.asarray(fractions))
        weights.append(width*jnp.asarray(weights_i))
    xyz=jnp.stack([x.ravel() for x in jnp.meshgrid(*axes,indexing='ij')],axis=1)
    ww=jnp.prod(jnp.stack(jnp.meshgrid(*weights,indexing='ij')),axis=0).ravel()
    return xyz,ww,valid


def propagator_nodes(energy,*,target,probe_pdg,constants,
                     bounds=((-1.,1.),(0.,1.),(0.,1.)),orders=(8,8,8),
                     panels=((0.,1.),(0.,1.)),threshold_map=False):
    """Exact live logarithmic n1 map of D=ml²-mW²+s13>0.

    With s13=A-B*n1 and C=ml²-mW²+A, D runs from C-B*n1_hi
    to C-B*n1_lo. The positive measure is D*log(Dhi/Dlo)/B du.
    Both limits, nodes, and weights depend on energy and n2/n3. No pole
    displacement, truncation or alternative density is introduced.
    """
    xyz,w,valid=nodes(bounds,orders=orders,panels=panels,threshold_map=threshold_map)
    c=constants;b=jnp.asarray(bounds)
    ml={12:c.electron_mass,14:c.muon_mass,16:c.tau_mass}[abs(probe_pdg)]
    mass=target.Z*c.proton_mass+(target.A-target.Z)*c.neutron_mass
    g=jax.vmap(lambda x:density.chart(energy,0.,x[1],x[2],target_mass=mass,
        lepton_mass=ml,mass_w=c.born.mass_w))(xyz)
    slope=g[:,0]/2*jnp.sqrt(g[:,4]);offset=ml*ml-c.born.mass_w**2+g[:,1]
    physical=propagator_complement(g[:,3],g[:,2],ml,c.born.mass_w,offset,slope)
    dlo=physical+slope*(1-b[0,1]);dhi=physical+slope*(1-b[0,0])
    supported=jnp.all(jnp.isfinite(g))&jnp.all(slope>0)&jnp.all(dlo>0)&jnp.all(dhi>dlo)
    span=jnp.log(dhi)-jnp.log(dlo)
    # The existing n1 Gaussian coordinate supplies a unit-u Gaussian rule.
    u=(xyz[:,0]-b[0,0])/(b[0,1]-b[0,0])
    d=jnp.exp(jnp.log(dlo)+span*u)
    # Equivalent to (C-D)/B, with no subtraction of two large C/D values
    # when u is near zero and the mapped point is near the upper endpoint.
    mapped=xyz.at[:,0].set(b[0,1]-dlo*jnp.expm1(span*u)/slope)
    weights=w/(b[0,1]-b[0,0])*d*span/slope
    return mapped,weights,valid,supported


def prediction(parameters,energy,*,target,probe_pdg,constants,
               bounds=((-1.,1.),(0.,1.),(0.,1.)),orders=(8,8,8),
               assume_free_nucleon=False,rule='gauss',panels=((0.,1.),(0.,1.)),
               threshold_map=False):
    """Unqualified finite-chart integral; full bounds request full support.

    Degenerate bins give zero only after validating the owning process and
    scalar inputs. Native negative-discriminant zeros are retained; undefined
    charts and negative/nonfinite densities remain failures, not zeros.
    """
    if parameters!={}:raise ValueError('PhotonCOHPXSec has no owning continuous XML controls')
    if rule not in ('gauss','log-propagator'):raise ValueError('Unknown numerical chart rule')
    xyz,w,valid=nodes(bounds,orders=orders,panels=panels,threshold_map=threshold_map)
    # This call validates static process identity even for an empty bin.
    center=density.prediction({},energy,0.,.5,.5,target=target,probe_pdg=probe_pdg,constants=constants,assume_free_nucleon=assume_free_nucleon)
    valid &= center.value_status[0]!=Status.INVALID_INPUT
    nonempty=jnp.all(jnp.asarray(bounds)[:,1]>jnp.asarray(bounds)[:,0])
    def evaluate(_):
        points,weights,supported=xyz,w,jnp.asarray(True)
        if rule=='log-propagator':
            points,weights,_,supported=propagator_nodes(energy,target=target,
                probe_pdg=probe_pdg,constants=constants,bounds=bounds,orders=orders,panels=panels,threshold_map=threshold_map)
        def point(x):
            p=density.prediction({},energy,*x,target=target,probe_pdg=probe_pdg,constants=constants,assume_free_nucleon=assume_free_nucleon)
            return p.values[0],p.value_status[0]
        def sum_points(_):
            v,s=jax.lax.map(jax.checkpoint(point),points,batch_size=64)
            total=jnp.sum(v*weights);status=jnp.max(s)
            status=jnp.where((status<=Status.PHYSICAL_ZERO)&~jnp.isfinite(total),Status.NONCONVERGED,status)
            return total,jnp.where(status<=Status.PHYSICAL_ZERO,jnp.where(total==0,Status.PHYSICAL_ZERO,Status.OK),status)
        return jax.lax.cond(supported,sum_points,lambda _:(jnp.asarray(jnp.nan),jnp.asarray(Status.UNQUALIFIED,dtype=jnp.int64)),None)
    ml={12:constants.electron_mass,14:constants.muon_mass,16:constants.tau_mass}[abs(probe_pdg)]
    mass=target.Z*constants.proton_mass+(target.A-target.Z)*constants.neutron_mass
    active=density.discriminant(energy,mass,ml+constants.born.mass_w)>=0
    value,status=jax.lax.cond(valid&nonempty&active,evaluate,lambda _:(jnp.asarray(0.),jnp.asarray(Status.PHYSICAL_ZERO,dtype=jnp.int64)),None)
    status=jnp.where(valid,status,Status.INVALID_INPUT)
    value=jnp.where(status<=Status.PHYSICAL_ZERO,value,jnp.nan)
    return Prediction(value[None],status[None],jnp.where(status<=Status.PHYSICAL_ZERO,Status.UNQUALIFIED,status)[None],jnp.asarray([jnp.nan]))
