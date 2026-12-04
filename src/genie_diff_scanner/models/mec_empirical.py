"""Empirical MEC native shape and selected-QE rate algebra, kept distinct.

Equations/conventions: GENIE Collaboration, EmpiricalMECPXSec2015 at b230cbdd.
The native W,Q² expression is an unnormalized shape; it is not a differential
probability rate whose integral equals the normal native Integral method.
No native calls, file reads, selected-QE approximation, or normalization fit.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Current, Status, Target

SHAPE_KEYS=frozenset(('EmpiricalMEC-Mq2d','EmpiricalMEC-Mass','EmpiricalMEC-Width'))
CLUSTERS={'nn':2000000200,'pn':2000000201,'pp':2000000202}


class RateResult(NamedTuple):
    """Rate algebra result; does not certify the supplied QE dependencies."""
    value: object
    value_status: object
    gradient_status: object


class ShapeResult(NamedTuple):
    """Scalar/vector native shape value, not a normalized cross section."""
    value: object
    value_status: object
    gradient_status: object


def _sqrt(x):
    return jnp.where(x>0,jnp.sqrt(jnp.where(x>0,x,1.)),0.)


def _result(value,valid,supported=True,boundary=False):
    valid,supported,boundary=(jnp.asarray(v,dtype=bool) for v in (valid,supported,boundary))
    finite=jnp.isfinite(value)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~finite,Status.UNQUALIFIED,
        jnp.where(~supported|(value==0),Status.PHYSICAL_ZERO,Status.OK)))
    gradient=jnp.where(((status==Status.OK)|(status==Status.PHYSICAL_ZERO))&boundary,Status.UNDEFINED_DERIVATIVE,status)
    return ShapeResult(jnp.where(valid&finite,value,jnp.nan),status,gradient)


def shape_limits(energy,w,*,cluster_mass,final_mass,current,em_q2_min=.02,
                 neutron_mass=.939565413,photon_test=1e-6,small_number=1e-6):
    """Native InelWLim/InelQ2Lim_W, without DIS's added pion threshold."""
    current=Current(current)
    if current not in (Current.CC,Current.NC,Current.EM):raise ValueError('CC, NC or EM required')
    e,m,ml,w=map(jnp.asarray,(energy,cluster_mass,final_mass,w))
    incoming2=ml*ml if current==Current.EM else 0.
    s=m*m+2*m*e+incoming2;root=_sqrt(s);base=neutron_mass+photon_test
    wlo=jnp.where(root-ml>base,base+small_number,-1.)
    whi=jnp.where(root-ml>base,root-ml-small_number,-1.)
    a=.5*(s-m*m-incoming2)/jnp.where(s>0,s,1.);b=s+ml*ml-w*w
    delta=_sqrt(b*b-4*s*ml*ml)
    qlo=jnp.maximum(em_q2_min if current==Current.EM else 1e-4,jnp.maximum(0.,-ml*ml+a*(b-delta)))
    qhi=jnp.maximum(0.,-ml*ml+a*(b+delta));admissible=qhi>=qlo
    return wlo,whi,jnp.where(admissible,qlo,-1.),jnp.where(admissible,qhi,-1.)


def shape_wq2(parameters,energy,w,q2,*,cluster_mass,final_mass,current,
              em_q2_min=.02,alpha=1/137.03599976):
    """Unnormalized native d² shape in W,Q² at hit-cluster-rest energy.

    cluster_mass is the hit-cluster PDG mass used by native support and shape.
    Positive Mq2d and Width define this supported profile. EM-Q2-min is the live
    CommonParam/Kinematics control; it is inactive for weak currents.
    """
    if set(parameters)!=SHAPE_KEYS:raise ValueError('Exactly the three empirical shape XML controls required')
    current=Current(current)
    if current not in (Current.CC,Current.NC,Current.EM):raise ValueError('CC, NC or EM required')
    e,w,q,m,ml=map(jnp.asarray,(energy,w,q2,cluster_mass,final_mass))
    mq,peak,width=(jnp.asarray(parameters['EmpiricalMEC-'+k]) for k in ('Mq2d','Mass','Width'))
    valid=jnp.isfinite(e)&jnp.isfinite(w)&jnp.isfinite(q)&jnp.isfinite(m)&jnp.isfinite(ml)&jnp.isfinite(mq)&jnp.isfinite(peak)&jnp.isfinite(width)
    valid &= (e>=0)&(w>=0)&(q>=0)&(m>0)&(ml>=0)&(mq>0)&(width>0)
    if current==Current.EM:valid &= jnp.isfinite(em_q2_min)&(em_q2_min>=0)&jnp.isfinite(alpha)&(alpha>0)
    lo,hi,ql,qh=shape_limits(e,w,cluster_mass=m,final_mass=ml,current=current,em_q2_min=em_q2_min)
    supported=valid&(lo>=0)&(hi>=lo)&(ql>=0)&(qh>=ql)&(w>=lo)&(w<=hi)&(q>=ql)&(q<=qh)
    # Sanitize inactive branches before arithmetic, including reverse/vmap AD.
    se=jnp.where(supported,e,1.);sq=jnp.where(supported,q,.1);sm=jnp.where(supported,m,2.);sl=jnp.where(supported,ml,0.)
    sp=jnp.where(supported,peak,2.);sw=jnp.where(supported,width,.1);sk=jnp.where(supported,mq,.4)
    arg=(jnp.where(supported,w,2.)-sp)/sw
    gaussian=jnp.where(jnp.abs(arg)>39,0.,jnp.exp(-.5*jnp.where(jnp.abs(arg)<=39,arg,0.)**2))
    ff=gaussian*sq*(1+sq/sk)**-8 # Native denominator is Mq2d, not Mq2d squared.
    tau=sq/(4*sm*sm)
    if current==Current.EM:
        sine2=sm*sq/(4*sm*se*se-2*se*sq);cosine2=1-sine2
        ep=se/(1+2*(se/sm)*sine2)
        value=4*alpha*alpha*ep*ep*cosine2/(sq*sq)*ff*(tau/(1+tau)+2*tau*sine2/cosine2)
    else:
        a=(sl*sl+sq)/(sm*sm)*(tau*(1+tau)-tau*tau*(1-tau)+4*tau*tau)/(1+tau)**2*ff
        c=tau/(4*(1+tau))*ff;value=a+(4*sm*se-sq-sl*sl)**2*c
    value=jnp.where(supported,value,0.)
    boundary=supported&((w==lo)|(w==hi)|(q==ql)|(q==qh)|(jnp.abs(arg)==39))
    return _result(value,valid,supported,boundary)


def rate_keys(current):
    current=Current(current)
    if current not in (Current.CC,Current.NC,Current.EM):raise ValueError('CC, NC or EM required')
    return frozenset(('EmpiricalMEC-APower','EmpiricalMEC-Frac'+current.value+'QE','EmpiricalMEC-FracPN_'+current.value))


def rate_factor(parameters,*,target:Target,probe,current,cluster):
    """Exact factor multiplying selected QE totals, without supplying those totals.

    The supported physical profile has pair fractions in [0,1] and nonnegative
    overall rate scales. CC retains
    native N/6 scaling for antineutrinos too. NC/EM average selected proton and
    neutron QE totals separately; this function supplies only the common factor.
    """
    current=Current(current)
    if set(parameters)!=rate_keys(current):raise ValueError('Exactly the selected current rate controls required')
    if target.kind!='nucleus' or target.A<2:raise ValueError('Nuclear target with at least two nucleons required')
    if cluster not in CLUSTERS:raise ValueError('nn, pn or pp cluster required')
    if current in (Current.CC,Current.NC) and probe not in (12,-12,14,-14,16,-16):raise ValueError('Weak neutrino/antineutrino probe required')
    if current==Current.EM and probe not in (11,-11,13,-13,15,-15):raise ValueError('Charged-lepton EM probe required')
    power=parameters['EmpiricalMEC-APower'];fraction=parameters['EmpiricalMEC-Frac'+current.value+'QE'];pn=parameters['EmpiricalMEC-FracPN_'+current.value]
    valid=jnp.isfinite(power)&jnp.isfinite(fraction)&jnp.isfinite(pn)&(fraction>=0)&(pn>=0)&(pn<=1)
    n=target.A-target.Z
    if current==Current.CC:
        base=n/6.;pair=pn if cluster=='pn' else 1-pn if (probe>0 and cluster=='nn') or (probe<0 and cluster=='pp') else 0.
        valid &= (target.A<12)|(n>0)
    else:base=target.A/12.;pair=pn if cluster=='pn' else .5*(1-pn)
    scale=jnp.where(valid,jnp.maximum(base,1e-300),1.)**jnp.where(valid,power-1,0.) if target.A>=12 else 1.
    return RateResult(*_result(fraction*pair*scale,valid))


def combine_selected_qe(parameters,*,target,probe,current,cluster,proton_total=None,neutron_total=None):
    """Native rate algebra with explicit live QE scalar inputs, not QE closure.

    Inputs must be already accepted selected-child totals in GeV^-2. Missing
    dependencies raise; this helper does not bless a cached/frozen child or
    replace propagation of its value/gradient/convergence statuses. A composed
    provider must qualify and propagate every required child before calling it.
    """
    current=Current(current);factor=rate_factor(parameters,target=target,probe=probe,current=current,cluster=cluster)
    if current==Current.CC:
        child=neutron_total if probe>0 else proton_total
        if child is None:raise ValueError('Selected CC QE child total required')
        valid=jnp.isfinite(child)&(child>=0)
    else:
        if proton_total is None or neutron_total is None:raise ValueError('Both selected proton and neutron QE totals required')
        child=(target.Z*proton_total+(target.A-target.Z)*neutron_total)/target.A
        valid=jnp.isfinite(proton_total)&jnp.isfinite(neutron_total)&(proton_total>=0)&(neutron_total>=0)
    result=_result(factor.value*child,valid)
    inherited=factor.value_status>Status.PHYSICAL_ZERO
    return RateResult(result.value,jnp.where(valid&inherited,factor.value_status,result.value_status),jnp.where(valid&inherited,factor.gradient_status,result.gradient_status))


def shape_tlcos(parameters,energy,kinetic,cosine,*,cluster_mass,hit_p4_mass,
                incident_mass,final_mass,current,em_q2_min=.02,alpha=1/137.03599976):
    """Native stationary/direct-state Tl,cosθ shape and Jacobian.

    The coordinate conversion and Jacobian use hit_p4_mass, while support and
    shape use cluster_mass. This reproduces native's declared no-Fermi-motion
    approximation; it is not a covariant nuclear boost or normalized spectrum.
    """
    e,t,c,mi,mf,m=map(jnp.asarray,(energy,kinetic,cosine,incident_mass,final_mass,hit_p4_mass))
    valid=jnp.isfinite(e)&jnp.isfinite(t)&jnp.isfinite(c)&jnp.isfinite(mi)&jnp.isfinite(mf)&jnp.isfinite(m)
    valid &= (e>=mi)&(mi>=0)&(mf>=0)&(m>0)&(t>=0)&(c>=-1)&(c<=1)
    pv=_sqrt(e*e-mi*mi);pl=_sqrt(t*t+2*mf*t);q=-mi*mi-mf*mf+2*e*(t+mf)-2*pv*pl*c
    w=_sqrt(m*m-q+2*(e-t-mf)*m)
    result=shape_wq2(parameters,e,w,jnp.maximum(q,0.),cluster_mass=cluster_mass,final_mass=mf,current=current,em_q2_min=em_q2_min,alpha=alpha)
    jac=2*pv*pl*m/jnp.where(w>0,w,1.)
    value=jnp.where((result.value==0)|(q<0),0.,result.value*jac)
    result=ShapeResult(value,jnp.where((q<0)&(result.value_status<=Status.PHYSICAL_ZERO),Status.PHYSICAL_ZERO,result.value_status),jnp.where((q<0)&(result.gradient_status<=Status.PHYSICAL_ZERO),Status.PHYSICAL_ZERO,result.gradient_status))
    status=jnp.where(valid,result.value_status,Status.INVALID_INPUT)
    gradient=jnp.where(valid,jnp.where((t==0)&(result.value_status<=Status.PHYSICAL_ZERO),Status.UNDEFINED_DERIVATIVE,result.gradient_status),Status.INVALID_INPUT)
    return ShapeResult(jnp.where(valid,value,jnp.nan),status,gradient)


def shape_box_integral(parameters,energy,bounds,w_rule,q2_rule,*,cluster_mass,
                       final_mass,current,em_q2_min=.02,alpha=1/137.03599976):
    """Fixed-rule integral of the unnormalized W,Q² shape over a finite box.

    The result is *not* the normal selected-QE native total. Moving support,
    Gaussian construction, and optional EM cut stay live. A caller must check
    refinement; this function reports domain status only, not an error bound.
    """
    w0,w1,q0,q1=map(jnp.asarray,bounds)
    valid=jnp.all(jnp.isfinite(jnp.stack((w0,w1,q0,q1))))&(w0>=0)&(w1>w0)&(q0>=0)&(q1>q0)
    # Validate controls even if the entire requested box misses support.
    guard=shape_wq2(parameters,energy,(w0+w1)/2,(q0+q1)/2,cluster_mass=cluster_mass,final_mass=final_mass,current=current,em_q2_min=em_q2_min,alpha=alpha)
    valid &= guard.value_status!=Status.INVALID_INPUT
    lo,hi,_,_=shape_limits(energy,w0,cluster_mass=cluster_mass,final_mass=final_mass,current=current,em_q2_min=em_q2_min)
    lower=jnp.maximum(w0,lo);upper=jnp.minimum(w1,hi)
    peak=parameters['EmpiricalMEC-Mass'];width=parameters['EmpiricalMEC-Width']
    def calculate():
        edges=jnp.sort(jnp.concatenate((jnp.array([lower,upper]),jnp.clip(peak+width*jnp.array([-39.,-8.,-4.,0.,4.,8.,39.]),lower,upper))))
        def at_w(w):
            _,_,ql,qh=shape_limits(energy,w,cluster_mass=cluster_mass,final_mass=final_mass,current=current,em_q2_min=em_q2_min)
            a=jnp.maximum(q0,ql);b=jnp.minimum(q1,qh)
            def integrate():
                values=jax.vmap(lambda q:shape_wq2(parameters,energy,w,q,cluster_mass=cluster_mass,final_mass=final_mass,current=current,em_q2_min=em_q2_min,alpha=alpha).value)(a+(b-a)*q2_rule.nodes)
                return (b-a)*jnp.dot(q2_rule.weights,values)
            return jax.lax.cond((ql>=0)&(b>a),integrate,lambda:jnp.asarray(0.))
        def panel(pair):
            a,b=pair
            return jax.lax.cond(b>a,lambda:(b-a)*jnp.dot(w_rule.weights,jax.vmap(at_w)(a+(b-a)*w_rule.nodes)),lambda:jnp.asarray(0.))
        return jnp.sum(jax.lax.map(panel,(edges[:-1],edges[1:])))
    value=jax.lax.cond(valid&(lo>=0)&(upper>lower),calculate,lambda:jnp.asarray(0.))
    return _result(value,valid)
