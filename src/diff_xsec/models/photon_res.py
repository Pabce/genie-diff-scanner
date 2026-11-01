"""Developing ordinary PhotonRESPXSec with explicit fixed SF table inputs.

The three owning XML controls are live. Table production's PDF and QED
evolution settings are separate phase-two inputs, not hidden XML derivatives.
The native signed spline and below-threshold arithmetic are retained; no new
kinematic cut or positivity fit is added to make a native value acceptable.
"""
import jax.numpy as jnp
from . import high_energy_born as born
from ..numerics.genie_spline import evaluate
from ..core.contracts import Prediction,Status,Target

KEYS=('Xsec-Wmin','Q2Grid-Min','XGrid-Min')


def prediction(tables,parameters,energy,n1,n2,*,target,hit_pdg,probe_pdg,
               outgoing_pdg,hit_mass,outgoing_mass,constants,
               assume_free_nucleon=False):
    """Raw GeV⁻² dn1dn2 density for stationary physical hit species."""
    if set(parameters)!=set(KEYS):raise ValueError('All three owning XML controls required')
    if not isinstance(target,Target) or target.kind!='nucleus' or hit_pdg not in (2212,2112):raise ValueError('Explicit p/n hit and nuclear target required')
    if probe_pdg not in (-16,-14,-12,12,14,16):raise NotImplementedError('Native photon SF keys cover six signed neutrino flavors')
    if abs(outgoing_pdg) not in (11,13,15,211):raise NotImplementedError('Explicit charged lepton or pion final tag required')
    if type(assume_free_nucleon) is not bool:raise ValueError('Discrete native assume-free-nucleon flag required')
    if (hit_pdg,probe_pdg) not in tables:raise ValueError('Required photon structure-function asset missing')
    spline=tables[(hit_pdg,probe_pdg)];p=parameters
    e,a,b,m,ml=map(jnp.asarray,(energy,n1,n2,hit_mass,outgoing_mass))
    valid=jnp.all(jnp.isfinite(jnp.asarray(tuple(p.values())+tuple(constants)+(e,a,b,m,ml))))
    valid &= (e>0)&(a>=-1)&(a<=1)&(b>=0)&(b<=1)&(m>0)&(ml>0)&(p['Xsec-Wmin']>=0)&(p['Q2Grid-Min']>0)&(p['XGrid-Min']>0)&(p['XGrid-Min']<=1)&jnp.all(jnp.asarray(constants)>0)
    se=jnp.where(valid,e,1e5);sm=jnp.where(valid,m,.94);sq=jnp.where(valid,p['Q2Grid-Min'],1.)
    xmin=sq/2/se/sm;logspan=-jnp.log(xmin);x=jnp.exp(jnp.log(xmin)+logspan*b)
    s=born.s_invariant(sm,se);sr=x*s
    t=born.t_invariant(0.,ml,sr,a)
    sf=evaluate(spline,x)
    index=2 if abs(outgoing_pdg)+1==abs(probe_pdg) else 0
    matrix=born.matrix_elements(sr,t,0.,ml,constants=constants)[index]
    raw=jnp.pi/4/(sr-sm*sm)*sf*logspan
    supported=x>=p['XGrid-Min']
    if abs(outgoing_pdg)==211:
        supported &= jnp.sqrt(sr)>=p['Xsec-Wmin']
        raw *= 64.41/10.63
    raw *= jnp.maximum(0.,matrix)
    count=1 if assume_free_nucleon else target.Z if hit_pdg==2212 else target.A-target.Z
    value=jnp.where(supported,raw*count,0.)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~spline.valid,Status.MISSING_ASSET,jnp.where(~jnp.isfinite(value)|(value<0),Status.UNQUALIFIED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK))))
    boundary=(x==p['XGrid-Min'])|jnp.any(x==spline.x)
    if abs(outgoing_pdg)==211:boundary |= jnp.sqrt(sr)==p['Xsec-Wmin']
    grad=jnp.where(status>=Status.INVALID_INPUT,status,jnp.where(boundary,Status.UNDEFINED_DERIVATIVE,Status.UNQUALIFIED))
    return Prediction(jnp.where(valid,value,jnp.nan)[None],status[None],grad[None],jnp.full((1,),jnp.nan))
