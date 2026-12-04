"""Pinned Aivazis LO inclusive-charm density, with explicit PDF dependency."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Current
from .dis_structure import pdf_values,PDF_KEYS
from .inelastic_phase_space import Constants as PhaseSpace,dis_supported

KEYS=('Charm-Mass','CKM-Vcd','CKM-Vcs')


class Constants(NamedTuple):
    gf:float=1.16639e-5
    w_mass:float=80.385


class DensityAux(NamedTuple):
    support: object
    channel_active: object
    xi: object
    q2: object


def aivazis_dxy(grid,parameters,energy,x,y,*,target,hit_pdg,probe_pdg,current=Current.CC,
                mass,lepton_mass,nucleon_mass=None,pdf_model='GRV98LO',hit_quark=None,assume_free_nucleon=False,
                constants=Constants(),phase_space=PhaseSpace(),return_aux=False):
    """Native d²σ/dxdy in GeV^-2 for inclusive charm, with physical support.

    The native growing (1+Q²/MW²)² factor is preserved exactly. This is not a
    correction to that native formula. Quark-target contributions and the
    antineutrino valence removal follow the source's separate masks.
    """
    if current not in (Current.CC,Current.NC):raise ValueError('Charm requires a weak current')
    if probe_pdg not in (12,-12,14,-14,16,-16) or hit_pdg not in (2212,2112):raise ValueError('Neutrino/nucleon channel required')
    if target.kind=='electron':raise ValueError('Nuclear or nucleon target required')
    if pdf_model not in ('GRV98LO','BYPDF'):raise NotImplementedError('Unimplemented charm PDF backend')
    if set(parameters)!={'charm','pdf'} or set(parameters['charm'])!=set(KEYS):raise ValueError('Explicit charm/PDF parameter closure required')
    if set(parameters['pdf'])!=set(PDF_KEYS if pdf_model=='BYPDF' else ()):raise ValueError('Charm PDF parameter closure mismatch')
    if not isinstance(assume_free_nucleon,bool):raise ValueError('Free-nucleon selector is discrete')
    p=parameters['charm'];pdf=parameters['pdf'];e,x0,y0=map(jnp.asarray,(energy,x,y))
    # Target::HitNucMass is a PDG mass, distinct from HitNucP4.M used by
    # native support and the stored Q². Preserve both in off-shell fixtures.
    mn=(.938272081 if hit_pdg==2212 else .939565413) if nucleon_mass is None else nucleon_mass
    q20=2*mass*e*x0*y0
    w2=mass*mass+2*mass*e*y0*(1-x0);w=jnp.sqrt(jnp.maximum(w2,0.))
    support=dis_supported(e,mass,lepton_mass,w,q20,current=current,charm=True,constants=phase_space)&(x0>0)&(y0>0)
    # The native routine returns before PDF evaluation outside its support.
    # Keep traced inactive arithmetic finite, including under vmap/select.
    x,y=jnp.where(support,x0,.2),jnp.where(support,y0,.4)
    esafe=jnp.where(support,e,10.)
    q2=2*mn*esafe*x*y
    eta=1/(.5/x+jnp.sqrt(.25/(x*x)+mn*mn/q2))
    xi=eta*(1+p['Charm-Mass']**2/q2)
    active=(xi>0)&(xi<=1)&support&(current==Current.CC)
    safe_xi=jnp.where(active,xi,.5)
    safe_pdf={k:jnp.where(active,v,1. if k=='PDF-Q2min' else 0.) for k,v in pdf.items()}
    values=jax.lax.cond(active,lambda _:pdf_values(grid,safe_pdf,safe_xi,q2,pdf_model)/safe_xi,
                        lambda _:jnp.zeros(6,dtype=jnp.float64),None)
    uv,dv,us,ds,s,_=values
    if hit_pdg==2112:uv,dv,us,ds=dv,uv,ds,us
    quark_allowed=True
    if hit_quark is not None:
        if not isinstance(hit_quark,tuple) or len(hit_quark)!=2 or not isinstance(hit_quark[1],bool):raise ValueError('Discrete quark/sea pair required')
        if hit_quark not in ((2,False),(2,True),(-2,True),(1,False),(1,True),(-1,True),(3,True),(-3,True),(4,True),(-4,True)):
            raise ValueError('Unsupported quark/sea selection')
        q,sea=hit_quark
        quark_allowed=((q in (-1,-3) and sea) if probe_pdg<0 else (q==1 or (q==3 and sea)))
        dv=dv if q==1 and not sea else 0.
        ds=ds if q in (1,-1) and sea else 0.
        s=s if q in (3,-3) and sea else 0.
    if probe_pdg<0:dv=jnp.asarray(0.)
    cosh=(2-y)/y;sinh2=cosh*cosh-1
    gw2=(constants.gf/jnp.sqrt(2.)*(1+q2/constants.w_mass**2))**2
    kinematic=((1+cosh)/2)**2+.25*p['Charm-Mass']**2/q2*sinh2
    value=2*gw2*y*q2/jnp.pi*kinematic*(p['CKM-Vcd']**2*(dv+ds)+p['CKM-Vcs']**2*s)
    count=1 if assume_free_nucleon else target.Z if hit_pdg==2212 else target.A-target.Z
    finite=jnp.all(jnp.isfinite(jnp.asarray(tuple(p.values())+tuple(pdf.values())+tuple(constants)+tuple(phase_space))))
    valid=(finite&jnp.isfinite(e)&(e>0)&jnp.isfinite(x0)&(x0>=0)&(x0<=1)&jnp.isfinite(y0)&(y0>=0)&(y0<=1)
           &jnp.isfinite(mass)&(mass>0)&jnp.isfinite(lepton_mass)&(lepton_mass>=0)&(p['Charm-Mass']>0)
           &jnp.isfinite(mn)&(mn>0)
           &(constants.gf>0)&(constants.w_mass>0))
    if pdf_model=='BYPDF':valid&=pdf['PDF-Q2min']>0
    result=jnp.where(valid,jnp.where((current==Current.CC)&active&support&quark_allowed,value*count,0.),jnp.nan)
    if return_aux:
        return result,DensityAux(support,jnp.asarray(current==Current.CC and quark_allowed and count>0),xi,q2)
    return result
