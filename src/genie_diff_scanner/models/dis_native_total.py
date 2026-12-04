"""Explicit density used by the fresh native DISXSec total integration path.

GENIE copies the interaction (clearing transient control bits), sets skip-process
and no-nuclear-correction, and evaluates QPM. Its nested charm provider consequently
also accepts EM. This compatibility profile is separate from direct QPM densities;
it does not implement native spline caches or qualify a numerical total.
"""
import jax
import jax.numpy as jnp
from genie_diff_scanner.core import Current
from . import charm_dis,dis_general,dis_structure,inelastic_phase_space as phase


def _em_charm(grid,parameters,energy,x,y,*,target,hit_pdg,mass,lepton_mass,nucleon_mass,
              pdf_model,hit_quark,constants,phase_space,return_aux=False):
    """Native Aivazis arithmetic after EM process validation is skipped."""
    p=parameters['charm'];pdf=parameters['charm_pdf']
    e,x0,y0=map(jnp.asarray,(energy,x,y));stored_q=2*mass*e*x0*y0
    w=phase.positive_sqrt(mass*mass+2*mass*e*y0*(1-x0))
    support=phase.dis_supported(e,mass,lepton_mass,w,stored_q,current=Current.EM,charm=True,constants=phase_space)&(x0>0)&(y0>0)
    x,y=jnp.where(support,x0,.2),jnp.where(support,y0,.4);esafe=jnp.where(support,e,10.)
    q2=2*nucleon_mass*esafe*x*y
    eta=1/(.5/x+jnp.sqrt(.25/(x*x)+nucleon_mass*nucleon_mass/q2))
    xi=eta*(1+p['Charm-Mass']**2/q2);active=support&(xi>0)&(xi<=1)
    sx=jnp.where(active,xi,.5)
    safe_pdf={k:jnp.where(active,v,1. if k=='PDF-Q2min' else 0.) for k,v in pdf.items()}
    values=jax.lax.cond(active,lambda _:dis_structure.pdf_values(grid,safe_pdf,sx,q2,pdf_model)/sx,
                        lambda _:jnp.zeros(6,dtype=jnp.float64),None)
    uv,dv,us,ds,s,_=values
    if hit_pdg==2112:dv,ds=uv,us
    # Neither sign of a charged-lepton probe is IsAntiNeutrino: retain valence.
    # With a hit quark specified only the source's component masks apply.
    if hit_quark is not None:
        q,sea=hit_quark
        dv=dv if q==1 and not sea else 0.
        ds=ds if q in (1,-1) and sea else 0.
        s=s if q in (3,-3) and sea else 0.
    cosh=(2-y)/y;sinh2=cosh*cosh-1
    gw2=(constants.gf/jnp.sqrt(2.)*(1+q2/constants.w_mass**2))**2
    rate=2*gw2*y*q2/jnp.pi*(((1+cosh)/2)**2+.25*p['Charm-Mass']**2/q2*sinh2)
    count=target.Z if hit_pdg==2212 else target.A-target.Z
    value=jnp.where(active,rate*(p['CKM-Vcd']**2*(dv+ds)+p['CKM-Vcs']**2*s)*count,0.)
    if return_aux:
        channel=(count>0)&em_charm_channel(hit_quark)
        return value,charm_dis.DensityAux(support,channel,xi,q2)
    return value


def em_charm_channel(hit_quark):
    """Explicit flavors retained after the native fresh-owner skip-process bit."""
    return hit_quark is None or hit_quark==(1,False) or (hit_quark[1] and hit_quark[0] in (1,-1,3,-3))


def qpm_fresh_integrand(grid,parameters,energy,x,y,*,target,hit_pdg,probe_pdg,current,
                        mass,lepton_mass,nucleon_mass=None,model='BY',pdf_model='BYPDF',
                        charm_pdf_model='GRV98LO',include_r=True,include_nuclear=True,
                        use2016=False,charm_off=False,hit_quark=None,
                        constants=dis_general.Constants(),phase_space=phase.Constants(),return_aux=False):
    """d²σ/dxdy under fresh native total flags, GeV^-2 per target nucleus.

    No assume-free/no-nuclear input flags are accepted: the fresh native path
    discards caller transient bits then sets its own pair. This function does
    not represent a normal EM charm-production channel.
    """
    mn=(.938272081 if hit_pdg==2212 else .939565413) if nucleon_mass is None else nucleon_mass
    options=dict(target=target,hit_pdg=hit_pdg,probe_pdg=probe_pdg,current=current,mass=mass,
        lepton_mass=lepton_mass,nucleon_mass=mn,model=model,pdf_model=pdf_model,charm_pdf_model=charm_pdf_model,
        include_r=include_r,include_nuclear=include_nuclear,use2016=use2016,charm_off=charm_off,
        hit_quark=hit_quark,constants=constants,phase_space=phase_space,no_nuclear_correction=True)
    if current!=Current.EM:
        return dis_general.qpm_dxy(grid,parameters,energy,x,y,return_aux=return_aux,**options)
    # Use the pre-scale/pre-subtraction return to preserve the final clamp even
    # for signed XML changes; subtracting from an already clamped rate is wrong.
    bare=dis_general.qpm_dxy(grid,parameters,energy,x,y,assume_free_nucleon=True,return_aux=return_aux,**options)
    count=target.Z if hit_pdg==2212 else target.A-target.Z
    charm=_em_charm(grid,parameters,energy,x,y,target=target,hit_pdg=hit_pdg,mass=mass,
        lepton_mass=lepton_mass,nucleon_mass=mn,pdf_model=charm_pdf_model,hit_quark=hit_quark,
        constants=constants,phase_space=phase_space,return_aux=return_aux)
    if return_aux:
        bare,base=bare
        charm,aux=charm
    final=bare*count*parameters['xsec']['DIS-EM-XSecScale']-charm
    value=jnp.maximum(0.,final)
    if return_aux:
        return value,dis_general.DensityAux(base.support,base.pre_clamp,final,aux)
    return value
