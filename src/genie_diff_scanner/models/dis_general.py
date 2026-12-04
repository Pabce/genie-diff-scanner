"""Native QPM DIS cross section with explicit structure and charm dependencies.

Independent numerical expression of GENIE QPMDISPXSec by Costas Andreopoulos
and the GENIE Collaboration. Units are GeV^-2 per unit x per unit y.
"""
from typing import NamedTuple
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Current
from .dis_structure import structure_functions,PDF_KEYS
from .inelastic_phase_space import Constants as PhaseSpace,dis_supported,positive_sqrt
from .charm_dis import Constants as CharmConstants,aivazis_dxy,KEYS as CHARM_KEYS

KEYS=('DIS-CC-XSecScale','DIS-NC-XSecScale','DIS-EM-XSecScale','WeinbergAngle')

class Constants(NamedTuple):
    gf:float=1.16639e-5
    alpha:float=1/137.03599976
    w_mass:float=80.385
    z_mass:float=91.1876


class DensityAux(NamedTuple):
    support: object
    pre_clamp: object
    final_clamp: object
    charm: object


def qpm_dxy(grid,parameters,energy,x,y,*,target,hit_pdg,probe_pdg,current,mass,lepton_mass,nucleon_mass=None,
            model='BY',pdf_model='BYPDF',charm_pdf_model='GRV98LO',include_r=True,include_nuclear=True,
            use2016=False,charm_off=False,hit_quark=None,assume_free_nucleon=False,no_nuclear_correction=False,
            constants=Constants(),phase_space=PhaseSpace(),return_aux=False):
    """Native differential, including native NC scale and early free return.

    DIS-NC-XSecScale is present for registry closure but inactive in this pinned
    source: NC uses DIS-EM-XSecScale. Assume-free returns before all top-level
    scale factors and charm subtraction. General nuclear momentum folding is a
    separate operation; the density includes only the native algebraic factors.
    """
    if set(parameters)!={'xsec','structure','pdf','charm','charm_pdf'} or set(parameters['xsec'])!=set(KEYS):
        raise ValueError('Explicit cross-section, structure and charm consumer closure required')
    if charm_pdf_model not in ('GRV98LO','BYPDF'):raise NotImplementedError('Unsupported charm PDF backend')
    if set(parameters['charm'])!=set(CHARM_KEYS) or set(parameters['charm_pdf'])!=set(PDF_KEYS if charm_pdf_model=='BYPDF' else ()):
        raise ValueError('Charm consumer parameter closure mismatch')
    p=parameters['xsec'];e,x0,y0=map(jnp.asarray,(energy,x,y))
    mn=(.938272081 if hit_pdg==2212 else .939565413) if nucleon_mass is None else nucleon_mass
    q20=2*mass*e*x0*y0;w=positive_sqrt(mass*mass+2*mass*e*y0*(1-x0))
    support=dis_supported(e,mass,lepton_mass,w,q20,current=current,constants=phase_space)&(x0>0)&(y0>0)
    x,y=jnp.where(support,x0,.2),jnp.where(support,y0,.4);esafe=jnp.where(support,e,10.)
    q2=2*mass*esafe*x*y
    # Native support rejection precedes every structure lookup. Neutral finite
    # traced inputs prevent singular inactive model expressions leaking into AD.
    sf_parameters=dict(structure={k:jnp.where(support,v,1.) for k,v in parameters['structure'].items()},
        pdf={k:jnp.where(support,v,1. if k=='PDF-Q2min' else 0.) for k,v in parameters['pdf'].items()})
    sf=structure_functions(grid,sf_parameters,x,q2,
        target=target,hit_pdg=hit_pdg,probe_pdg=probe_pdg,current=current,model=model,pdf_model=pdf_model,
        include_r=include_r,include_nuclear=include_nuclear,use2016=use2016,charm_off=charm_off,
        hit_quark=hit_quark,assume_free_nucleon=assume_free_nucleon,no_nuclear_correction=no_nuclear_correction,mass=mass)
    # SF used the stored Q² defined with HitNucP4.M. QPMDISPXSec then
    # independently computes the propagator Q² using Target::HitNucMass (PDG).
    q2=2*mn*esafe*x*y
    if current==Current.EM:g2=constants.alpha**2*jnp.pi**2/(2*jnp.sin(p['WeinbergAngle'])**4*q2*q2)
    elif current==Current.CC:g2=constants.gf**2*constants.w_mass**4/(q2+constants.w_mass**2)**2
    elif current==Current.NC:g2=constants.gf**2*constants.z_mass**4/(q2+constants.z_mass**2)**2
    else:raise ValueError('EM/CC/NC required')
    sign=-1 if current==Current.CC and probe_pdg<0 else 1
    ml2=lepton_mass*lepton_mass;me=mn*esafe
    terms=jnp.stack((y*(x*y+ml2/(2*me)),1-y-mn*x*y/(2*esafe)-ml2/(4*esafe**2),
        sign*(x*y*(1-y/2)-y*ml2/(4*me)),x*y*ml2/(2*me)+ml2**2/(4*me**2),-ml2/(2*me)))
    pre_clamp=g2*me/jnp.pi*jnp.sum(terms*sf[:5])
    value=jnp.maximum(0.,pre_clamp)
    charm_aux=None
    final_clamp=None
    if not assume_free_nucleon:
        count=target.Z if hit_pdg==2212 else target.A-target.Z
        scale=p['DIS-CC-XSecScale'] if current==Current.CC else p['DIS-EM-XSecScale']
        value*=count*scale
        charm=0.
        if current==Current.CC:
            charm=aivazis_dxy(grid,dict(charm=parameters['charm'],pdf=parameters['charm_pdf']),e,x0,y0,
                target=target,hit_pdg=hit_pdg,probe_pdg=probe_pdg,current=current,mass=mass,lepton_mass=lepton_mass,nucleon_mass=mn,
                pdf_model=charm_pdf_model,hit_quark=hit_quark,constants=CharmConstants(constants.gf,constants.w_mass),phase_space=phase_space,
                return_aux=return_aux)
            if return_aux:charm,charm_aux=charm
        final_clamp=value-charm
        value=jnp.maximum(0.,final_clamp)
    finite=jnp.all(jnp.isfinite(jnp.asarray(tuple(v for consumer in parameters.values() for v in consumer.values())+tuple(constants)+tuple(phase_space))))
    valid=(finite&jnp.isfinite(e)&(e>0)&jnp.isfinite(x0)&(x0>=0)&(x0<=1)&jnp.isfinite(y0)&(y0>=0)&(y0<=1)
        &jnp.isfinite(mass)&(mass>0)&jnp.isfinite(lepton_mass)&(lepton_mass>=0)
        &jnp.isfinite(mn)&(mn>0)
        &(constants.gf>0)&(constants.alpha>0)&(constants.w_mass>0)&(constants.z_mass>0))
    valid&=(parameters['structure']['Charm-Mass']>0)&(parameters['structure']['PDF-Q2min']>0)&(parameters['structure']['LowQ2CutoffF1F2']>=0)&(parameters['charm']['Charm-Mass']>0)
    if pdf_model=='BYPDF':valid&=parameters['pdf']['PDF-Q2min']>0
    if charm_pdf_model=='BYPDF':valid&=parameters['charm_pdf']['PDF-Q2min']>0
    if current==Current.EM:valid&=jnp.sin(p['WeinbergAngle'])!=0
    result=jnp.where(valid,jnp.where(support,value,0.),jnp.nan)
    if return_aux:return result,DensityAux(support,pre_clamp,final_clamp,charm_aux)
    return result
