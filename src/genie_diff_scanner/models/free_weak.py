"""Free-nucleon weak QE kernels for pinned GENIE native Q² contracts.

Llewellyn-Smith CC uses LwlynSmithFFCC with explicitly selected elastic/axial
providers. Ahrens NC is its separate seven-parameter dipole construction.
No nuclear suppression, sampling, event-generation or native callbacks occur.
"""
from __future__ import annotations
import jax
import jax.numpy as jnp
import numpy as np
from .elastic_form_factors import elastic_form_factors,axial_form_factor,elastic_parameter_keys,axial_parameter_keys
from . import transverse_enhancement as te
from .qel_form_factors import Evaluation

FERMI_CONSTANT=1.16639e-5
CHARGED_PION_MASS=.13957018
NATIVE_Q2_MIN=1e-4
PROTON_MASS=.938272081
NEUTRON_MASS=.939565413
LEPTON_MASSES={12:.0005109989461,14:.1056583745,16:1.77686}
AHRENS_KEYS=('WeinbergAngle','EL-Axial-Eta','QEL-FA0','QEL-Ma','QEL-Mv','AnomMagnMoment-P','AnomMagnMoment-N')


def cc_parameter_keys(elastic_model='BBA07',axial_model='Dipole',kmax=4):
    # Duplicate parameter names are shared only for this resolved direct fixture.
    return tuple(dict.fromkeys(elastic_parameter_keys(elastic_model,kmax)+axial_parameter_keys(axial_model,kmax)+('CabibboAngle','QEL-CC-XSecScale')))


def weak_q2_limits(energy,initial_mass,final_mass,lepton_mass,*,q2_min=NATIVE_Q2_MIN):
    """Native InelQ2Lim_W including finite charged-lepton mass and Q² floor."""
    s=initial_mass**2+2*initial_mass*energy
    c=.5*(s-initial_mass**2)/s
    a=s+lepton_mass**2-final_mass**2
    discriminant=a*a-4*s*lepton_mass**2
    # Preserve the native clipped root without differentiating sqrt(0) on
    # the open, forbidden domain. The threshold itself has no asserted AD rule.
    b=jnp.where(discriminant>0,jnp.sqrt(jnp.where(discriminant>0,discriminant,1.)),0.)
    low=jnp.maximum(jnp.maximum(-lepton_mass**2+c*(a-b),0.),q2_min)
    high=jnp.maximum(-lepton_mass**2+c*(a+b),0.)
    # Native invalid ranges are (-1,-1); expose a separate validity predicate
    # rather than using negative values as an integration interval.
    threshold=jnp.maximum(0.,((final_mass+lepton_mass)**2-initial_mass**2)/(2*initial_mass))
    allowed=(energy>threshold)&(high>=low)
    return low,high,allowed


def ls_cc_form_factors(p,q2,initial_mass,*,elastic_model='BBA07',axial_model='Dipole',
                        energy=1.,target_a=1,kmax=4,q4_limit=True,pion_mass=CHARGED_PION_MASS,
                        elastic_options=None,axial_options=None,enhancement_parameters=None,
                        enhancement_selection=None):
    """Return [F1V,xiF2V,FA,Fp]; RunningMA takes lab energy and target A."""
    elastic = {'kmax': kmax, 'q4_limit': q4_limit, **(elastic_options or {})}
    axial = {'kmax': kmax, 'q4_limit': q4_limit, **(axial_options or {})}
    if (enhancement_parameters is None) != (enhancement_selection is None):
        raise ValueError('TE values and target selection must be supplied together')
    ge=elastic_form_factors(elastic_model,p,q2,initial_mass,**elastic)
    if enhancement_selection is not None:
        ge = te.apply(enhancement_parameters, enhancement_selection, ge, q2).values
    electric=ge[...,0]-ge[...,2];magnetic=ge[...,1]-ge[...,3]
    tau=q2/(4*initial_mass**2)
    f1=(electric+tau*magnetic)/(1+tau);f2=(magnetic-electric)/(1+tau)
    fa=axial_form_factor(axial_model,p,q2,energy=energy,target_a=target_a,**axial)
    fp=2*initial_mass**2*fa/(pion_mass**2+q2)
    return jnp.stack((f1,f2,fa,fp),axis=-1)


def _valid_inputs(p,energy,q2,initial_mass,final_mass,lepton_mass,q2_min,gf):
    return (jnp.isfinite(energy)&(energy>0)&jnp.isfinite(q2)&(q2>=0)
            &jnp.isfinite(initial_mass)&(initial_mass>0)&jnp.isfinite(final_mass)&(final_mass>0)
            &jnp.isfinite(lepton_mass)&(lepton_mass>=0)&jnp.isfinite(q2_min)&(q2_min>=0)
            &jnp.isfinite(gf)&(gf>0)&jnp.all(jnp.isfinite(jnp.stack(jax.tree.leaves(p)))))


def ls_q2_contraction(p, energy, q2, factors, *, probe_pdg, mass, lepton_mass, gf):
    """Historical native LS kPSQ2fE elementary contraction at fixed hit state."""
    f1,f2,fa,fp=jnp.moveaxis(factors,-1,0)
    m2=mass**2;l2=lepton_mass**2;r=-q2/m2;su=4*energy*mass-q2-l2
    a=.25*(l2+q2)/m2*((4-r)*fa**2-(4+r)*f1**2-r*f2**2*(1+.25*r)-4*r*f1*f2-l2/m2*((f1+f2)**2+(fa+2*fp)**2+(r-4)*fp**2))
    b=-r*fa*(f1+f2);c=.25*(fa**2+f1**2-.25*r*f2**2)
    sign=-1 if probe_pdg>0 else 1
    return m2*gf**2*jnp.cos(p['CabibboAngle'])**2/(8*jnp.pi*energy**2)*(a+sign*b*su/m2+c*su**2/m2**2)*p['QEL-CC-XSecScale']


def llewellyn_smith_cc(p,energy,q2,*,probe_pdg:int,hit_pdg:int,
                        initial_mass=None,final_mass=None,lepton_mass=None,
                        elastic_model='BBA07',axial_model='Dipole',kmax=4,q4_limit=True,
                        gf=FERMI_CONSTANT,pion_mass=CHARGED_PION_MASS,q2_min=NATIVE_Q2_MIN,
                        form_factors=None):
    """Native dσ/dQ² in GeV^-4 for allowed CC free-nucleon channels.

    Probe/current/target choices are static and fail explicitly if unsupported.
    Below-threshold/support values are physical zero; malformed numeric input is
    NaN. Scale precedes the native assume-free return and stays active here.
    """
    if form_factors is None and set(p)!=set(cc_parameter_keys(elastic_model,axial_model,kmax)):raise ValueError('CC parameter set must contain exactly its active dependencies')
    if abs(probe_pdg) not in LEPTON_MASSES:raise ValueError('Expected neutrino/antineutrino PDG 12,14,16')
    expected=2112 if probe_pdg>0 else 2212
    if hit_pdg!=expected:raise ValueError('CC QE requires neutrino-neutron or antineutrino-proton')
    if initial_mass is None:initial_mass=NEUTRON_MASS if hit_pdg==2112 else PROTON_MASS
    if final_mass is None:final_mass=PROTON_MASS if hit_pdg==2112 else NEUTRON_MASS
    if lepton_mass is None:lepton_mass=LEPTON_MASSES[abs(probe_pdg)]
    energy,q2=map(jnp.asarray,(energy,q2))
    if form_factors is None:
        factors=ls_cc_form_factors(p,q2,initial_mass,elastic_model=elastic_model,axial_model=axial_model,energy=energy,kmax=kmax,q4_limit=q4_limit,pion_mass=pion_mass)
    else:
        factors=form_factors(p,q2,lab_energy=energy,hit_mass=initial_mass,target_a=1)
        if isinstance(factors,Evaluation):factors=factors.values
    value=ls_q2_contraction(p,energy,q2,factors,probe_pdg=probe_pdg,mass=initial_mass,lepton_mass=lepton_mass,gf=gf)
    low,high,above=weak_q2_limits(energy,initial_mass,final_mass,lepton_mass,q2_min=q2_min)
    valid=_valid_inputs(p,energy,q2,initial_mass,final_mass,lepton_mass,q2_min,gf)&(p['QEL-CC-XSecScale']>=0)&jnp.isfinite(pion_mass)&(pion_mass>0)
    if form_factors is None and elastic_model=='BBA07':valid=valid&(p['AnomMagnMoment-P']!=0)
    return jnp.where(valid,jnp.where(above&(q2>=low)&(q2<=high),value,0.),jnp.nan)


def ahrens_contraction(p, energy, q2, *, probe_pdg, hit_pdg, mass, gf):
    """Elementary Ahrens factor at fixed hit-rest energy and PDG mass."""
    if set(p)!=set(AHRENS_KEYS):raise ValueError('NC parameter set must contain exactly its seven active dependencies')
    if abs(probe_pdg) not in LEPTON_MASSES:raise ValueError('Unsupported NC probe')
    if hit_pdg not in (2212,2112):raise ValueError('p/n hit required')
    sign=1 if probe_pdg>0 else -1;nucsign=1 if hit_pdg==2212 else -1
    sin2=jnp.sin(p['WeinbergAngle'])**2
    alpha=1-2*sin2;gamma=-.66666667*sin2  # exact native decimal, not -2/3
    dv=(1+q2/p['QEL-Mv']**2)**2;da=(1+q2/p['QEL-Ma']**2)**2
    ge0=1.5*gamma/dv;gm0=1.5*gamma*(p['AnomMagnMoment-P']+p['AnomMagnMoment-N'])/dv
    ge1=.5*alpha/dv;gm1=.5*alpha*(p['AnomMagnMoment-P']-p['AnomMagnMoment-N'])/dv
    ge=ge0+nucsign*ge1;gm=gm0+nucsign*gm1
    ga=nucsign*(-.5*p['QEL-FA0']*(1+nucsign*p['EL-Axial-Eta'])/da)
    tau=.25*q2/mass**2;fa=1-mass*tau/energy;fb=tau*(tau+1)*mass**2/energy**2
    a=ge**2/(1+tau)*(fa**2-fb);b=(ga**2+tau*gm**2/(1+tau))*(fa**2+fb)
    c=4*tau*(mass/energy)*gm*ga*fa
    return .5*gf**2/jnp.pi*(a+b+sign*c)


def ahrens_nc(p,energy,q2,*,probe_pdg:int,hit_pdg:int,mass=None,
              gf=FERMI_CONSTANT,q2_min=NATIVE_Q2_MIN):
    """Ahrens NC free dσ/dQ² (GeV^-4), all neutrino signs/flavors, p/n."""
    if mass is None:mass=PROTON_MASS if hit_pdg==2212 else NEUTRON_MASS
    energy,q2=map(jnp.asarray,(energy,q2))
    value=ahrens_contraction(p,energy,q2,probe_pdg=probe_pdg,hit_pdg=hit_pdg,mass=mass,gf=gf)
    low,high,above=weak_q2_limits(energy,mass,mass,0.,q2_min=q2_min)
    valid=_valid_inputs(p,energy,q2,mass,mass,0.,q2_min,gf)
    return jnp.where(valid,jnp.where(above&(q2>=low)&(q2<=high),value,0.),jnp.nan)


def transfer_panels(parameters, lower, width, provider):
    """Split transfer support at all live joins supplied by a resolved FF child."""
    if not hasattr(provider, 'transfer_boundaries'):
        return None
    joins = provider.transfer_boundaries(parameters)
    if not joins:
        return None
    upper = lower+width
    joins = jnp.asarray(joins)
    joins = jnp.where(joins <= lower, lower, jnp.where(joins >= upper, upper, joins))
    edges = jnp.sort(jnp.concatenate((jnp.array([lower, upper]), joins)))
    return edges[:-1], jnp.diff(edges)


def q2_integral(model,p,energy,*,probe_pdg,hit_pdg,order=64,q2_lower=None,q2_upper=None,coordinate="log_q2",**options):
    """Deterministic native-Q² density integral, distinct from NewQELXSec total.

    Log-Q² resolves low-Q² structure over broad high-energy intervals. A
    linear coordinate is retained for independent refinement. Both coordinate
    Jacobians and boundaries remain inside AD; no derivative is asserted at threshold or
    competing-boundary coincidences. XML scale/FF parameters remain live.
    """
    if order<2:raise ValueError('Quadrature order must be >=2')
    if coordinate not in ('log_q2','linear_q2'):raise ValueError('Unknown quadrature coordinate')
    if model=='LlewellynSmithCC':
        mi=options.get('initial_mass',NEUTRON_MASS if hit_pdg==2112 else PROTON_MASS)
        mf=options.get('final_mass',PROTON_MASS if hit_pdg==2112 else NEUTRON_MASS)
        ml=options.get('lepton_mass',LEPTON_MASSES.get(abs(probe_pdg),0.))
        fn=llewellyn_smith_cc
    elif model=='AhrensNC':
        mi=mf=options.get('mass',PROTON_MASS if hit_pdg==2212 else NEUTRON_MASS);ml=0.;fn=ahrens_nc
    else:raise ValueError('Unsupported weak free model')
    low,high,above=weak_q2_limits(energy,mi,mf,ml,q2_min=options.get('q2_min',NATIVE_Q2_MIN))
    if q2_lower is not None:low=jnp.maximum(low,q2_lower)
    if q2_upper is not None:high=jnp.minimum(high,q2_upper)
    width=jnp.where(above,jnp.maximum(high-low,0.),0.)
    x,w=np.polynomial.legendre.leggauss(order)

    def panel(coordinate_lower, span):
        if coordinate=="log_q2":
            safe_low=jnp.where(coordinate_lower>0,coordinate_lower,1.);log_width=jnp.log1p(span/safe_low)
            q=safe_low*jnp.exp(.5*log_width*(jnp.asarray(x)+1))
            weights=.5*log_width*jnp.asarray(w)*q
        else:
            q=coordinate_lower+.5*span*(jnp.asarray(x)+1);weights=.5*span*jnp.asarray(w)
        return jnp.dot(weights,fn(p,energy,q,probe_pdg=probe_pdg,hit_pdg=hit_pdg,**options))

    pieces=transfer_panels(p,low,width,options.get('form_factors'))
    value=panel(low,width) if pieces is None else jnp.sum(jax.vmap(panel)(*pieces))
    valid=_valid_inputs(p,energy,jnp.asarray(0.),mi,mf,ml,options.get('q2_min',NATIVE_Q2_MIN),options.get('gf',FERMI_CONSTANT))
    if coordinate=='log_q2':valid=valid&(low>0)
    if model=='LlewellynSmithCC':
        pion=options.get('pion_mass',CHARGED_PION_MASS)
        valid=valid&(p['QEL-CC-XSecScale']>=0)&jnp.isfinite(pion)&(pion>0)
        if options.get('form_factors') is None and options.get('elastic_model','BBA07')=='BBA07':
            valid=valid&(p['AnomMagnMoment-P']!=0)
    if q2_lower is not None:valid=valid&jnp.isfinite(q2_lower)
    if q2_upper is not None:valid=valid&jnp.isfinite(q2_upper)
    if q2_lower is not None and q2_upper is not None:valid=valid&(q2_lower<=q2_upper)
    return jnp.where(valid,jnp.where(width>0,value,0.),jnp.nan)
