"""Developing native PaisQELLambda differential cross section in Q².

Only the native hit-rest energy threshold is applied: the density does not
invent an angular/Q² support veto absent from Pais::ValidKinematics. Nuclear
multiplicity here is simple hit-species counting, not a nuclear momentum fold.
"""
import jax.numpy as jnp
from . import qel_strange_form_factors as ff
from ..core.contracts import Prediction,Status,Target,Current


def prediction(parameters,energy,q2,*,target,hit_pdg,probe_pdg,current,hyperon_pdg,
               hit_mass,hyperon_mass,lepton_mass,gf,assume_free_nucleon=False,
               elastic_model='BBA07',axial_model='Dipole',proton_mass=.938272081,
               neutron_mass=.939565413,pion_mass=.13957018,
               enhancement_parameters=None,enhancement_selection=None,
               elastic_isoscalar=False,elastic_kmax=4,axial_kmax=4,
               elastic_q4_limit=True,axial_q4_limit=True,threshold_mass=None,form_factor_energy=None):
    """Native dσ/dQ² in GeV^-4; explicit raw derivative qualification required."""
    if set(parameters)!={'CabibboAngle','form_factors'}:raise ValueError('Exact active Pais controls required')
    if not isinstance(target,Target):raise TypeError('Explicit target required')
    if hit_pdg not in (2212,2112) or hyperon_pdg not in ff.CHANNELS:raise NotImplementedError('Explicit native hit/hyperon channel required')
    if probe_pdg not in (-16,-14,-12,12,14,16) or current not in (Current.CC,Current.NC):raise NotImplementedError('Native weak neutrino/antineutrino branch required')
    if type(assume_free_nucleon) is not bool:raise TypeError('Free-nucleon selector is discrete')
    e=jnp.asarray(energy);q=jnp.asarray(q2);m=jnp.asarray(hit_mass);mr=jnp.asarray(hyperon_mass);ml=jnp.asarray(lepton_mass)
    threshold_mass = m if threshold_mass is None else jnp.asarray(threshold_mass)
    lab_energy = e if form_factor_energy is None else jnp.asarray(form_factor_energy)
    valid=jnp.isfinite(e)&(e>0)&jnp.isfinite(q)&jnp.isfinite(m)&(m>0)&jnp.isfinite(mr)&(mr>0)&jnp.isfinite(ml)&(ml>=0)&jnp.isfinite(gf)&(gf>0)&jnp.isfinite(parameters['CabibboAngle'])
    valid &= jnp.isfinite(threshold_mass)&(threshold_mass>0)&jnp.isfinite(lab_energy)&(lab_energy>0)
    qs=jnp.where(q>=0,q,0.);form=ff.form_factors(parameters['form_factors'],qs,m,hyperon_pdg=hyperon_pdg,elastic_model=elastic_model,axial_model=axial_model,proton_mass=proton_mass,neutron_mass=neutron_mass,pion_mass=pion_mass,enhancement_parameters=enhancement_parameters,enhancement_selection=enhancement_selection,energy=lab_energy,target_a=target.A,elastic_isoscalar=elastic_isoscalar,elastic_kmax=elastic_kmax,axial_kmax=axial_kmax,elastic_q4_limit=elastic_q4_limit,axial_q4_limit=axial_q4_limit)
    valid &= jnp.all(jnp.isfinite(form),axis=-1)
    f1,f2,fa=(form[...,i] for i in range(3));signed_q=-q;m2=m*m;v=(mr*mr-m2-signed_q)/(2*m);s=m2+2*m*e;u=m2+ml*ml+2*v*m-2*m*e
    plus=mr+m;minus=mr-m
    w1=(minus*minus-signed_q)/(4*m2)*(f1+f2)**2+(plus*plus-signed_q)/(4*m2)*fa*fa
    w2=fa*fa+(f1+f2-plus*f2/(2*m))**2-signed_q/m2*(f2/2)**2
    w3=2*fa*(f1+f2);sign=-1 if probe_pdg>0 else 1
    value=(gf*gf/(2*jnp.pi))*jnp.sin(parameters['CabibboAngle'])**2/(16*m2*e*e)*(-8*m2*signed_q*w1-4*(m2*v*v-signed_q)*w2-sign*2*(s-u)*signed_q*w3+(s-u)*(s-u)*w2)
    value=jnp.maximum(value,0.)
    # Literal native Target(PDG) uses ion encoding for Z/N; bare PDGs carry0.
    centers=(target.Z if hit_pdg==2212 else target.A-target.Z) if target.kind=='nucleus' else 0
    value=value*(1 if assume_free_nucleon else centers)
    process=(hyperon_pdg==3112 and hit_pdg==2112) or (hyperon_pdg in (3122,3212) and hit_pdg==2212)
    above=e>((mr+ml)**2-threshold_mass**2)/(2*threshold_mass)
    zero=~above|~jnp.asarray(process);value=jnp.where(zero,0.,value)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(zero,Status.PHYSICAL_ZERO,jnp.where(q<0,Status.UNSUPPORTED,jnp.where(~jnp.isfinite(value),Status.UNQUALIFIED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))))
    return Prediction(jnp.where(valid&(zero|(q>=0)),value,jnp.nan)[None],status[None],jnp.where(status<=Status.PHYSICAL_ZERO,Status.UNQUALIFIED,status)[None],jnp.full_like(value[None],jnp.nan))
