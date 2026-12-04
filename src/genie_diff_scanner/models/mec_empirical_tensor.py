"""Developing normal empirical CC/EM rates with live SuSAv2 child projections.

This explicit numerical profile integrates the owning tensor density over the
MECXSec lepton rectangle. It does not reproduce literal VEGAS/MISER draws or
cached total splines. The normal empirical parent remains distinct from its
unnormalized differential shape and its reweighting integral.
"""
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Prediction,Status,Target
from . import mec_empirical,qel_susav2_general as susa,qel_tensor_totals


def normal_total(parameters,tensors,profiles,energy,rule,*,cluster,
                 incident_mass,final_mass,proton_mass,neutron_mass,
                 alpha=1/137.03599976,fermi_constant=1.16639e-5):
    """Raw GeV^-2 normal-parent composition, with every required child live.

    ``parameters`` has distinct ``empirical`` and ``qe`` dictionaries; the QE
    dictionary contains all selected SuSAv2 controls plus live NSV-Q3Max. The
    native nuclear Hybrid/SuSAv2-QEL default branch selects this one shared QE
    consumer. Supply one native-sign CC profile or proton then neutron EM
    profiles for the same nucleus/probe. This bounded dispatcher choice must
    be verified against the caller's resolved native registry, not inferred as
    full tune qualification. Free-ion alternatives are outside this profile.

    Each child receives its actual species tensor; the EM proton and neutron
    assets are separate. Both EM children already include their native hit-species multiplicity.
    The parent additionally uses (Z*child_p+N*child_n)/A, literally. Required
    children are evaluated even when a parent pair fraction happens to vanish.
    Raw rule errors are unknown; neither child nor parent gets a convergence
    or derivative certificate from this function.
    """
    if set(parameters)!={'empirical','qe'}:
        raise ValueError('Distinct empirical and selected QE parameter consumers required')
    if not isinstance(profiles,tuple) or not profiles or any(not isinstance(p,susa.Profile) for p in profiles):
        raise TypeError('Explicit tuple of named SuSAv2 profiles required')
    if not isinstance(tensors,tuple) or len(tensors)!=len(profiles):
        raise ValueError('One explicit species tensor per required child profile is mandatory')
    first=profiles[0];target=Target(first.target.pdg,first.target.a,first.target.z)
    if any((p.target.pdg,p.probe)!=(first.target.pdg,first.probe) for p in profiles):
        raise ValueError('Every required child must have the same nuclear target and probe')
    if first.em:
        if len(profiles)!=2 or tuple(p.hit for p in profiles)!=(2212,2112):
            raise ValueError('EM requires proton then neutron child profiles')
        # A single native algorithm consumer has one table/shift selection.
        if any((p.table_name,p.kf_target_pdg,p.kf_reference_pdg,p.qvalue_shifter,p.reference_q_value)!=
               (first.table_name,first.kf_target_pdg,first.kf_reference_pdg,first.qvalue_shifter,first.reference_q_value)
               for p in profiles):
            raise ValueError('The selected shared QE consumer must retain one configuration')
        current='EM'
    else:
        if len(profiles)!=1 or first.hit!=(2112 if first.probe>0 else 2212):
            raise ValueError('CC requires its native selected hit species only')
        current='CC'
    parent=mec_empirical.rate_factor(parameters['empirical'],target=target,
        probe=first.probe,current=current,cluster=cluster)
    children=[]
    for tensor,profile in zip(tensors,profiles):
        hit_mass=proton_mass if profile.hit==2212 else neutron_mass
        recoil_mass=hit_mass if current=='EM' else neutron_mass if profile.hit==2212 else proton_mass
        child=qel_tensor_totals.integral(tensor,profile,parameters['qe'],energy,rule,
            incident_mass=incident_mass,final_mass=final_mass,hit_mass=hit_mass,
            recoil_mass=recoil_mass,alpha=alpha,fermi_constant=fermi_constant)
        if child.values.shape!=(1,):raise ValueError('Scalar child integral with leading component axis required')
        children.append(child)
    child_value=children[0].values[0]
    if current=='EM':child_value=(target.Z*child_value+(target.A-target.Z)*children[1].values[0])/target.A
    value=parent.value*child_value
    statuses=jnp.stack([parent.value_status]+[c.value_status[0] for c in children])
    status=jnp.max(statuses)
    invalid=jnp.any(statuses==Status.INVALID_INPUT)
    status=jnp.where((status<=Status.PHYSICAL_ZERO)&(~jnp.isfinite(value)|(value<0)),Status.UNQUALIFIED,status)
    status=jnp.where(invalid,Status.INVALID_INPUT,status)
    status=jnp.where(status<=Status.PHYSICAL_ZERO,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK),status)
    value=jnp.where(invalid,jnp.nan,value)
    return Prediction(value[None],status[None],
        jnp.where(status<=Status.PHYSICAL_ZERO,Status.UNQUALIFIED,status)[None],jnp.asarray([jnp.nan]))
