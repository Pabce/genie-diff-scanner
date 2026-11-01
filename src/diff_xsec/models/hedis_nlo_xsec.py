"""Developing HEDIS channel NLO correction with live LO/NLO table graphs.

Native HEDIS rescales each positive LO quark-channel contraction by the
positive nucleon NLO/LO ratio. It does not distribute NLO components as
independent quark channels. No density, derivative or observable certificate
is supplied by this raw composition module.
"""
from typing import NamedTuple
import jax.numpy as jnp
from . import hedis_lo, hedis_lo_xsec as lo_xsec, hedis_nlo_massless as nlo
from . import inelastic_phase_space as phase
from ..core.contracts import Prediction, Status

KEYS=lo_xsec.KEYS


class Tables(NamedTuple):
    quark_lo: object
    nucleon_lo: object
    nucleon_nlo: object
    value_status: object
    gradient_status: object


def _lo_multigrid(parameters,pdf,channel_list,*,nx,nq2,threshold,serialization,constants):
    """Use the qualified single-block algebra and native upper-block selection.

    Native LO HEDIS clamps the PDF query to its global bounds; constructing each
    block with that same algebra and selecting the current/higher block gives
    the same global-clamp profile. This differs from the strict NLO PDF query.
    """
    if not pdf.blocks:raise ValueError('At least one PDF block required')
    tables=[hedis_lo.structure_tables(parameters,block,channel_list,nx=nx,nq2=nq2,
             threshold=threshold,serialization=serialization,constants=constants) for block in pdf.blocks]
    value=tables[0].values;defined=tables[0].defined
    for block,table in zip(pdf.blocks[1:],tables[1:]):
        value=jnp.where((table.q2>=block.q2[0])[None,:,None,None],table.values,value)
        defined &= table.defined
    return hedis_lo.Tables(tables[0].x,tables[0].q2,value,defined)


def build_tables(parameters,pdf,alpha,channel_list,topology,*,nlo_constants,
                 nx=8,nq2=8,threshold=1,serialization='continuous',
                 nlo_profile,order=64,constants=hedis_lo.Constants()):
    """Build all LO quark channels and one matching live NLO nucleon table."""
    if set(parameters)!=set(KEYS):raise ValueError('Complete seventeen-control HEDIS closure required')
    if not channel_list:raise ValueError('Complete native quark-channel list required')
    first=channel_list[0]
    expected=hedis_lo.channels(first.current,first.probe,first.hit)
    if tuple(channel_list)!=expected:raise ValueError('Complete ordered channel list for one current/sign/nucleon required')
    p={k:parameters[k] for k in hedis_lo.KEYS}
    lo=_lo_multigrid(p,pdf,channel_list,nx=nx,nq2=nq2,threshold=threshold,
                    serialization=serialization,constants=constants)
    # Native constructs the nucleon LO table by summing channel SFs, then
    # contracts and clips it. Summing clipped channel contractions is different.
    total=jnp.zeros_like(lo.values[0])
    for value in lo.values:total=total+value
    lo_total=hedis_lo.Tables(lo.x,lo.q2,total[None,...],lo.defined)
    nl=nlo.structure_tables(p,pdf,alpha,topology,constants=nlo_constants,
          current=first.current,target='proton' if first.hit==2212 else 'neutron',
          probe_sign=1 if first.probe>0 else -1,profile=nlo_profile,nx=nx,nq2=nq2,
          order=order,serialization=serialization)
    status=jnp.where(~lo.defined,Status.INVALID_INPUT,jnp.max(nl.value_status))
    nlo_table=hedis_lo.Tables(nl.x,nl.q2,nl.values[None,...],status==Status.OK)
    return Tables(lo,lo_total,nlo_table,status,jnp.max(nl.gradient_status))


def from_tables(parameters,tables,channel_list,channel_index,energy,x,q2,*,target,
                lepton_mass,mass_terms=True,assume_free_nucleon=False,
                constants=hedis_lo.Constants(),fermi_constant=lo_xsec.FERMI_CONSTANT,
                phase_space=phase.Constants()):
    """One native quark-channel density in dx dQ², GeV^-4 per target.

    Low-level supplied tables must carry their matching parameter and ordered
    channel construction identity. Use prediction() to rebuild them inside AD.
    Failed table construction remains a failure even outside point support.
    """
    lo_xsec._check_target(target)
    if set(parameters)!=set(KEYS):raise ValueError('Complete seventeen-control HEDIS closure required')
    if not channel_list or tuple(channel_list)!=hedis_lo.channels(channel_list[0].current,channel_list[0].probe,channel_list[0].hit):raise ValueError('Complete ordered native channel list required')
    if type(channel_index) is not int or not 0<=channel_index<len(channel_list):raise ValueError('Static valid channel index required')
    if tables.quark_lo.values.shape[0]!=len(channel_list):raise ValueError('LO table/channel count differs')
    if not isinstance(assume_free_nucleon,bool):raise ValueError('Assume-free bit is discrete')
    channel=channel_list[channel_index];e,x,q2=map(jnp.asarray,(energy,x,q2));p=parameters
    mass=constants.proton_mass if channel.hit==2212 else constants.neutron_mass
    valid=(jnp.all(jnp.isfinite(jnp.asarray(tuple(p.values()))))&jnp.isfinite(e)&(e>0)
           &jnp.isfinite(x)&(x>=0)&(x<=1)&jnp.isfinite(q2)&(q2>=0)
           &jnp.isfinite(lepton_mass)&(lepton_mass>=0)&jnp.isfinite(mass)&(mass>0)
           &jnp.isfinite(fermi_constant)&(fermi_constant>0)&(p['MassW']>0)&(p['MassZ']>0)
           &jnp.all(jnp.isfinite(jnp.asarray(tuple(phase_space))))
           &((p['Rho']!=1) if channel.current=='NC' else True))
    table_defined=tables.quark_lo.defined&tables.nucleon_lo.defined&tables.nucleon_nlo.defined
    construction_status=jnp.where(tables.value_status!=Status.OK,tables.value_status,
                                  jnp.where(table_defined,Status.OK,Status.INVALID_INPUT))
    supported=lo_xsec._supported(p,channel,e,x,q2,lepton_mass,constants,phase_space)
    active=valid&supported&(construction_status==Status.OK)
    xs=jnp.where(active,x,.2);qs=jnp.where(active,q2,10.);es=jnp.where(active,e,10000.)
    y=qs/(2*mass*es*xs)
    quark_sf=hedis_lo.evaluate_tables(tables.quark_lo,xs,qs)[...,channel_index,:]
    lo_sf=hedis_lo.evaluate_tables(tables.nucleon_lo,xs,qs)[...,0,:]
    nlo_sf=hedis_lo.evaluate_tables(tables.nucleon_nlo,xs,qs)[...,0,:]
    contract=lambda sf:lo_xsec.contraction(sf,xs,y,es,mass,lepton_mass,mass_terms=mass_terms)
    value=contract(quark_sf);lo=contract(lo_sf);higher=contract(nlo_sf)
    ratio=higher/jnp.where(lo>0,lo,1.)
    value=jnp.where((value>0)&(lo>0),value*ratio,value)
    boson=p['MassW'] if channel.current=='CC' else p['MassZ']
    prop=boson**2/(qs+boson**2)
    if channel.current=='NC':prop/=jnp.where(p['Rho']!=1,1-p['Rho'],1.)
    value*=fermi_constant**2/(2*jnp.pi*xs)*prop**2
    if not assume_free_nucleon:value*=target.Z if channel.hit==2212 else target.A-target.Z
    value=jnp.where(supported,value,0.)
    status=jnp.where(~valid,Status.INVALID_INPUT,
              jnp.where(construction_status!=Status.OK,construction_status,
              jnp.where(jnp.isfinite(value),jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK),Status.UNQUALIFIED)))
    value=jnp.where(status<=Status.PHYSICAL_ZERO,value,jnp.nan)
    singular=(channel.current=='NC')&(p['Rho']==0)&active
    gradient=jnp.where(status>Status.PHYSICAL_ZERO,status,
                  jnp.where(singular,Status.UNDEFINED_DERIVATIVE,tables.gradient_status))
    return Prediction(value[None,...],status[None,...],gradient[None,...],jnp.full_like(value[None,...],jnp.nan))


def prediction(parameters,pdf,alpha,channel,topology,energy,x,q2,*,nlo_constants,
               nx=8,nq2=8,threshold=1,serialization='continuous',nlo_profile,
               order=64,constants=hedis_lo.Constants(),**options):
    """Build all live dependencies and evaluate one required channel."""
    channels=hedis_lo.channels(channel.current,channel.probe,channel.hit)
    if channel not in channels:raise ValueError('Invalid HEDIS channel')
    tables=build_tables(parameters,pdf,alpha,channels,topology,nlo_constants=nlo_constants,
            nx=nx,nq2=nq2,threshold=threshold,serialization=serialization,
            nlo_profile=nlo_profile,order=order,constants=constants)
    return from_tables(parameters,tables,channels,channels.index(channel),energy,x,q2,
                       constants=constants,**options)
