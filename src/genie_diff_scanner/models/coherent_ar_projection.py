"""Developing AR outgoing-lepton projection with live wave preparation.

The ordinary noncollinear current has azimuthal Fourier degree one around q;
its contraction has degree two. Three phase-shifted azimuth nodes are exact
on that chart. Polar quadrature and all derivatives remain unqualified here.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Status
from . import coherent_ar_prepared as prepared,coherent_ar_wrapper as wrapper
from .coherent_ar import _contract


class Result(NamedTuple):
    value: object
    value_status: object
    gradient_status: object
    numerical_error: object


def outgoing_density(energy,lepton_energy,lepton_cosine,*,mass_number,charge,
                     current,probe_sign,target_mass,lepton_mass,
                     direct_lepton_mass,pion_mass,geometry,constants,
                     electroweak,wrapper_constants,normalization_rule,polar_rule,
                     polar_mapping='linear',_prepared_fields=None):
    """Raw d²sigma/dEl/dcos(theta_l), GeV^-3 per nucleus.

    Every wavefield is rebuilt inside the differentiated graph. Rules use [0,1]
    nodes; the pion direction is integrated relative to q. Three azimuths are
    pi/6+2*pi*k/3, avoiding exact backward-beam special branches at interior
    polar nodes. This explicitly ordinary-chart projection is not native total.
    """
    if (type(mass_number) is not int or mass_number<2 or type(charge) is not int
            or not 0<=charge<=mass_number):raise ValueError('Integer nucleus required')
    if current not in ('CC','NC') or probe_sign not in (-1,1):raise ValueError('Weak signed current required')
    if polar_mapping not in ('linear','quadratic'):
        raise ValueError('Explicit linear or endpoint-clustered polar chart required')
    energy,lepton_energy,lepton_cosine=map(jnp.asarray,(energy,lepton_energy,lepton_cosine))
    nodes,weights=map(jnp.asarray,polar_rule)
    if nodes.ndim!=1 or nodes.size==0 or weights.shape!=nodes.shape:raise ValueError('One-dimensional matching polar rule required')
    norm_nodes,norm_weights=map(jnp.asarray,normalization_rule)
    if norm_nodes.ndim!=1 or norm_nodes.size==0 or norm_weights.shape!=norm_nodes.shape:raise ValueError('One-dimensional matching normalization rule required')
    inputs=(energy,lepton_energy,lepton_cosine,target_mass,lepton_mass,direct_lepton_mass,pion_mass,geometry,constants,electroweak,wrapper_constants,normalization_rule,polar_rule)
    valid=jnp.all(jnp.stack([jnp.all(jnp.isfinite(jnp.asarray(x))) for x in jax.tree_util.tree_leaves(inputs)]))
    valid &= ((energy>0)&(target_mass>0)&(lepton_mass>=0)&(direct_lepton_mass>=0)&(pion_mass>0)
              &(lepton_cosine>=-1)&(lepton_cosine<=1)&jnp.all((nodes>0)&(nodes<1))&jnp.all(weights>0))
    valid &= jnp.all((norm_nodes>=0)&(norm_nodes<=1))&jnp.all(norm_weights>0)
    valid &= jnp.all(jnp.asarray(constants.optical)>0)&jnp.all(jnp.asarray(wrapper_constants)>0)&(wrapper_constants.epsilon<.5)
    valid &= ((constants.axial_mass_nucleon_GeV>0)&(constants.vector_mass_nucleon_GeV>0)
              &(constants.axial_mass_delta_GeV>0)&(constants.vector_mass_delta_GeV>0)
              &(constants.pion_decay_constant>0)&(constants.ca5_b>0)
              &(geometry.radius>0)&(geometry.radius_max>0)&(geometry.diffuseness>=0)&(geometry.mean_radius_squared>=0))
    if current=='NC':valid &= (lepton_mass==0)&(direct_lepton_mass==0)
    theta=jnp.arccos(jnp.clip(lepton_cosine,-1.,1.))
    supported,*_=wrapper.support(energy,lepton_energy,theta,target_mass=target_mass,lepton_mass=lepton_mass,current=current,constants=wrapper_constants)
    hb=constants.optical.hbar;e=energy/hb;el=lepton_energy/hb;epi=e-el
    intrinsic=(el>=direct_lepton_mass)&(epi>=pion_mass)&(e>=direct_lepton_mass+pion_mass)
    regular=(el>direct_lepton_mass)&(epi>pion_mass)&(e>direct_lepton_mass+pion_mass)
    def calculate(_):
        kl=jnp.sqrt(el*el-direct_lepton_mass*direct_lepton_mass)
        pp=jnp.sqrt(epi*epi-pion_mass*pion_mass)
        q=jnp.asarray([epi,-kl*jnp.sqrt(1-lepton_cosine*lepton_cosine),0.,e-kl*lepton_cosine])
        qm=jnp.linalg.norm(q[1:]);qhat=q[1:]/qm;first=jnp.asarray([qhat[2],0.,-qhat[0]]);second=jnp.asarray([0.,1.,0.])
        lower=jnp.maximum(-1.,(qm*qm+pp*pp-(2/hb)**2)/(2*qm*pp))
        fields=_prepared_fields
        if fields is None:
            fields=prepared.prepare(epi,mass_number=mass_number,charge=charge,pion_mass=pion_mass,
                                    geometry=geometry,constants=constants,normalization_rule=normalization_rule)
        phis=jnp.pi/6+2*jnp.pi*jnp.arange(3)/3
        factor=.5*electroweak.gf_fermi_units**2
        if current=='CC':factor*=electroweak.cos_cabibbo**2
        factor=factor/8*kl*pp/e/(32*jnp.pi**4*jnp.pi)*electroweak.cm38_conversion/hb
        def at_u(u):
            def at_phi(phi):
                direction=u*qhat+jnp.sqrt(1-u*u)*(jnp.cos(phi)*first+jnp.sin(phi)*second)
                pion=jnp.concatenate((jnp.asarray([epi]),pp*direction))
                value=prepared.hadronic_current(q,pion,fields,mass_number=mass_number,charge=charge,pion_mass=pion_mass,
                                                geometry=geometry,constants=constants,normalization_rule=normalization_rule,current=current)
                return _contract(value,q,e,probe_sign=probe_sign)
            return jnp.sum(jax.lax.map(at_phi,phis))*(2*jnp.pi/3)*factor
        def integrate(_):
            # Direct/crossed Delta propagators change formula at s=(mn+mpi)^2.
            # These physical interfaces move with the supplied point/constants.
            mn=constants.optical.nucleon_mass
            roots=(4*((mn+jnp.asarray([epi,-epi]))**2-(mn+pion_mass)**2)-qm*qm-pp*pp)/(2*qm*pp)
            inside=jnp.where((roots>lower)&(roots<1),roots,1.)
            edges=jnp.sort(jnp.concatenate((jnp.asarray([lower,1.]),inside)),stable=True)
            def panel(bounds):
                left,right=bounds
                def nonempty(_):
                    if polar_mapping=='quadratic':
                        width=right-left
                        u=right-width*nodes**2
                        return jnp.sum(jax.lax.map(at_u,u)*weights*(2*width*nodes))
                    u=left+(right-left)*nodes
                    return jnp.sum(jax.lax.map(at_u,u)*weights)*(right-left)
                return jax.lax.cond(right>left,nonempty,lambda _:jnp.asarray(0.),operand=None)
            integral=jnp.sum(jax.lax.map(panel,jnp.stack((edges[:-1],edges[1:]),axis=-1)))
            return integral*(2*jnp.pi)*(1e-38*wrapper_constants.cm2)
        return jax.lax.cond(lower<1,integrate,lambda _:jnp.asarray(0.),operand=None)
    value=jax.lax.cond(valid&supported&regular,calculate,lambda _:jnp.asarray(0.),operand=None)
    status=jnp.where(~valid,Status.INVALID_INPUT,
                      jnp.where(~supported|~intrinsic,Status.PHYSICAL_ZERO,
                      jnp.where(~regular,Status.UNQUALIFIED,
                      jnp.where(jnp.isfinite(value),jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK),Status.UNQUALIFIED))))
    return Result(jnp.where(status<=Status.PHYSICAL_ZERO,value,jnp.nan),status,
                  jnp.where(status<=Status.PHYSICAL_ZERO,Status.UNQUALIFIED,status),jnp.asarray(jnp.nan))
