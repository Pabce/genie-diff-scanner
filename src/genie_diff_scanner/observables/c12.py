"""Complete provisional G21 C12 point prediction with component acceptance.

All four components are per nucleus, nb/(GeV unit cosine). This is a point
spectrum, not an energy/angle-bin average. See docs/NUCLEAR_RES_DIS.md.
"""
from pathlib import Path
from typing import NamedTuple
import jax
import jax.numpy as jnp
from genie_diff_scanner.assets.grv98 import load as load_pdf
from genie_diff_scanner.models import qe_c12,mec_c12,tensor_em,nuclear_parameters
from genie_diff_scanner.observables import inelastic_c12

CHANNELS=('QE','MEC','RES','DIS')
INITIAL_FIT=('DIS-EM-XSecScale','NRB-EM-XSecScale','RES-EM-XSecScale',
             'RES-Mv','RES-Omega','Wcut','QEL-EM-XSecScale','MEC-EM-XSecScale')


class Model(NamedTuple):
    qe: object
    mec: object
    pdf: object


class Parameters(NamedTuple):
    inelastic: inelastic_c12.Parameters = inelastic_c12.Parameters()
    qe_scale: float = 1.
    mec_scale: float = 1.
    carbon_removal_energy: float = .02


class Result(NamedTuple):
    components: jax.Array
    statuses: jax.Array
    errors: jax.Array

    @property
    def total(self):
        # A tensor knot has a valid value even when some derivatives are
        # nonsmooth. Invalid/nonconverged values must never enter a total.
        good=(self.statuses==tensor_em.OK)|(self.statuses==tensor_em.NONSMOOTH)
        return jnp.where(jnp.all(good),jnp.sum(self.components),jnp.nan)


class JacobianResult(NamedTuple):
    prediction: Result
    jacobian: object
    gradient_error: object


def load(tensor_dir,pdf_path,*,qe_asset_policy='strict'):
    d=Path(tensor_dir)
    qe,qa=qe_c12.load_c12(d/'SuSAv2_1000060120_QE_EM_proton.dat',d/'SuSAv2_1000060120_QE_EM_neutron.dat',asset_policy=qe_asset_policy)
    mec,ma=mec_c12.load_c12(d/'SuSAv2_1000060120_MEC_EM.dat')
    return Model(qe,mec,load_pdf(pdf_path)),qa+ma


def _tensors(model,p,e,ep,cosine):
    c=p.inelastic.common
    tp=tensor_em.Parameters(p.qe_scale,p.carbon_removal_energy,c.alpha,c.electron_mass,c.q2_min)
    qe=qe_c12.density(model.qe,tp,e,ep,cosine)
    mec=mec_c12.density(model.mec,tp._replace(scale=p.mec_scale),e,ep,cosine)
    return jnp.stack([qe.total,mec.total]),jnp.stack([qe.status,mec.status])


def density(model,p,e,ep,cosine,rule,refined_rule,rtol=2e-4,atol=1e-7,join_mode='scanner_cached'):
    values,statuses=_tensors(model,p,e,ep,cosine)
    result=inelastic_c12.checked_density(model.pdf,p.inelastic,e,ep,cosine,rule,refined_rule,rtol,atol,join_mode)
    return Result(jnp.concatenate([values,result.prediction.channels]),
                  jnp.concatenate([statuses,jnp.repeat(result.prediction.status,2)]),
                  jnp.concatenate([jnp.zeros(2),result.value_error]))


def get(p,name):
    mapping={'QEL-EM-XSecScale':'qe_scale','MEC-EM-XSecScale':'mec_scale',
             'RFG-NucRemovalE@Pdg=1000060120':'carbon_removal_energy'}
    if name in mapping:return getattr(p,mapping[name])
    if name in ('qe_scale','mec_scale','carbon_removal_energy'):return getattr(p,name)
    return nuclear_parameters.get(p.inelastic,name.removeprefix('inelastic.'))


def replace(p,name,value):
    mapping={'QEL-EM-XSecScale':'qe_scale','MEC-EM-XSecScale':'mec_scale',
             'RFG-NucRemovalE@Pdg=1000060120':'carbon_removal_energy'}
    name=mapping.get(name,name)
    if name in ('qe_scale','mec_scale','carbon_removal_energy'):return p._replace(**{name:value})
    return p._replace(inelastic=nuclear_parameters.replace(p.inelastic,name.removeprefix('inelastic.'),value))


def value_and_jacobian(model,p,e,ep,cosine,rule,refined_rule,*,parameter_names=None,
                       rtol=2e-4,atol=1e-6,join_mode='scanner_cached'):
    """Every component's values and requested derivatives must pass refinement.

    None requests the entire 100-input tree; select INITIAL_FIT explicitly for
    the eight-parameter benchmark. Shared alpha, mass, Q2 cut and removal energy
    are routed to every applicable component rather than copied fit variables.
    """
    prediction=density(model,p,e,ep,cosine,rule,refined_rule,rtol,atol,join_mode)
    if parameter_names is None:theta=p;unpack=lambda x:x
    else:
        if not parameter_names or len(set(parameter_names))!=len(parameter_names):raise ValueError('Select unique parameter names')
        theta=jnp.array([get(p,n) for n in parameter_names])
        def unpack(t):
            pp=p
            for n,v in zip(parameter_names,t):pp=replace(pp,n,v)
            return pp
    def values(t,r):
        pp=unpack(t);tv,_=_tensors(model,pp,e,ep,cosine)
        return jnp.concatenate([tv,inelastic_c12.integral(model.pdf,pp.inelastic,e,ep,cosine,r,join_mode)])
    ga=jax.jacrev(values)(theta,rule);gb=jax.jacrev(values)(theta,refined_rule)
    error=jax.tree.map(lambda a,b:jnp.abs(a-b),ga,gb)
    good=jnp.ones(4,dtype=bool)
    for err,g in zip(jax.tree.leaves(error),jax.tree.leaves(gb)):
        axes=tuple(range(1,g.ndim));good&=jnp.all(jnp.isfinite(g)&(err<=atol+rtol*jnp.abs(g)),axis=axes)
    pdf_variation=parameter_names is None or any(n.removeprefix('inelastic.') in ('PDF-Q2min','dis.pdf_q2_min') for n in parameter_names)
    ns=inelastic_c12.nonsmooth(p.inelastic,e,ep,cosine,join_mode,include_pdf_floor=pdf_variation)
    status=jnp.where((prediction.statuses==tensor_em.OK)&~good,tensor_em.NONCONVERGED,prediction.statuses)
    if parameter_names is not None:
        names={n.removeprefix('inelastic.') for n in parameter_names}
        coordinates={'common.electron_mass','common.q2_min','EM-Q2-min'}
        if not names.intersection(coordinates):
            status=status.at[0].set(jnp.where(status[0]==tensor_em.NONSMOOTH,tensor_em.OK,status[0]))
            if not names.intersection({'carbon_removal_energy','RFG-NucRemovalE@Pdg=1000060120'}):
                status=status.at[1].set(jnp.where(status[1]==tensor_em.NONSMOOTH,tensor_em.OK,status[1]))
        # Even scale-only knot derivatives still need the numerical/finite gate.
        status=jnp.where((status==tensor_em.OK)&~good,tensor_em.NONCONVERGED,status)
    status=status.at[2:].set(jnp.where((status[2:]==tensor_em.OK)&ns,tensor_em.NONSMOOTH,status[2:]))
    prediction=prediction._replace(statuses=status)
    # Any failed/undefined component derivative invalidates the joint Jacobian.
    jac=jax.tree.map(lambda x:jnp.where(jnp.all(status==tensor_em.OK),x,jnp.nan),gb)
    return JacobianResult(prediction,jac,error)
