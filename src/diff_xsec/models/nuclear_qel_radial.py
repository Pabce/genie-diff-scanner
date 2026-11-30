"""Live-shell vertex average of the LocalFGM nuclear CCQE state integral.

The radial law is normalized independently of the positive-removal condition
at each radius. All sampled states, including physical zero cross sections,
retain their original probability. This raw fixed-rule layer has no numerical
acceptance; assess value and derivative convergence separately.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from . import nuclear_general as nuclear
from . import nuclear_qel_com as com, nuclear_qel_local as local_qel, nuclear_radial as radial
from . import free_weak as weak
from .nuclear_qel_boundaries import Boundary, marker
from ..core.contracts import Prediction, Status, Measure
from ..numerics.moving_boundary import gauss_legendre

MEASURE=Measure((), 'GeV^-2', 'per_nucleus', kind='total',
                support_description='Ordinary nuclear NewQEL state average with a live LocalFGM vertex law; high-energy branch separate')


class RadialAverage(NamedTuple):
    prediction: Prediction
    partial_value: object
    unresolved_radial_probability: object
    radial_normalization: object
    active_radial_nodes: object

    @property
    def total(self):
        return self.prediction.total


def _recoil_band(local, controls, medium, spec, radial_spec, vertex, mi, mf):
    # The de Forest recoil floor changes between the on-shell initial
    # energy and the final-nucleon Pauli energy. The extreme native
    # momenta give both ends of the radius interval where they cross.
    gap = (mi - mf) * (mi + mf)
    levels = com._positive_sqrt(gap + jnp.asarray([0., local.pmax])**2)
    recoil = nuclear.Target(spec.target.a, spec.target.z, not spec.target.neutron)
    end = radial.radius_limit(controls, spec.target, radial_spec)
    roots = radial.fermi_crossings(levels, recoil, end, hbarc=medium.pauli_hbarc)
    return jnp.where(vertex.clipped, roots.reshape(-1), 0.)


def average(parameters, local, radial_parameters, medium, spec, radial_spec,
            energy, *, radial_order=2, momentum_order=8, orientation_order=8,
            angular_order=16, phi_order=12, native_vertex=None, _boundary_details=False,
            **options):
    """Raw ordinary-branch expectation over radius, momentum and direction.

    The finite vertex interval and every histogram activation/clipping shell
    remain live. Finite empty histograms retain their accepted zero-momentum atom.
    Invalid generating laws contribute to unresolved radial probability and
    invalidate the total; diagnostic partial
    values do not replace it. This function does not dispatch the native
    high-energy zero-momentum branch or the AverageOverNucleons=false branch.
    """
    mass=options.get('initial_mass')
    if mass is None:mass=weak.NEUTRON_MASS if spec.target.neutron else weak.PROTON_MASS
    extra_boundaries = None
    if native_vertex is not None and spec.do_pauli and spec.binding_mode != 'OnShell':
        final_mass = options.get('final_mass')
        if final_mass is None:
            final_mass = weak.PROTON_MASS if spec.target.neutron else weak.NEUTRON_MASS
        extra_boundaries = _recoil_band(local, radial_parameters, medium, spec, radial_spec,
                                       native_vertex, mass, final_mass)
    radii,weights,normalization=radial.radial_rule(
        local,radial_parameters,spec.target,mass,radial_spec,gauss_legendre(radial_order),
        hbarc=medium.local_hbarc,
        split_removal_zero=options.get('maxwell_boltzmann') is not None,
        native_vertex=native_vertex,extra_boundaries=extra_boundaries)
    def step(carry,entry):
        radius,weight=entry
        result=local_qel.fixed_radius(parameters,local,radial_parameters,medium,spec,
            radial_spec,energy,radius,momentum_order=momentum_order,
            orientation_order=orientation_order,angular_order=angular_order,
            phi_order=phi_order,_boundary_details=_boundary_details,**options)
        if _boundary_details:
            prediction, flags = result
        else:
            prediction = result
            flags = marker(prediction.gradient_status[0] == Status.UNDEFINED_DERIVATIVE,
                           Boundary.ANGULAR)
        status=prediction.value_status[0]
        accepted=(status==Status.OK)|(status==Status.PHYSICAL_ZERO)
        return (carry[0]+weight*jnp.where(accepted,prediction.values[0],0.),
                carry[1]+weight*jnp.where(accepted,0.,1.),
                carry[2]|(status==Status.INVALID_INPUT),
                carry[3]|(status==Status.UNSUPPORTED),
                carry[4]|flags),None
    def active(carry,entry):
        return jax.lax.cond(entry[1]>0,lambda _:step(carry,entry),lambda _:(carry,None),operand=None)
    value,unresolved,invalid,unsupported,flags=jax.lax.scan(jax.checkpoint(active),
        (jnp.asarray(0.),jnp.asarray(0.),jnp.asarray(False),jnp.asarray(False),jnp.int32(0)),
        (radii,weights))[0]
    radial_valid=jnp.isfinite(radial_parameters.r0)&(radial_parameters.r0>0)
    radial_valid &= jnp.isfinite(normalization)&(normalization>0)&jnp.all(jnp.isfinite(weights))&jnp.all(weights>=0)
    radial_valid &= jnp.isfinite(value)&jnp.isfinite(energy)&(energy>0)&jnp.isfinite(mass)&(mass>0)
    if native_vertex is not None:
        radial_valid &= native_vertex.valid
        flags |= marker(native_vertex.derivative_boundary, Boundary.VERTEX)
    valid=radial_valid&~invalid&(unresolved==0)
    status=jnp.where(~radial_valid|invalid,Status.INVALID_INPUT,
        jnp.where(unsupported,Status.UNSUPPORTED,jnp.where(unresolved>0,Status.NONCONVERGED,
        jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK))))
    gradient=jnp.where(~valid|unsupported,status,
        jnp.where(flags != 0,Status.UNDEFINED_DERIVATIVE,Status.UNQUALIFIED))
    prediction=Prediction(jnp.atleast_1d(jnp.where(valid&~unsupported,value,jnp.nan)),
        jnp.atleast_1d(status),jnp.atleast_1d(gradient),jnp.full((1,),jnp.nan))
    result = RadialAverage(prediction,value,unresolved,normalization,jnp.count_nonzero(weights>0))
    return (result, flags) if _boundary_details else result
