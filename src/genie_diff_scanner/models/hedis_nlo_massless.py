"""Developing fresh CSMS/ZM-VFNS NLO composition; not physics-qualified.

The live coefficient builder, PDF/alpha_s assets, equal-scale rotations,
flavor routing, operators, subgrid joining and component accessors are all
inside the pure call. No cached coefficient or electroweak basis is accepted.
``literal_float32`` retains unsplit DGAUSS and both native storage steps;
``continuous_log`` uses the separately named converged geometric profile.
Neither profile implements massive FONLL/FFNS or PDF extrapolation.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from genie_diff_scanner.assets import lhagrid_multi, lhapdf_alphas
from genie_diff_scanner.core.contracts import Status
from . import apfel_grid, apfel_structure_functions as sf
from . import apfel_zm_operators as operators
from . import apfel_zm_log_convolution as continuous
from . import apfel_zm_native_convolution as literal
from .apfel_zm_storage import narrow
from .hedis_lo import KEYS, midpoint_axis, round_text6

POINT_KEYS = (*operators.PARAMETER_KEYS, 'XGrid-Min')


class Constants(NamedTuple):
    charm_mass: float
    bottom_mass: float


class AtScale(NamedTuple):
    values: object  # x, GENIE F1/F2/F3
    components: object  # x, four unnormalized APFEL components, F2/FL/xF3
    nf: object
    value_status: object
    gradient_status: object


class Tables(NamedTuple):
    x: object
    q2: object
    values: object  # Q2, x, F1/F2/F3
    value_status: object
    gradient_status: object


def _validate(parameters, expected, current, target, probe_sign, profile):
    if set(parameters) != set(expected):
        raise ValueError('Complete explicit HEDIS consumer controls required')
    if any(jnp.ndim(v) for v in parameters.values()):
        raise ValueError('HEDIS controls must be scalars')
    if current not in ('CC', 'NC') or target not in ('proton', 'neutron'):
        raise ValueError('Explicit weak current and nucleon target required')
    if type(probe_sign) is not int or probe_sign not in (-1, 1):
        raise ValueError('Explicit neutrino sign must be +1 or -1')
    if profile not in ('literal_float32', 'continuous_log'):
        raise ValueError('Explicit literal_float32 or continuous_log profile required')


def _construction(xmin, topology, profile, order):
    grid = apfel_grid.construct(xmin, topology)
    coeff = []
    accepted = jnp.asarray(True)
    for knots, step, n, degree in zip(grid.subgrids, grid.steps, topology.intervals, (3, 5, 5)):
        if profile == 'literal_float32':
            row = literal.first_row(knots, step, degree)
            accepted &= jnp.all(row.accepted)
            values = narrow(row.value)
        else:
            values = continuous.first_row(step, n, degree, order=order)
        # Only fresh-process terminal COMMON storage is supported.
        coeff.append(jnp.concatenate((values, jnp.zeros((1, 5))), axis=0))
        accepted &= jnp.all(jnp.isfinite(values))
    return grid, tuple(coeff), accepted


def _away(value, knots):
    margin = jnp.abs(value[..., None]-jnp.asarray(knots))
    return jnp.all(margin > 128*jnp.finfo(jnp.float64).eps*jnp.maximum(jnp.abs(value[..., None]), jnp.abs(knots)), axis=-1)


def _at_scale(p, pdf, alpha, grid, coeff, accepted, topology, x, q2, *, constants,
              current, target, probe_sign, profile):
    x, q2 = jnp.asarray(x), jnp.asarray(q2)
    if x.ndim != 1 or q2.ndim != 0:
        raise ValueError('A vector of x and one scalar Q² are required')
    masses = jnp.asarray((constants.charm_mass, constants.bottom_mass, constants.bottom_mass+.1))
    valid = (grid.valid & jnp.all(jnp.isfinite(jnp.asarray(tuple(p.values()))))
             & jnp.all(jnp.isfinite(masses)) & jnp.all(masses > 0) & jnp.all(jnp.diff(masses) > 0)
             & jnp.isfinite(q2) & (q2 > 0) & (p['MassZ'] > 0))
    # The native APIs receive Q, then square it again for interpolation/routing.
    scale = jnp.sqrt(jnp.where(valid, q2, 1.))
    aq2 = scale*scale
    coupling = lhapdf_alphas.evaluate(alpha, aq2)
    initial_coupling = lhapdf_alphas.evaluate(alpha, p['MassZ']*p['MassZ'])
    valid &= (jnp.isfinite(coupling) & (coupling >= 0) & (coupling < 2)
              & jnp.isfinite(initial_coupling) & (initial_coupling >= 0) & (initial_coupling < 2))
    if current == 'NC':
        rho = p['Rho']; rho_den = jnp.where(rho != -1, 1+rho, 1.)
        mz = jnp.where(p['MassZ'] != 0, p['MassZ'], 1.)
        angle = jnp.where(rho == 0, p['Sin2ThW'], 1-p['MassW']**2/mz**2/rho_den)
        valid &= (p['MassW'] > 0) & (rho != -1) & (angle > 0) & (angle < 1)
    input_valid = valid
    supported = ((aq2 >= pdf.blocks[0].q2[0]) & (aq2 <= pdf.blocks[-1].q2[-1]))
    nf = 3+jnp.sum(aq2 >= masses*masses).astype(jnp.int32)
    ew = {k: p[k] for k in operators.PARAMETER_KEYS}
    result = []
    smooth = grid.gradient_defined & _away(aq2, masses*masses)
    smooth &= _away(aq2, jnp.asarray([b.q2[0] for b in pdf.blocks]+[pdf.blocks[-1].q2[-1]]))
    smooth &= _away(aq2, jnp.asarray([b.q2[0] for b in alpha.blocks]+[alpha.blocks[-1].q2[-1]]))
    for knots, c, n in zip(grid.subgrids, coeff, (len(a)-1 for a in coeff)):
        physical_x = knots[:n+1]
        supported &= jnp.all((physical_x >= pdf.blocks[0].x[0]) & (physical_x <= pdf.blocks[0].x[-1]))
        values = lhagrid_multi.evaluate(pdf, physical_x, aq2)
        pids = jnp.where(jnp.arange(-6, 7) == 0, 21, jnp.arange(-6, 7))
        physical = jnp.sum(jnp.where(pdf.blocks[0].flavors[None, None, :] == pids[None, :, None], values[:, None, :], 0.), axis=-1)
        valid &= jnp.all(jnp.isfinite(values))
        # Absent flavors are zero only after all queried PDF values are valid.
        physical = jnp.where(jnp.all(jnp.isfinite(values)), physical, jnp.nan)
        def branch(nf):
            return lambda _: operators.assemble(c, coupling, aq2, ew, nf=nf,
                current=current, target=target, probe_sign=probe_sign,
                operator_storage='float32' if profile=='literal_float32' else 'continuous')
        op = jax.lax.switch(nf-3, tuple(branch(n) for n in (3, 4, 5, 6)), None)
        valid &= op.value_status == Status.OK
        result.append(sf.convolve(op.operators, sf.equal_scale_basis(physical)))
    components = sf.interpolate(sf.join(tuple(result), topology), grid, x)
    total = sf.total_components(components.value)
    if current == 'NC':
        rho = p['Rho']; safe_rho = jnp.where(rho != -1, rho, 0.)
        angle = jnp.where(rho == 0, p['Sin2ThW'], 1-p['MassW']**2/p['MassZ']**2/(1+safe_rho))
        # GENIE uses its original Q² for this normalization, after APFEL's cuts.
        propagator = q2/(q2+p['MassZ']**2)/4/angle/(1-angle)
        norm = 2/propagator**2
        smooth &= rho != 0
    else:
        norm = 1.
    normalized = norm*total
    values = jnp.stack(((normalized[:,0]-normalized[:,1])/2/x,
                        normalized[:,0], probe_sign*normalized[:,2]/x), axis=-1)
    input_valid &= jnp.all(jnp.isfinite(x) & (x >= grid.joined[0]-1e-10) & (x <= 1+1e-10))
    valid &= jnp.all(components.valid) & jnp.all(jnp.isfinite(values))
    status = jnp.where(~input_valid, Status.INVALID_INPUT,
              jnp.where(~supported, Status.UNSUPPORTED,
              jnp.where(~accepted, Status.NONCONVERGED,
              jnp.where(valid, Status.OK, Status.UNQUALIFIED))))
    smooth &= jnp.all(components.gradient_defined)
    if profile == 'literal_float32':
        smooth = jnp.asarray(False)
    return AtScale(jnp.where(status == Status.OK, values, jnp.nan), components.value, nf,
                   status,
                   jnp.where(status != Status.OK, status,
                             jnp.where(smooth, Status.UNQUALIFIED, Status.UNDEFINED_DERIVATIVE)))


def at_scale(parameters, pdf, alpha, topology, x, q2, *, constants,
             current, target, probe_sign, profile, order=64):
    """Rebuild the full fresh massless composition at one Q²; raw result only."""
    _validate(parameters, POINT_KEYS, current, target, probe_sign, profile)
    grid, coeff, accepted = _construction(parameters['XGrid-Min'], topology, profile, order)
    return _at_scale(parameters, pdf, alpha, grid, coeff, accepted, topology, x, q2,
                     constants=constants, current=current, target=target,
                     probe_sign=probe_sign, profile=profile)


def structure_tables(parameters, pdf, alpha, topology, *, constants, current,
                     target, probe_sign, profile, nx=8, nq2=8, order=64,
                     serialization='continuous'):
    """Rebuild live XGrid-Min/Q² endpoints and the complete NLO table graph."""
    _validate(parameters, KEYS, current, target, probe_sign, profile)
    if serialization not in ('continuous', 'native_text6'):
        raise ValueError('Explicit continuous or native_text6 serialization required')
    valid = ((parameters['Q2Grid-Min'] > 0) & (parameters['Q2Grid-Max'] > parameters['Q2Grid-Min'])
             & jnp.isfinite(parameters['Q2Grid-Min']) & jnp.isfinite(parameters['Q2Grid-Max']))
    x = midpoint_axis(parameters['XGrid-Min'], 1., nx)
    q2 = midpoint_axis(jnp.where(valid, parameters['Q2Grid-Min'], 1.),
                       jnp.where(valid, parameters['Q2Grid-Max'], 100.), nq2)
    grid, coeff, accepted = _construction(parameters['XGrid-Min'], topology, profile, order)
    p = {k: parameters[k] for k in POINT_KEYS}
    def at(q):
        return _at_scale(p, pdf, alpha, grid, coeff, accepted & valid, topology, x, q,
                         constants=constants, current=current, target=target,
                         probe_sign=probe_sign, profile=profile)
    rows = jax.lax.map(at, q2)
    values = rows.values
    gradient_status = rows.gradient_status
    if serialization == 'native_text6':
        values = round_text6(values)
        gradient_status = jnp.where(rows.value_status == Status.OK,
                                    Status.UNDEFINED_DERIVATIVE, rows.value_status)
    value_status = jnp.where(valid, rows.value_status, Status.INVALID_INPUT)
    gradient_status = jnp.where(valid, gradient_status, Status.INVALID_INPUT)
    values = jnp.where(valid, values, jnp.nan)
    return Tables(x, q2, values, value_status, gradient_status)
