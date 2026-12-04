"""General-target inclusive SuSAv2 MEC, independent of GENIE/ROOT.

This direct profile uses the explicit C12 tensor selected by native b230cbdd,
including non-C12 A*kF² scaling, removal-energy shifts and optional XML controls.
Asset-internal microscopic physics is not silently exposed as a zero derivative.
"""
from dataclasses import dataclass
import math
import jax
import jax.numpy as jnp
from genie_diff_scanner.assets.tensors import read_tensor
from genie_diff_scanner.core.contracts import Prediction, Status, Measure
from genie_diff_scanner.models.nuclear_general import Target, table_fermi_momentum
from .tensor_weak import kinematics, rosenbluth_contraction
from .mec_controls import mec_scale, qvalue_shift_key, scale_parameters_valid

MEASURE = Measure(('Tl', 'costheta_l'), 'GeV^-3', 'per_nucleus')
PROJECTION_MEASURE = Measure((), 'GeV^-2', 'per_nucleus', kind='integral',
                             support_description='finite native guard(q0,q3) rectangle')
REMOVAL_PREFIX = 'RFG-NucRemovalE@Pdg='
CARBON_REMOVAL = REMOVAL_PREFIX+'1000060120'
LEPTON_MASSES = {12: .0005109989461, 14: .1056583745, 16: 1.77686}
SCALER_REQUIRED = ('MECScaleVsW-Default-Weight', 'MECScaleVsW-LowerLimitQ0', 'MECScaleVsW-LowerLimitQ3')
SCALER_OPTIONAL = ('MECScaleVsW-Weights', 'MECScaleVsW-WValues', 'MECScleVsW-LowerLimit-Weight', 'MECScleVsW-UpperLimit-Weight')


def removal_key(a):
    pdg = (1000020040 if a == 4 else 1000030060 if a < 9 else
           1000060120 if a < 15 else 1000080160 if a < 22 else
           1000120240 if a < 40 else 1000180400 if a < 56 else
           1000260560 if a < 119 else 1000501190 if a < 206 else 1000822080)
    return REMOVAL_PREFIX+str(pdg)


def kf_key(table_name, pdg):
    return 'FermiMomentumTable::'+table_name+'::p@Pdg='+str(pdg)


@dataclass(frozen=True)
class Profile:
    target: Target
    probe: int
    table_name: str = 'SuSA'
    kf_target_pdg: int = 1000060120
    kf_reference_pdg: int = 1000060120
    qvalue_shifter: bool = False
    scale_vs_w: bool = False
    reference_q_value: float | None = None

    def __post_init__(self):
        if self.probe not in (11, 12, -12, 14, -14, 16, -16):
            raise NotImplementedError('Direct SuSAv2 profile supports electrons and weak CC neutrinos only')
        if self.qvalue_shifter and (self.reference_q_value is None or not math.isfinite(self.reference_q_value)):
            raise ValueError('QvalueShifter requires an explicit finite C12 charge-exchange PDG mass difference')

    @property
    def em(self):
        return self.probe == 11

    @property
    def scale_key(self):
        return 'MEC-EM-XSecScale' if self.em else 'MEC-CC-XSecScale'

    @property
    def final_mass(self):
        return .0005109989461 if self.em else LEPTON_MASSES[abs(self.probe)]


def profile_from_table(target, probe, table, *, table_name='SuSA', **options):
    """Resolve discrete exact/nearest-Z choices; return live XML kF coordinates."""
    reference, reference_pdg = table_fermi_momentum(table, Target(12, 6))
    target_kf, target_pdg = table_fermi_momentum(table, Target(target.a, target.z))
    profile = Profile(target, probe, table_name, target_pdg, reference_pdg, **options)
    values = {} if target.pdg == 1000060120 else {
        kf_key(table_name, reference_pdg): reference,
        kf_key(table_name, target_pdg): target_kf}
    return profile, values


def parameter_keys(profile, parameters):
    """Exact active coordinates for the selected target/optional branches."""
    keys = {profile.scale_key, CARBON_REMOVAL, removal_key(profile.target.a)}
    keys.add('EM-Q2-min' if profile.em else 'CKM-Vud')
    if profile.target.pdg != 1000060120:
        keys |= {kf_key(profile.table_name, profile.kf_reference_pdg), kf_key(profile.table_name, profile.kf_target_pdg)}
    if profile.qvalue_shifter:
        keys.add(qvalue_shift_key(parameters, profile.target.pdg))
    if profile.scale_vs_w:
        keys |= set(SCALER_REQUIRED)
        keys |= set(SCALER_OPTIONAL).intersection(parameters)
    return keys


def load_tensor(path, profile, *, expected_sha256=None):
    """Strict external asset input; missing/malformed files never yield zero."""
    asset = read_tensor(path, expected_sha256=expected_sha256)
    if asset.sha256 == 'c3532aa17a0488c581cff9c09bad2e23ac3b54be1f9b22edf9e1c12a493eb77f':
        raise ValueError('Pinned MEC_FullAll asset fails the native C++ reader at its first subnormal; use an explicitly identified diagnostic asset profile, never nominal G21 parity')
    kind = 'MEC_EM' if profile.em else 'MEC_FullAll'
    if (asset.a, asset.z, asset.kind) != (12, 6, kind):
        raise ValueError('Expected inclusive C12 '+kind+' tensor; pair tables are not additive channels')
    return asset


def energy_shift(profile, parameters):
    reference = parameters[CARBON_REMOVAL]
    target = parameters[removal_key(profile.target.a)]
    delta = 2*(target-reference)
    if profile.qvalue_shifter:
        delta += (profile.reference_q_value+delta)*parameters[qvalue_shift_key(parameters, profile.target.pdg)]
    return delta-2*reference if profile.em else delta


def target_scale(profile, parameters):
    if profile.target.pdg == 1000060120:
        return jnp.asarray(1.)
    reference = parameters[kf_key(profile.table_name, profile.kf_reference_pdg)]
    target = parameters[kf_key(profile.table_name, profile.kf_target_pdg)]
    return profile.target.a/12*(target/reference)**2


def _prediction(value, status, gradient):
    values = jnp.asarray(value)[None, ...]
    return Prediction(values, jnp.broadcast_to(status, values.shape),
                      jnp.broadcast_to(gradient, values.shape), jnp.full_like(values, jnp.nan))


def differential(tensor, profile, parameters, energy, kinetic, cosine, *,
                 incident_mass=None, final_mass=None, alpha=1/137.03599976, fermi_constant=1.16639e-5):
    """Scalar native d²sigma/dTl/dcos, with explicit status and component axis.

    Use vmap for point batches. Fixed assets are explicit inputs; their values
    and both optional spline vectors stay inside the pure parameterized graph.
    """
    if tensor is None:
        return _prediction(jnp.nan, Status.MISSING_ASSET, Status.MISSING_ASSET)
    required = parameter_keys(profile, parameters)
    if set(parameters) != required:
        raise ValueError('Active MEC parameter mismatch; missing='+str(sorted(required-set(parameters)))+'; unsupported/inactive='+str(sorted(set(parameters)-required)))
    energy, kinetic, cosine = map(jnp.asarray, (energy, kinetic, cosine))
    if any(v.ndim for v in (energy, kinetic, cosine)):
        raise ValueError('Use vmap over scalar MEC points')
    mi = (.0005109989461 if profile.em else 0.) if incident_mass is None else incident_mass
    mf = profile.final_mass if final_mass is None else final_mass
    qmin = parameters['EM-Q2-min'] if profile.em else 1e-4
    shift = energy_shift(profile, parameters)
    valid = jnp.all(jnp.isfinite(jnp.array([energy, kinetic, cosine, mi, mf, alpha, fermi_constant])))
    valid &= (energy>mi) & (kinetic>0) & (kinetic+mf<=energy) & (jnp.abs(cosine)<=1)
    valid &= (mi>=0) & (mf>=0) & (alpha>0) & (fermi_constant>0) & (qmin>0) & (parameters[profile.scale_key]>=0)
    for value in parameters.values():
        valid &= jnp.all(jnp.isfinite(jnp.asarray(value)))
    if profile.scale_vs_w:
        valid &= scale_parameters_valid(parameters)
    for key in required:
        if key.startswith('FermiMomentumTable::'):
            valid &= parameters[key]>0
    k = kinematics(energy, kinetic, cosine, mi, mf)
    guard_q2 = k.guard_q3**2-k.q0**2
    supported = ((k.q0-shift>=tensor.q0[0]) & (k.q0-shift<=tensor.q0[-1]) &
                 (k.guard_q3>=tensor.q3[0]) & (k.guard_q3<=tensor.q3[-1]) & (guard_q2>=qmin))
    ckm = 1. if profile.em else parameters['CKM-Vud']
    def evaluate():
        raw = rosenbluth_contraction(tensor, energy, kinetic, cosine, shift, probe=profile.probe,
                                    incident_mass=mi, final_mass=mf, ckm_vud=ckm, alpha=alpha, fermi_constant=fermi_constant)
        raw *= target_scale(profile, parameters)*parameters[profile.scale_key]
        if profile.scale_vs_w:
            control = mec_scale(parameters, k.q0, k.guard_q3)
            return raw*control.value, control.valid, control.nonsmooth
        return raw, jnp.asarray(True), jnp.asarray(False)
    raw, control_valid, control_boundary = jax.lax.cond(valid & supported, evaluate,
                                                      lambda: (jnp.asarray(0.), jnp.asarray(True), jnp.asarray(False)))
    valid &= control_valid & jnp.isfinite(raw) & (raw>=0)
    value = jnp.where(valid, raw, jnp.nan)
    status = jnp.where(~valid, Status.INVALID_INPUT, jnp.where(value==0, Status.PHYSICAL_ZERO, Status.OK))
    near = lambda a,b: jnp.abs(a-b)<=16*jnp.finfo(jnp.float64).eps*jnp.maximum(1., jnp.maximum(jnp.abs(a),jnp.abs(b)))
    boundary = (jnp.any(near(k.q0-shift, tensor.q0)) | jnp.any(near(k.tensor_q3, tensor.q3)) |
                near(guard_q2, qmin) | near(k.guard_q3, tensor.q3[0]) | near(k.guard_q3, tensor.q3[-1]) | control_boundary)
    # A weak zero can be a positive-part crossing. Do not advertise a classical
    # derivative when its unclamped response has not been classified.
    boundary |= (not profile.em) & (raw==0)
    gradient = jnp.where(~valid, Status.INVALID_INPUT, jnp.where(supported & boundary, Status.UNDEFINED_DERIVATIVE, Status.OK))
    return _prediction(value, status, gradient)


def integral_q0_q3(tensor, profile, parameters, energy, bounds, rule, *,
                   incident_mass=None, final_mass=None, alpha=1/137.03599976, fermi_constant=1.16639e-5):
    """Finite native guard-(q0,q3) rectangle, in GeV^-2 per nucleus.

    ``bounds`` is (q0_min,q0_max,q3_min,q3_max). Both interpolation axes, support
    surfaces and Q² cuts are split with live endpoints before quadrature. This
    projection is distinct from native MECXSec's approximate total integrator.
    The optional W-weight integral remains unavailable until its moving cubic
    lower-boundary roots are independently qualified; point controls are live.
    """
    if profile.scale_vs_w:
        raise NotImplementedError('MECScaleVsW projection needs live cubic lower-boundary roots; point capability only')
    if tensor is None:
        return _prediction(jnp.nan, Status.MISSING_ASSET, Status.MISSING_ASSET)
    if set(parameters) != parameter_keys(profile, parameters):
        raise ValueError('Projection needs exactly the active parameters')
    mi = (.0005109989461 if profile.em else 0.) if incident_mass is None else incident_mass
    mf = profile.final_mass if final_mass is None else final_mass
    b0, b1, r0, r1 = map(jnp.asarray, bounds)
    energy = jnp.asarray(energy)
    shift = energy_shift(profile, parameters)
    qmin = parameters['EM-Q2-min'] if profile.em else 1e-4
    valid = jnp.all(jnp.isfinite(jnp.array([energy, b0, b1, r0, r1, mi, mf, alpha, fermi_constant])))
    valid &= (energy>mi) & (mi>=0) & (mf>=0) & (b0>=0) & (b1>b0) & (r0>=0) & (r1>r0) & (qmin>0)
    valid &= (alpha>0) & (fermi_constant>0) & (parameters[profile.scale_key]>=0)
    for value in parameters.values():
        valid &= jnp.all(jnp.isfinite(jnp.asarray(value)))
    for key in parameters:
        if key.startswith('FermiMomentumTable::'):
            valid &= parameters[key]>0
    def calculate():
        ki = jnp.sqrt(energy*energy-mi*mi)
        lower = jnp.maximum(b0, jnp.maximum(0., shift+tensor.q0[0]))
        upper = jnp.maximum(lower, jnp.minimum(b1, jnp.minimum(energy-mf, shift+tensor.q0[-1])))
        safe_sqrt = lambda x: jnp.sqrt(jnp.where(x>0, x, 1.))
        radii = jnp.array([r0, r1, tensor.q3[0], tensor.q3[-1]])
        def triangle_crossings(momentum, rs):
            kf = momentum+rs[:, None]*jnp.array([-1., 1.])
            return (energy-jnp.sqrt(kf*kf+mf*mf)).ravel()
        cut_disc = radii*radii-qmin
        cut_crossings = jnp.where(cut_disc>0, safe_sqrt(cut_disc), lower)
        tensor_cut_disc = tensor.q3**2+(1-ki/energy)*mf*mf-ki/energy*qmin
        tensor_cut_crossings = energy-ki+jnp.array([-1., 1.])*safe_sqrt(tensor_cut_disc)[:, None]
        tensor_cut_crossings = jnp.where(tensor_cut_disc[:, None]>0, tensor_cut_crossings, lower)
        d = (qmin+mf*mf)/(2*energy)
        forward_cut_crossing = energy-(mf*mf+d*d)/(2*d)
        crossings = jnp.concatenate((triangle_crossings(energy, radii), triangle_crossings(ki, tensor.q3),
                                     cut_crossings, tensor_cut_crossings.ravel(), jnp.array([forward_cut_crossing])))
        edges = jnp.sort(jnp.concatenate((jnp.array([lower, upper]), jnp.clip(shift+tensor.q0, lower, upper), jnp.clip(crossings, lower, upper))))
        def at_q0(q0):
            kinetic = energy-q0-mf
            kf = jnp.sqrt(kinetic*kinetic+2*mf*kinetic)
            lo = jnp.maximum(jnp.maximum(r0, tensor.q3[0]), jnp.maximum(jnp.abs(energy-kf), jnp.sqrt(q0*q0+qmin)))
            hi = jnp.minimum(jnp.minimum(r1, tensor.q3[-1]), energy+kf)
            def nonempty():
                transformed = energy/ki*tensor.q3**2+energy*energy+kf*kf-energy/ki*(ki*ki+kf*kf)
                knots = jnp.where(transformed>0, safe_sqrt(transformed), lo)
                inner = jnp.sort(jnp.concatenate((jnp.array([lo, hi]), jnp.clip(knots, lo, hi))))
                widths = jnp.diff(inner)
                q3 = inner[:-1, None]+widths[:, None]*rule.nodes
                q3 = jnp.where(widths[:, None]>0, q3, (lo+hi)/2)
                def point(q):
                    # At the ends of the kinematic q3 range rounding can leave the cosine one
                    # ulp outside [-1, 1], which differential() rejects as invalid input. It
                    # happened whenever the energy was a multiple of the tensor grid step.
                    cosine = jnp.clip((energy*energy+kf*kf-q*q)/(2*energy*kf), -1., 1.)
                    density = differential(tensor, profile, parameters, energy, kinetic, cosine,
                                           incident_mass=mi, final_mass=mf, alpha=alpha, fermi_constant=fermi_constant).total
                    return density*q/(energy*kf)
                values = jax.vmap(point)(q3.ravel()).reshape(q3.shape)
                return jnp.einsum('i,j,ij->', widths, rule.weights, values)
            return jax.lax.cond(hi>lo, nonempty, lambda: jnp.asarray(0.))
        def panel(pair):
            a, b = pair
            return jax.lax.cond(b>a, lambda: (b-a)*jnp.dot(rule.weights, jax.vmap(at_q0)(a+(b-a)*rule.nodes)), lambda: jnp.asarray(0.))
        return jnp.sum(jax.lax.map(panel, (edges[:-1], edges[1:])))
    raw = jax.lax.cond(valid, calculate, lambda: jnp.asarray(jnp.nan))
    valid &= jnp.isfinite(raw) & (raw>=0)
    status = jnp.where(~valid, Status.INVALID_INPUT, jnp.where(raw==0, Status.PHYSICAL_ZERO, Status.OK))
    # Numeric validity is separate from quadrature convergence qualification.
    return _prediction(jnp.where(valid, raw, jnp.nan), status, status)


DISPOSITIONS = {
    'RFG-MomentumCutOff/RFG-UseParametrization': 'inherited registry entries, not consumed by this model density',
    'MEC-NC-XSecScale': 'read but inactive: SuSAv2 ValidProcess rejects NC',
    'RFG-NucRemovalE@Pdg=1000200400': 'read but unused: A=40 maps to the Ar removal entry',
    'RFG-NucRemovalE@Pdg=1000280580': 'read but unused: A=58 maps to Fe',
    'RFG-NucRemovalE@Pdg=1000791970': 'read but unused: A=197 maps to Sn',
    'PairRatio': 'event pair selection; not an additional inclusive contribution',
    'DataPath/DataPathType/*tensor filenames': 'discrete explicit external assets, strict parser/hash identity',
    'WarnIfMissing': 'diagnostic selector; missing asset remains MISSING_ASSET',
    'NumericalIntegrationAlg': 'native total-integrator selector, separate from density/finite-bin projection',
    'tensor_internal_parameters': 'phase-two microscopic construction not supplied by opaque assets; unavailable, never zero gradients',
    'positron/muon/tau EM': 'native tensor contraction returns zero despite ValidProcess accepting charged leptons; no physical profile promoted',
}
