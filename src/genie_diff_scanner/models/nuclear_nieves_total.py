"""Deterministic Nieves NewQELXSec state expectation.

The supplied nuclear measure controls generated momentum and removal only.
Lindhard and Pauli provider selectors are frozen from separate native
configuration sites. This implementation exposes a paired-rule value check.
Exact azimuth veto boundaries are retained. Remaining angular endpoint
intersections and native evidence are required for derivative qualification.
"""
from dataclasses import astuple, dataclass, replace
from typing import NamedTuple
from types import SimpleNamespace

import jax
import jax.numpy as jnp

from ..core.contracts import Measure, Prediction, Status
from ..numerics.moving_boundary import gauss_legendre
from . import free_weak as weak
from . import nuclear_binding_domain as binding_domain
from . import nuclear_coulomb as coulomb
from . import nuclear_general as general
from . import nuclear_measure as measure
from . import nuclear_nieves_averaged_provider as averaged
from . import nuclear_nieves_provider as provider
from . import nuclear_nieves_fermi as fermi
from . import nuclear_nieves_lindhard_geometry as lindhard
from . import nuclear_nieves_rpa as rpa
from . import nuclear_nieves_state_rule as local_state_rule
from . import nuclear_qel_com as com
from . import nuclear_qel_local as local_qel
from . import nuclear_qel_radial_boundary as radial_boundary
from . import nuclear_vertex_policy
from . import nuclear_radial as radial
from . import nuclear_spectral as spectral
from . import nuclear_spectral1d_sampler as sf1d_sampler
from .free_weak_com import _positive_sqrt
from .nuclear_nieves_stationary_checked import _compare
from .nuclear_qel_angles import _clipped_acos

MEASURE = Measure((), 'GeV^-2', 'per_nucleus', kind='total')
BIN_MEASURE = Measure((), 'GeV^-2', 'per_nucleus', kind='integral',
                      support_description='Finite outgoing-lab-lepton energy and cosine bin')


@dataclass(frozen=True)
class Rule:
    radius: int = 4
    momentum: int = 4
    orientation: int = 4
    cosine: int = 12
    azimuth: int = 8
    coulomb: int = 32
    cosine_scan: int = 0
    rpa_scan: int = 0
    split_orientation: bool = False
    split_momentum: bool = False
    transfer_energy: int = 0
    transfer_momentum: int = 0
    transfer_scan: int = 0
    split_vertex_lower: bool = False
    literal_coulomb: bool = False
    # Extra cosine panel edges where Q2 equals these values (GeV^2), for a nucleon
    # at rest or moving along the beam, where Q2 is affine in the cosine. At high
    # energy the cross section sits in a forward sliver of the cosine range that
    # uniform bracket panels resolve with one or two nodes. Empty keeps the old rule.
    forward_q2_cuts: tuple = ()

    @property
    def uses_transfer_ring(self):
        return self.transfer_energy != 0

    def __post_init__(self):
        for order in (self.radius, self.momentum, self.orientation,
                      self.cosine, self.azimuth, self.coulomb):
            if type(order) is not int or order < 2:
                raise ValueError('All quadrature orders must be static integers >= 2')
        if type(self.literal_coulomb) is not bool:
            raise TypeError("Literal Coulomb selection must be a static boolean")
        if any(type(n) is not int or n<0 for n in (self.cosine_scan,self.rpa_scan)):
            raise ValueError('Bracket subdivision counts must be static nonnegative integers')
        if type(self.split_orientation) is not bool or type(self.split_momentum) is not bool:
            raise TypeError('Momentum and orientation partition selectors must be static booleans')
        if self.rpa_scan and not self.cosine_scan:
            raise ValueError('RPA interfaces require cosine bracketing')
        transfer_orders = (self.transfer_energy,self.transfer_momentum,self.transfer_scan)
        if any(type(order) is not int or order<0 for order in transfer_orders):
            raise TypeError('Transfer quadrature orders must be static nonnegative integers')
        if any(transfer_orders) and (min(transfer_orders)<2 or not self.split_momentum):
            raise ValueError('The transfer chart requires two orders, a scan and split momentum')
        if type(self.split_vertex_lower) is not bool or (self.split_vertex_lower and not self.uses_transfer_ring):
            raise ValueError('The lower Fermi split requires a static transfer-rule selection')
        if type(self.forward_q2_cuts) is not tuple or any(
                type(q) is not float or not q > 0 for q in self.forward_q2_cuts):
            raise ValueError('forward_q2_cuts must be a static tuple of positive floats')


@dataclass(frozen=True)
class NativeConfig:
    average_over_nucleons: bool = True
    do_rpa: bool = True
    do_coulomb: bool = True
    use_averaged_tensor: bool = False
    lindhard_local: bool = True
    pauli_local: bool = True
    vertex_method: str = 'density'
    coulomb_rmax_mode: str = 'VertexGenerator'

    def __post_init__(self):
        if any(type(v) is not bool for v in (self.average_over_nucleons, self.do_rpa,
                self.do_coulomb, self.use_averaged_tensor, self.lindhard_local, self.pauli_local)):
            raise TypeError('Nieves provider switches must be explicit booleans')
        if self.vertex_method not in ('density', 'uniform_volume'):
            raise ValueError('Expected a native QE vertex selection')
        if self.coulomb_rmax_mode not in ('VertexGenerator', 'Nieves'):
            raise ValueError('Expected a native Coulomb RmaxMode')


@dataclass(frozen=True)
class FreeTarget:
    """A=1 native ion identity for use in com.Spec.

    The native Q-value shifter sees an ion PDG even on the free route.
    """
    neutron: bool

    a = 1
    count = 1

    @property
    def z(self):
        return 0 if self.neutron else 1

    @property
    def pdg(self):
        return 1000000010 if self.neutron else 1000010010


class Controls(NamedTuple):
    vertex_r0: float = 1.4
    influence_cutoff: float = 10.
    coulomb_parameters: coulomb.Parameters = coulomb.Parameters()


def _status(value, valid, status=Status.OK, boundary=False, *, signed_density=False):
    valid = jnp.asarray(valid,dtype=bool)
    status = jnp.where(~valid, Status.INVALID_INPUT, status)
    status = jnp.where(status == Status.OK,
        jnp.where(~jnp.isfinite(value), Status.UNQUALIFIED,
        jnp.where(value == 0, Status.PHYSICAL_ZERO,
        jnp.where((value < 0) & (not signed_density), Status.UNQUALIFIED, Status.OK))), status)
    gradient = jnp.where(status > Status.PHYSICAL_ZERO, status,
        jnp.where(boundary, Status.UNDEFINED_DERIVATIVE, Status.UNQUALIFIED))
    return Prediction(jnp.atleast_1d(jnp.where(valid, value, jnp.nan)),
                      jnp.atleast_1d(status), jnp.atleast_1d(gradient), jnp.full((1,), jnp.nan))


def _collapse(weights, results, *, signed_density=False):
    values, status, derivative = (r[..., 0] for r in results[:3])
    active = weights > 0
    bad = active & (status > Status.PHYSICAL_ZERO)
    invalid = jnp.any(active & (status == Status.INVALID_INPUT))
    failure = jnp.max(jnp.where(bad, status, Status.OK))
    # Signed finite child rows stay unsuccessful but remain visible in the
    # diagnostic value. Zero-weight padded nodes never enter the expectation.
    value = jnp.sum(weights*jnp.where(active, values, 0.))
    boundary = jnp.any(active & (derivative == Status.UNDEFINED_DERIVATIVE))
    return _status(value, ~invalid, failure, boundary, signed_density=signed_density)


def _mass(spec, supplied, kind):
    if supplied is not None:
        return supplied
    if kind == 'lepton':
        return weak.LEPTON_MASSES[abs(spec.probe_pdg)]
    neutron = spec.target.neutron == (kind == 'initial')
    return weak.NEUTRON_MASS if neutron else weak.PROTON_MASS


def _transfer_extrema(kinematics, cosine, energy, potential, lepton_mass, shift,
                      on_shell_energy, do_coulomb, charge):
    zero = kinematics(cosine, 0.)
    # In the rotation used by com.kinematics the two transverse basis
    # projections onto the beam are -bhat_x and -bhat_y. The boost changes
    # neither transverse component, and the lab lepton energy is fixed at c.
    # Apply this identity before forming angular bounds, including the exact
    # zero azimuthal width when the incoming struck momentum is collinear.
    spatial = zero.hit[:3]+jnp.asarray([0.,0.,energy])
    norm = _positive_sqrt(jnp.dot(spatial,spatial))
    transverse = 2*energy*zero.pstar*_positive_sqrt(1-cosine*cosine)
    x,y = transverse*spatial[:2]/jnp.where(norm>0.,norm,1.)
    center = zero.q2-x
    amplitude = _positive_sqrt(x*x+y*y)
    phase = jnp.arctan2(jnp.where(amplitude > 0, y, 0.),
                      jnp.where(amplitude > 0, x, 1.))
    el = zero.lepton[3]
    q0 = (zero.recoil[3]-on_shell_energy)*(1+shift)
    # d² in the Coulomb-corrected transfer stays affine in Q² at fixed c.
    spatial_offset = (energy-el)**2
    slope = 1.
    if do_coulomb:
        pl = _positive_sqrt(el*el-lepton_mass*lepton_mass)
        local_e = el-charge*potential
        local_p = _positive_sqrt(local_e*local_e-lepton_mass*lepton_mass)
        slope = local_p/jnp.where(pl > 0, pl, 1.)
        spatial_offset += local_p**2-pl**2 + (1-slope)*(2*energy*el-lepton_mass**2)
    return zero, center, amplitude, phase, slope, spatial_offset, q0


def _rpa_momentum_cuts(q0, mass, symmetric_kf, hbarc):
    # Log zeros in the linked real Lindhard expression contain the physical
    # Fermi-surface roots E_F +/- q0 = sqrt(m²+(kf +/- |q|)²).
    ef = jnp.sqrt(mass*mass+symmetric_kf*symmetric_kf)
    eta = jnp.asarray([-1.,1.])
    radicand = (ef+eta*q0)**2-mass*mass
    base = _positive_sqrt(radicand)
    roots = (eta[None,None,:]*symmetric_kf + eta[None,:,None]*base[:,None,None]).reshape(-1)
    active = jnp.broadcast_to((radicand>0)[:,None,None],(2,2,2)).reshape(-1)
    logs = jnp.where(active & (roots>0), roots**2, -1.)
    # Delta-hole width openings are separate masses in fm^-1. The source
    # uses fixed numerical values for these masses, independent of PDG masses.
    delta = rpa.DeltaConstants()
    collision_energy = jnp.sqrt(delta.nucleon**2+.6*(symmetric_kf/hbarc)**2)
    width = q0*q0 + hbarc*hbarc*(delta.nucleon**2-(delta.nucleon+delta.pion)**2)
    width += eta*2*q0*hbarc*collision_energy
    # Where the width is closed the complex Delta logarithm crosses its
    # real branch endpoints z=+/-1. Solve the quadratic in |q| at fixed q0.
    kf = symmetric_kf/hbarc
    excitation = eta*q0/hbarc-(delta.delta-delta.nucleon)
    discriminant = kf*kf+2*delta.delta*excitation
    delta_base = _positive_sqrt(discriminant)
    delta_q = -eta[None,:,None]*kf+eta[None,None,:]*delta_base[:,None,None]
    delta_q2 = (delta_q*hbarc)**2
    real_log = (discriminant[:,None,None]>0)&(delta_q>0)&(delta_q2>=width[:,None,None])
    return jnp.concatenate((logs,width,jnp.where(real_log,delta_q2,-1.).ravel()))


def _lepton_q2_window(lepton_energy,energy,lepton_mass,window):
    lower,upper=window
    momentum=_positive_sqrt(lepton_energy**2-lepton_mass**2)
    center=2*energy*lepton_energy-lepton_mass**2
    scale=2*energy*momentum
    return center-scale*upper,center-scale*lower


def _cosine_surfaces(kinematics, cosine, *, energy, potential, lepton_mass,
                     shift, on_shell_energy, do_coulomb, charge, lindhard_pair, rpa_medium, rpa_scan, cosine_bin, transfer_cuts, q2_min):
    zero, center, width, _, slope, offset, q0 = _transfer_extrema(
        kinematics,cosine,energy,potential,lepton_mass,shift,
        on_shell_energy,do_coulomb,charge)
    actual = jnp.stack((center-width,center+width))
    dsq = slope*actual+offset
    shifted = dsq-q0*q0
    # A two-body COM direction already lies in the natural invariant
    # Q² interval. Those endpoint tangencies add no support break and
    # their roundoff signs can create artificial cosine panels.
    surfaces = [actual-q2_min, shifted-provider.NATIVE_SMALL]
    if transfer_cuts:
        surfaces.append((shifted[None,:]-jnp.asarray(transfer_cuts)[:,None]).ravel())
    if cosine_bin is not None:
        lo,hi=_lepton_q2_window(zero.lepton[3],energy,lepton_mass,cosine_bin)
        surfaces.extend((actual-lo,actual-hi))
    if lindhard_pair is not None:
        k1,k2,mass = lindhard_pair
        first,second = (jnp.sqrt(mass*mass+k*k) for k in (k1,k2))
        d = _positive_sqrt(dsq)
        eps = 2*jnp.pi*provider.NATIVE_SMALL/(mass*mass)
        final = second-q0-first-eps*d
        valid = shifted > 0
        bound = 2*(first+eps*d)+q0
        # Squared mass-shell residual rather than its singular square root.
        # Evaluate the opposite branch only inside spacelike positive support.
        angular = dsq*(shifted+4*mass*mass)-bound*bound*shifted
        surfaces.extend((final,jnp.where(valid,angular,1.)))
        if rpa_medium is not None:
            immediate = second-q0-first
            square = dsq*(shifted+4*mass*mass)-(2*first+q0)**2*shifted
            surfaces.extend((jnp.full_like(dsq,immediate),jnp.where(valid,square,1.)))
    if rpa_medium is not None:
        roots = _rpa_momentum_cuts(q0,*rpa_medium)
        surfaces.append(jnp.where(roots[:,None]>0,dsq[None,:]-roots[:,None],1.).ravel())
        if rpa_scan:
            _,kf,hbarc=rpa_medium
            momentum=_positive_sqrt(dsq)
            margins=jax.vmap(lambda d:rpa.integration_interfaces(q0,d,kf,hbarc))(momentum)
            surfaces.append(margins.ravel())
    return jnp.concatenate(surfaces)


def _cosine_panels(surface, low, high, count):
    # Sign scan supplies brackets; it does not provide a topology certificate.
    # Refine this independent scan along with the angular rules before using
    # values. Even-multiplicity roots remain derivative-unqualified.
    grid = jnp.linspace(low,high,count+1)
    samples = jax.vmap(surface)(grid)
    def one(index, left, right, first, last):
        def fn(c):
            return surface(c)[index]
        found = (right > left)&jnp.isfinite(first)&jnp.isfinite(last)&(
                (first == 0)|(last == 0)|(jnp.signbit(first)!=jnp.signbit(last)))
        def solve(_):
            def bisect(f, _):
                def step(_, interval):
                    a,b=interval
                    mid=(a+b)/2
                    same=jnp.signbit(f(mid))==jnp.signbit(first)
                    return jnp.where(same,mid,a),jnp.where(same,b,mid)
                a,b=jax.lax.fori_loop(0,45,step,(left,right))
                return jnp.where(first==0,left,jnp.where(last==0,right,(a+b)/2))
            return jax.lax.custom_root(fn,(left+right)/2,bisect,
                lambda tangent,y:y/jnp.where(tangent(1.)!=0,tangent(1.),1.))
        return jax.lax.cond(found,solve,lambda _:low,None)
    indices=jnp.arange(samples.shape[1])
    def scan(i):
        a,b=grid[i],grid[i+1]
        return jax.vmap(lambda j:one(j,a,b,samples[i,j],samples[i+1,j]))(indices)
    roots=jax.lax.map(scan,jnp.arange(count)).reshape(-1)
    return jnp.sort(jnp.concatenate((jnp.array([low,high]),roots)))


def _azimuth_rule(kinematics, cosine, a_rule, *, energy, potential, lepton_mass,
                  on_shell_energy, shift, q2_min, do_coulomb, charge, lindhard_pair, rpa_medium, rpa_scan, cosine_bin, transfer_cuts):
    zero, center, amplitude, phase, slope, spatial_offset, q0 = _transfer_extrema(
        kinematics,cosine,energy,potential,lepton_mass,shift,
        on_shell_energy,do_coulomb,charge)
    min_tilde = (provider.NATIVE_SMALL - spatial_offset + q0**2)
    safe_slope = jnp.where(slope > 0, slope, 1.)
    min_tilde /= safe_slope
    physical_left, physical_right = center-amplitude, center+amplitude
    left, right = jnp.maximum(jnp.maximum(physical_left,q2_min),min_tilde), physical_right
    if cosine_bin is not None:
        cutlo,cuthi=_lepton_q2_window(zero.lepton[3],energy,lepton_mass,cosine_bin)
        left=jnp.maximum(left,cutlo)
        right=jnp.minimum(right,cuthi)
    lindhard_open = jnp.asarray(True)
    tie = jnp.asarray(False)
    transitions = jnp.empty(0)
    if lindhard_pair is not None:
        k1, k2, mass = lindhard_pair
        # Requested Q² and Coulomb-adjusted spatial momentum are monotone
        # at fixed outgoing lab energy. The veto is solved in that momentum.
        padded_left = jnp.maximum(left, center-amplitude)
        padded_right = jnp.minimum(right, center+amplitude)
        # A collinear state makes Q² constant in phi. Leave that case to an
        # exact c analysis and the point kernel.
        test = (amplitude > 0) & (padded_right > padded_left)
        dlow = _positive_sqrt(safe_slope*padded_left+spatial_offset)
        dhigh = _positive_sqrt(safe_slope*padded_right+spatial_offset)
        q0_eval = jnp.where(test, q0, .1)
        lower = jnp.where(test, dlow, .2)
        upper = jnp.where(test, dhigh, .3)
        region = lindhard.interval(q0_eval, k1, k2, mass, provider.NATIVE_SMALL, lower, upper)
        # Reconstruct Q² only for a genuinely tighter Lindhard bound.
        # Squaring the unchanged |q| endpoints can move an exact contact
        # through acos by a finite, roundoff-dependent angle.
        tighter_lower = test & (region.lower>dlow)
        tighter_upper = test & (region.upper<dhigh)
        left = jnp.where(tighter_lower,
            jnp.maximum(left,(region.lower**2-spatial_offset)/safe_slope),left)
        right = jnp.where(tighter_upper,
            jnp.minimum(right,(region.upper**2-spatial_offset)/safe_slope),right)
        lindhard_open = ~test | region.open
        tie = test & region.tie
        if rpa_medium is not None:
            zero = lindhard.interval(q0_eval,k1,k2,mass,0.,lower,upper)
            transitions = jnp.where(test & zero.open,jnp.stack((zero.lower**2,zero.upper**2)),-1.)
            tie |= test & zero.tie
    safe = jnp.where(amplitude > 0, amplitude, 1.)
    entry = _clipped_acos(jnp.where(right>=physical_right,1.,(right-center)/safe))
    exit = _clipped_acos(jnp.where(left<=physical_left,-1.,(left-center)/safe))
    entry = jnp.where(amplitude > 0, entry, 0.)
    exit = jnp.where(amplitude > 0, exit, jnp.pi)
    occupied = ((amplitude > 0) | ((center >= left) & (center <= right)))
    width = jnp.where(occupied & lindhard_open & (exit > entry), exit-entry, 0.)
    exit = entry + width
    bounds = jnp.array([entry,exit])
    if rpa_medium is not None or transfer_cuts:
        roots = q0*q0 + jnp.asarray(transfer_cuts)
        if rpa_medium is not None:
            roots = jnp.concatenate((roots,_rpa_momentum_cuts(q0,*rpa_medium),transitions))
        transfer = (roots-spatial_offset)/safe_slope
        cuts = _clipped_acos((transfer-center)/safe)
        keep = (roots>0) & (amplitude>0) & (cuts>entry) & (cuts<exit)
        bounds = jnp.sort(jnp.concatenate((bounds,jnp.where(keep,cuts,entry))))
    if rpa_medium is not None:
        if rpa_scan:
            _,kf,hbarc=rpa_medium
            def interfaces(theta):
                transfer=center+amplitude*jnp.cos(theta)
                momentum=_positive_sqrt(safe_slope*transfer+spatial_offset)
                return rpa.integration_interfaces(q0,momentum,kf,hbarc)
            cuts=_cosine_panels(interfaces,entry,exit,rpa_scan)
            bounds=jnp.sort(jnp.concatenate((bounds,cuts)))
        nodes = jnp.sin(jnp.pi*a_rule.nodes/2)**2
        jacobian = jnp.pi/2*jnp.sin(jnp.pi*a_rule.nodes)
    else:
        nodes,jacobian = a_rule.nodes,jnp.ones_like(a_rule.nodes)
    sizes = jnp.diff(bounds)
    theta = (bounds[:-1,None]+sizes[:,None]*nodes).ravel()
    phi = jnp.concatenate((phase+theta,phase-theta))
    weights = jnp.tile((sizes[:,None]*a_rule.weights*jacobian).ravel(),2)
    return phi, weights, tie


def _uses_signed_density(config, spec):
    return (config.average_over_nucleons and config.do_rpa and not config.use_averaged_tensor
            and spec.probe_pdg < 0 and spec.target.a > 1 and spec.binding_mode != 'OnShell')


def angular_integral(parameters, state, spec, energy, *, radius, potential,
                     relative_q_shift, config, rule, lindhard_table=None,
                     energy_bin=None, cosine_bin=None, _local_vertex_limits=None, **options):
    """Integrate one physical state with optional laboratory lepton bins.

    The bin coordinates use the physical outgoing four-vector. The
    Coulomb-corrected transfer enters only the cross-section contraction.
    """
    integrated_local = options.get('_local_vertex_weight') is not None
    if integrated_local and config.use_averaged_tensor:
        raise ValueError('The local vertex reduction requires the explicit initial-state tensor')
    if (_local_vertex_limits is not None) != integrated_local:
        raise ValueError('Supply the local vertex weight and its Fermi limits together')
    if config.use_averaged_tensor and spec.binding_mode == 'OnShell':
        raise NotImplementedError('Native free/OnShell debug tensor moments are uninitialized')
    point = averaged.differential_at_potential if config.use_averaged_tensor else provider.differential_at_potential
    call = dict(options, radius=radius, potential=potential,
                relative_q_shift=relative_q_shift, do_rpa=config.do_rpa,
                do_coulomb=config.do_coulomb, local_branch=config.lindhard_local,
                table=lindhard_table)
    signed = _uses_signed_density(config, spec)
    if signed:
        call['_signed_density'] = True
    valid_result = point(parameters, state, spec, energy, 0., .7, **call)
    form_factors = options.get('form_factors')
    transfer_cuts = ()
    if hasattr(form_factors,'transfer_boundaries'):
        transfer_cuts = form_factors.transfer_boundaries(parameters)
    elif form_factors is None and options.get('elastic_model') == 'BBA03':
        transfer_cuts = (parameters['BBA03-Q2Max'],)
    if transfer_cuts and not rule.cosine_scan:
        raise ValueError('Explicit cosine bracketing is required for form-factor transfer cuts')
    mi = _mass(spec, options.get('initial_mass'), 'initial')
    mf = _mass(spec, options.get('final_mass'), 'final')
    ml = _mass(spec, options.get('lepton_mass'), 'lepton')
    q2_min = options.get('q2_min', weak.NATIVE_Q2_MIN)
    on_shell = spec.binding_mode == 'OnShell'
    charge = 1 if spec.probe_pdg > 0 else -1
    pair = None
    rpa_medium = None
    if not on_shell and not integrated_local:
        resolved = fermi.resolve(spec.target, radius, local_branch=config.lindhard_local,
            hbarc=options.get('hbarc', .19732698040000002), table=lindhard_table)
        left_kf, right_kf = resolved.kf_initial, resolved.kf_final
        pair = (left_kf, right_kf, (mi+mf)/2) if charge > 0 else (
            right_kf, left_kf, (mi+mf)/2)
        if config.do_rpa and rule.cosine_scan:
            rpa_medium = ((mi+mf)/2,resolved.symmetric_kf,
                          options.get('hbarc',.19732698040000002))
    def kinematics(c, phi):
        return com.kinematics(state, spec, energy, c, phi, initial_mass=mi,
                              final_mass=mf, lepton_mass=ml, q2_min=q2_min)

    forward, backward = kinematics(1., 0.), kinematics(-1., 0.)
    elslope = (forward.lepton[3]-backward.lepton[3])/2
    elcenter = (forward.lepton[3]+backward.lepton[3])/2
    momentum = jnp.asarray(state.momentum)
    ei_on = jnp.sqrt(mi*mi+jnp.dot(momentum,momentum))
    total = energy+forward.hit[3]
    upper = jnp.asarray(jnp.inf)
    if not on_shell:
        if spec.do_pauli:
            upper = jnp.minimum(upper, total-jnp.sqrt(mf*mf+state.pauli_kf**2))
        if integrated_local:
            low_kf, high_kf = _local_vertex_limits
            upper = jnp.minimum(upper,total-jnp.hypot(mf,low_kf))

    def medium_pair(c):
        if not integrated_local:
            return pair
        recoil_energy=total-(elcenter+elslope*c)
        recoil=_positive_sqrt((recoil_energy-mf)*(recoil_energy+mf))
        effective_kf=jnp.minimum(high_kf,recoil)
        return effective_kf,effective_kf,(mi+mf)/2

    elmin = ml+jnp.abs(potential) if config.do_coulomb else -jnp.inf
    elmax = upper
    bin_valid=jnp.asarray(True)
    bin_open=jnp.asarray(True)
    if energy_bin is not None:
        elo,ehi=jnp.asarray(energy_bin)
        bin_valid &= jnp.isfinite(elo)&jnp.isfinite(ehi)&(elo>=0.)&(ehi>=elo)
        bin_open &= ehi>elo
        elmin=jnp.maximum(elmin,elo)
        elmax=jnp.minimum(elmax,ehi)
    if cosine_bin is not None:
        clo,chi=jnp.asarray(cosine_bin)
        bin_valid &= jnp.isfinite(clo)&jnp.isfinite(chi)&(clo>=-1.)&(chi<=1.)&(chi>=clo)
        bin_open &= chi>clo
    shift = 1+relative_q_shift
    if not on_shell:
        elmax = jnp.where(shift > 0, jnp.minimum(elmax, total-ei_on), elmax)
        elmin = jnp.where(shift < 0, jnp.maximum(elmin, total-ei_on), elmin)
    # Clip the numerator before division so an open energy endpoint cannot
    # send an infinite numerator into the transpose of the boost slope.
    safe_el_slope = jnp.where(elslope > 0, elslope, 1.)
    cmin = jnp.clip(elmin-elcenter, -safe_el_slope, safe_el_slope)/safe_el_slope
    cmax = jnp.clip(elmax-elcenter, -safe_el_slope, safe_el_slope)/safe_el_slope
    cmin = jnp.where(elslope > 0, cmin, -1.)
    cmax = jnp.where(elslope > 0, cmax, 1.)
    # On the axial branch Q² is affine in the native cosine. Place the
    # independent hard floor exactly in the forward narrow-support region.
    axial = jnp.all(momentum[:2] == 0.)
    qcenter = (forward.q2+backward.q2)/2
    qslope = (forward.q2-backward.q2)/2
    safe_slope = jnp.where(qslope != 0, qslope, 1.)
    qcut = (q2_min-qcenter)/safe_slope
    cmin = jnp.where(axial & (qslope>0),jnp.maximum(cmin,qcut),cmin)
    cmax = jnp.where(axial & (qslope<0),jnp.minimum(cmax,qcut),cmax)
    nonempty = (bin_valid & bin_open & forward.above_threshold & (cmax > cmin)
                & ((elslope > 0) | ((elcenter > elmin) & (elcenter <= elmax))))
    if not on_shell:
        nonempty &= shift != 0.
    c_rule, a_rule = gauss_legendre(rule.cosine), gauss_legendre(rule.azimuth)
    cmin,cmax = (jnp.where(nonempty,c,0.) for c in (cmin,cmax))
    edges = jnp.array([cmin,cmax])
    if rule.cosine_scan:
        surface=lambda c:_cosine_surfaces(kinematics,c,energy=energy,potential=potential,
            lepton_mass=ml,shift=relative_q_shift,on_shell_energy=ei_on,
            do_coulomb=config.do_coulomb,charge=charge,lindhard_pair=medium_pair(c),
            rpa_medium=rpa_medium,rpa_scan=rule.rpa_scan,cosine_bin=cosine_bin,
            transfer_cuts=transfer_cuts,q2_min=q2_min)
        edges=_cosine_panels(surface,cmin,cmax,rule.cosine_scan)
    if rule.forward_q2_cuts:
        # Fixed Q2 values, not parameter-dependent boundaries: the integrand is
        # smooth across them. Off the beam axis they collapse onto cmin and the
        # resulting empty panels are skipped.
        cuts=(jnp.asarray(rule.forward_q2_cuts)-qcenter)/safe_slope
        cuts=jnp.where(axial&(qslope!=0),jnp.clip(cuts,cmin,cmax),cmin)
        edges=jnp.sort(jnp.concatenate((edges,cuts)))
    if integrated_local:
        # The angular Lindhard envelope uses min(kF_max,p_recoil). At
        # recoil = kF_max it switches branch at an exact boost-axis cosine.
        switch=(total-jnp.hypot(mf,high_kf)-elcenter)/safe_el_slope
        switch=jnp.where(elslope>0,jnp.clip(switch,cmin,cmax),cmin)
        edges=jnp.sort(jnp.concatenate((edges,jnp.atleast_1d(switch))))
    x = jnp.sin(jnp.pi*c_rule.nodes/2)**2 if rule.cosine_scan else c_rule.nodes
    jacobian = jnp.pi/2*jnp.sin(jnp.pi*c_rule.nodes) if rule.cosine_scan else jnp.ones_like(c_rule.nodes)

    def row(c):
        phi, weights, tie = _azimuth_rule(
            kinematics, c, a_rule, energy=energy, potential=potential,
            lepton_mass=ml, on_shell_energy=ei_on, shift=relative_q_shift,
            q2_min=q2_min, do_coulomb=config.do_coulomb, charge=charge,
            lindhard_pair=medium_pair(c),rpa_medium=rpa_medium,rpa_scan=rule.rpa_scan,cosine_bin=cosine_bin,
            transfer_cuts=transfer_cuts)
        if rpa_medium is None:
            result = jax.vmap(lambda p: point(parameters,state,spec,energy,c,p,**call))(phi)
        else:
            result = jax.lax.map(lambda x: jax.lax.cond(x[1]>0.,
                lambda _: point(parameters,state,spec,energy,c,x[0],**call),
                lambda _: _status(jnp.asarray(0.),jnp.asarray(True)),None), (phi,weights))
        row = _collapse(weights, result, signed_density=signed)
        return _status(row.values[0], row.value_status[0] != Status.INVALID_INPUT,
                       row.value_status[0],
                       tie | (row.gradient_status[0] == Status.UNDEFINED_DERIVATIVE), signed_density=signed)
    def panel(edge):
        lo,hi=edge
        span=hi-lo
        def active(_):
            angles=jax.lax.map(jax.checkpoint(row),lo+span*x)
            return _collapse(span*c_rule.weights*jacobian,angles,signed_density=signed)
        return jax.lax.cond(span>0,active,
            lambda _: _status(jnp.asarray(0.),jnp.asarray(True)),None)
    panels=jax.lax.map(jax.checkpoint(panel),jnp.stack((edges[:-1],edges[1:]),axis=1))
    result = _collapse(jnp.ones_like(edges[:-1]),panels,signed_density=signed)
    valid = (bin_valid & (valid_result.value_status[0] != Status.INVALID_INPUT)
             & (result.value_status[0] != Status.INVALID_INPUT))
    return _status(result.values[0],valid,result.value_status[0],
                   (result.gradient_status[0]==Status.UNDEFINED_DERIVATIVE)|
                   ((not on_shell)&(shift==0.)), signed_density=signed)


def _selected_shift(parameters, target):
    if parameters is None:
        return 0.
    key = f'QvalueShift@Pdg={target.pdg}'
    return parameters[key] if key in parameters else parameters['QvalueShiftDefault']


def _split_orientation_rule(state, momentum, spec, energy, *, order, **masses):
    directions = local_qel.orientation_rule_for_state(
        state,momentum,spec,energy,order=order,**masses,
    )
    # Every panel uses c=lo+(hi-lo)sin²(πu/2). Its Jacobian integrates
    # to hi-lo and the source direction law is dc/2. Normalize only the
    # common numerical Jacobian factor, preserving the retained mass.
    mapped_mass = jnp.sum(directions.weights)
    support_mass = directions.threshold_fraction
    factor = support_mass / jnp.where(mapped_mass>0.,mapped_mass,1.)
    return directions._replace(weights=directions.weights*factor)


def generated_vertex_rule(child, controls, config, rule, mass, *, radial_panels=None):
    """Full vertex law on native LocalFGM fill and Coulomb-clamp shells.

    By default a LocalFGM vertex law is split at every radius where the local
    Fermi momentum crosses a native momentum-histogram bin (about 270 panels).
    A positive integer ``radial_panels`` replaces those shells by that many
    uniform panels over the same normalized law, each of order ``rule.radius``.
    The total cross section is smooth in radius at the 1e-4 level, so 16 to 32
    radii reproduce the full partition.
    """
    target=child.target
    edges=[]
    if radial_panels is not None:
        if type(radial_panels) is not int or radial_panels<1:
            raise ValueError('radial_panels must be a positive static integer')
        end=controls.vertex_r0*target.a**(1/3)*(3 if config.vertex_method=='density' else 1)
        edges.append(end*jnp.arange(1,radial_panels)/radial_panels)
    elif child.model_type==1:
        spec=radial.RadialSpec(child.spec,config.vertex_method,
            child.flags['momentum_dependent'],child.flags['force_positive'])
        parameters=radial.RadialParameters(controls.vertex_r0,child.parameters.removal)
        edges.append(radial.radial_partition(child.parameters.momentum,parameters,target,mass,spec,
            hbarc=controls.coulomb_parameters.hbarc,split_removal_zero=child.flags['use_mb']))
    if config.do_coulomb:
        cap=coulomb.maximum_radius(controls.coulomb_parameters,target,mode=config.coulomb_rmax_mode)
        edges.append(jnp.atleast_1d(cap))
    boundaries=jnp.concatenate(edges) if edges else None
    return measure.vertex_rule(controls.vertex_r0,target,method=config.vertex_method,
                               order=rule.radius,boundaries=boundaries)


@jax.custom_jvp
def _with_vertex_endpoint(value, r0, derivative):
    return value


@_with_vertex_endpoint.defjvp
def _with_vertex_endpoint_jvp(primals,tangents):
    value,_,derivative = primals
    value_dot,r0_dot,_ = tangents
    return value,value_dot+derivative*r0_dot


def local_transfer_profile(rule, child):
    return (rule.uses_transfer_ring and child is not None
            and child.selection.algorithm.name=='genie::LocalFGM')


def histogram_transfer_profile(rule, child):
    return (rule.uses_transfer_ring and child is not None and
            child.selection.algorithm.name in ('genie::FGMBodekRitchie','genie::EffectiveSF'))


def validate_transfer_profile(rule, config, spec, child, *, qvalue, lepton_bin):
    if not rule.uses_transfer_ring:
        return
    if rule.split_vertex_lower and not local_transfer_profile(rule,child):
        raise ValueError('The lower Fermi distance split requires the LocalFGM transfer chart')
    if (config.use_averaged_tensor and config.average_over_nucleons and
            not (config.do_rpa or config.do_coulomb or lepton_bin or qvalue or spec.do_pauli or config.lindhard_local)
            and spec.binding_mode=='UseNuclearModel' and histogram_transfer_profile(rule,child)):
        return
    common = (config.average_over_nucleons and not config.use_averaged_tensor
              and not config.do_rpa and not config.do_coulomb and not lepton_bin
              and child is not None)
    if common and local_transfer_profile(rule,child):
        if (config.lindhard_local and config.pauli_local and spec.do_pauli
                and spec.target.a==2*spec.target.z and spec.binding_mode=='UseNuclearModel'
                and not child.flags['momentum_dependent']
                and (not child.flags['use_mb'] or child.flags['force_positive'])):
            return
        raise ValueError('Local transfer requires symmetric-density Pauli and Lindhard, constant '
                         'removal, and no active MB replacement')
    if common and not config.lindhard_local and not spec.do_pauli and not qvalue:
        if (spec.binding_mode in ('UseGroundStateRemnant','ValenciaStyleQValue')
                and child.selection.algorithm.name=='genie::SpectralFunc'):
            return
        if spec.binding_mode=='UseNuclearModel' and histogram_transfer_profile(rule,child):
            return
    raise ValueError('The transfer chart requires a supported generated bound-state and medium profile')


def require_transfer_refinement(result, coarse, fine, energy, cutoff, missing_target=False,
                                *, local=False):
    """Use a live quadrature axis in whichever angular chart the row takes."""
    if not coarse.uses_transfer_ring:
        return result
    stationary = (energy>cutoff) | missing_target
    moving_axes = ('momentum','transfer_energy','transfer_momentum','transfer_scan')
    stationary_axes = ('cosine','cosine_scan')
    moving_refined = any(getattr(fine,k)>getattr(coarse,k) for k in moving_axes)
    stationary_refined = any(getattr(fine,k)>getattr(coarse,k) for k in stationary_axes)
    ready = jnp.where(stationary,stationary_refined,moving_refined & (stationary_refined or not local))
    unavailable = (~ready) & (result.value_status<=Status.PHYSICAL_ZERO)
    return result._replace(value_status=jnp.where(unavailable,Status.UNQUALIFIED,result.value_status),
        gradient_status=jnp.where(unavailable,Status.UNQUALIFIED,result.gradient_status))


def integral(parameters, template, spec, energy, *, config=NativeConfig(),
             controls=Controls(), rule=Rule(), child=None, assets=None, state_table=None,
             lindhard_table=None, pauli_table=None, qvalue_parameters=None,
             fixed_radius=0., energy_bin=None, cosine_bin=None, _radial_part=None,
             endpoint_vertex_derivative=False, _ordinary_binding_invalid=False,
             _exact_histogram_momentum_endpoint=False, radial_panels=None, **options):
    """Owning deterministic integral over a free, fixed or generated state.

    At E > cutoff only the initial momentum is replaced by zero; a nuclear
    generated removal at r=0 remains live. Equality uses the full expectation.
    The native finite-throw estimator is a separate numerical profile.
    The private radial part is a checkpoint slice of already normalized weights.
    The endpoint option differentiates the unclipped continuous vertex law
    while preserving the independent medium and Coulomb tangents.
    ``radial_panels`` selects the reduced vertex rule of generated_vertex_rule;
    None keeps the native shell partition.
    """
    if type(endpoint_vertex_derivative) is not bool:
        raise TypeError('The native vertex derivative profile must be a static bool')
    target = spec.target
    if _radial_part is not None and (not config.average_over_nucleons or target.a==1):
        raise ValueError('Radial slices apply only to generated nuclear vertex integrals')
    if target.a == 1:
        spec = replace(spec, binding_mode='OnShell', do_pauli=False)
    if target.a > 1 and config.average_over_nucleons and child is None:
        raise ValueError('Resolve the actual IntegralNuclearModel child for this target')
    if child is not None and child.target != target:
        raise ValueError('Resolved nuclear measure target differs from Nieves target')
    validate_transfer_profile(rule,config,spec,child,qvalue=qvalue_parameters is not None,
                              lepton_bin=energy_bin is not None or cosine_bin is not None)
    local_transfer = local_transfer_profile(rule,child)
    histogram_transfer = histogram_transfer_profile(rule,child)
    if rule.uses_transfer_ring and not local_transfer and lindhard_table is None:
        raise ValueError('The transfer chart requires the resolved Lindhard table')
    if local_transfer and _radial_part is not None:
        raise ValueError('The Local transfer chart already integrates the whole vertex law')
    shift = _selected_shift(qvalue_parameters, target)
    hbarc = controls.coulomb_parameters.hbarc
    c_rule = gauss_legendre(rule.coulomb)
    opts = dict(options, hbarc=hbarc)
    mi = _mass(spec, options.get('initial_mass'), 'initial')
    mf = _mass(spec, options.get('final_mass'), 'final')
    ml = _mass(spec, options.get('lepton_mass'), 'lepton')

    def response(state, radius, potential):
        return angular_integral(parameters, state, spec, energy, radius=radius,
            potential=potential, relative_q_shift=shift, config=config,
            rule=rule, lindhard_table=lindhard_table,
            energy_bin=energy_bin,cosine_bin=cosine_bin,**opts)

    signed = _uses_signed_density(config, spec)

    def potential(radius):
        if not config.do_coulomb or target.a == 1:
            return jnp.asarray(0.), jnp.asarray(Status.OK), jnp.asarray(False)
        if rule.literal_coulomb:
            result = coulomb.literal_potential(controls.coulomb_parameters, target, radius,
                                               mode=config.coulomb_rmax_mode)
        else:
            result = coulomb.potential(controls.coulomb_parameters, target, radius,
                                  c_rule, mode=config.coulomb_rmax_mode)
        return result.values[0], result.value_status[0], (
            result.gradient_status[0] == Status.UNDEFINED_DERIVATIVE)

    if target.a == 1:
        radius = fixed_radius if not config.average_over_nucleons else 0.
        fixed = template if not config.average_over_nucleons else template._replace(
            momentum=jnp.zeros(3), removal=0.)
        return response(fixed,radius,jnp.asarray(0.))

    recoil_neutron=not target.neutron
    bound = spec.binding_mode != 'OnShell'

    def inputs(radius):
        vc, valid, tie = potential(radius)
        kf_initial, kf_final, pauli = template.kf_initial, template.kf_final, template.pauli_kf
        if bound and spec.binding_mode == 'ValenciaStyleQValue':
            if child.model_type == 1:
                kf_initial = general.local_fermi_momentum(radius,target,hbarc=hbarc)
                kf_final = fermi.local_species(target,radius,recoil_neutron,hbarc=hbarc)
            elif (child.selection.algorithm.name == 'genie::FGMBodekRitchie'
                    and child.flags['use_parametrization'] and target.a>=6):
                # The inherited LocalFermiMomentum calls the virtual
                # FermiMomentum override, including BR's species factor.
                kf_initial = general.parameterized_fermi_momentum(target)
                kf_final = general.parameterized_fermi_momentum(target,neutron=recoil_neutron)
            else:
                if state_table is None:
                    raise ValueError('Valencia binding requires the actual model Fermi table')
                kf_initial, _ = general.table_fermi_momentum(state_table, target)
                kf_final, _ = fermi.table_species(state_table,target,recoil_neutron)
        if bound and spec.do_pauli:
            if config.pauli_local:
                pauli = fermi.local_species(target,radius,recoil_neutron,hbarc=hbarc)
            else:
                if pauli_table is None:
                    raise ValueError('Actual PauliBlocker Fermi table required')
                pauli, _ = fermi.table_species(pauli_table,target,recoil_neutron)
        return template._replace(kf_initial=kf_initial,kf_final=kf_final,pauli_kf=pauli), vc, valid, tie

    if not config.average_over_nucleons:
        if child is None:
            vc, valid, tie=potential(fixed_radius)
            fixed=template
        else:
            fixed,vc,valid,tie=inputs(fixed_radius)
        potential_status = valid
        valid = potential_status != Status.INVALID_INPUT
        row = jax.lax.cond(potential_status <= Status.PHYSICAL_ZERO,
            lambda _: response(fixed,fixed_radius,vc),
            lambda _: _status(jnp.asarray(jnp.nan),valid,potential_status),None)
        return _status(row.values[0],valid & (row.value_status[0]!=Status.INVALID_INPUT),
                       row.value_status[0],tie |
                       (row.gradient_status[0]==Status.UNDEFINED_DERIVATIVE))

    missing_spectral_target=child.flags.get('native_missing_target_reset',False)

    def one_radius(radius, stationary):
        state, vc, potential_status, tie = inputs(radius)
        valid = potential_status != Status.INVALID_INPUT
        return jax.lax.cond(potential_status <= Status.PHYSICAL_ZERO,
            lambda _: integrate_state(radius, stationary, state, vc, valid, tie),
            lambda _: _status(jnp.asarray(jnp.nan),valid,potential_status), None)

    def integrate_state(radius, stationary, state, vc, valid, tie):
        if missing_spectral_target:
            reset=state._replace(momentum=jnp.zeros(3),removal=0.)
            row=response(reset,radius,vc)
            return _status(row.values[0],valid & (row.value_status[0]!=Status.INVALID_INPUT),
                           row.value_status[0],tie | (row.gradient_status[0]==Status.UNDEFINED_DERIVATIVE), signed_density=signed)
        name = child.selection.algorithm.name
        if histogram_transfer and not stationary:
            from .nuclear_nieves_histogram_transfer import expectation
            row = expectation(parameters,state,spec,energy,child,radius=radius,rule=rule,
                state_table=state_table,lindhard_table=lindhard_table,
                _exact_momentum_endpoint=_exact_histogram_momentum_endpoint,
                averaged_tensor=config.use_averaged_tensor,
                **dict(opts,initial_mass=mi,final_mass=mf,lepton_mass=ml,
                       q2_min=opts.get('q2_min',weak.NATIVE_Q2_MIN)))
            return _status(row.total,valid & (row.value_status[0]!=Status.INVALID_INPUT),
                           row.value_status[0],tie | (row.gradient_status[0]==Status.UNDEFINED_DERIVATIVE), signed_density=signed)
        removal_used = spec.binding_mode == 'UseNuclearModel'
        split_local = (name=='genie::LocalFGM' and rule.split_momentum and not stationary
                       and (not child.flags['use_mb'] or child.flags['force_positive']))
        if split_local:
            sample, partition_boundary = local_state_rule.local_response_rule(
                child,state,spec,radius,energy,order=rule.momentum,initial_mass=mi,
                final_mass=mf,lepton_mass=ml,hbarc=hbarc)
            tie |= partition_boundary
        elif name=='genie::SpectralFunc' and (stationary or not removal_used):
            if assets is None:
                raise ValueError('SpectralFunc requires verified joint assets')
            coord = 'removal' if stationary and removal_used else 'momentum'
            edges = None
            if rule.split_momentum and not stationary:
                contacts = local_state_rule.spectral_response_contacts(
                    state,spec,energy,assets.momentum[-1],initial_mass=mi,final_mass=mf,
                    lepton_mass=ml,q2_min=options.get('q2_min',weak.NATIVE_Q2_MIN))
                edges = contacts.edges
                tie |= contacts.derivative_boundary
                if rule.uses_transfer_ring:
                    from .nuclear_nieves_transfer import zero_energy_recoil_contact
                    first_kf,_ = fermi.table_species(lindhard_table,target,True)
                    contact = zero_energy_recoil_contact(first_kf,mi,mf)
                    edges = jnp.concatenate((edges,jnp.atleast_1d(contact)))
            marginal = spectral.marginal_rule(assets,coordinate=coord,order=rule.momentum,
                                               boundaries=edges)
            dummy = jnp.zeros_like(marginal.nodes)
            sample = measure.StateRule(
                marginal.nodes if coord=='momentum' else dummy,
                marginal.nodes if coord=='removal' else dummy,
                marginal.weights,marginal.normalization,marginal.valid)
        else:
            marginal_coordinate=None
            order=rule.momentum
            if name=='genie::SpectralFunc1d':
                if stationary and removal_used and not child.spec.use_rfg_removal:
                    # Both the clipped momentum density and the removal
                    # are piecewise cubic on the prepared union of knots.
                    # w^(2*n-1) times the density has degree at most 6*n.
                    marginal_coordinate='removal'
                    order=3*rule.momentum+1
                elif not stationary and (not removal_used or child.spec.use_rfg_removal):
                    # p^(2*n-1) times a cubic requires n+2 Legendre nodes.
                    marginal_coordinate='momentum'
                    order=rule.momentum+2
            sample=measure.conditional_rule(child,radius,mass=mi,table=state_table,
                assets=assets,nucleus_mass=state.nucleus_mass,order=order,hbarc=hbarc)
            if marginal_coordinate is not None:
                coordinates=getattr(sample,marginal_coordinate)
                active=sample.weights>0
                low=jnp.min(jnp.where(active,coordinates,jnp.inf))
                high=jnp.max(jnp.where(active,coordinates,-jnp.inf))
                compact=measure.gaussian_rule_from_measure(coordinates,sample.weights,
                                                          low,high,rule.momentum)
                inactive=jnp.zeros_like(compact.nodes)
                if marginal_coordinate=='momentum':
                    removal=sample.removal[jnp.argmax(sample.weights)] if removal_used else state.removal
                    momentum,removals=compact.nodes,inactive+removal
                else:
                    momentum,removals=inactive,compact.nodes
                sample=measure.StateRule(momentum,removals,compact.weights,
                                           sample.normalization,sample.valid&compact.valid)
        constant_removal=(not removal_used or name in ('genie::FGMBodekRitchie','genie::EffectiveSF')
            or (name=='genie::SpectralFunc1d' and child.spec.use_rfg_removal)
            or (name=='genie::LocalFGM' and not child.flags['momentum_dependent']
                and not child.flags['use_mb']))
        if stationary and constant_removal:
            removal = (sample.removal[jnp.argmax(sample.weights)]
                       if spec.binding_mode=='UseNuclearModel' else state.removal)
            row = response(state._replace(momentum=jnp.zeros(3),removal=removal),radius,vc)
            return _status(row.values[0], valid & sample.valid &
                (row.value_status[0] != Status.INVALID_INPUT), row.value_status[0],
                tie | (row.gradient_status[0] == Status.UNDEFINED_DERIVATIVE), signed_density=signed)
        def one_momentum(item):
            p, removal, weight = item
            actual = state._replace(removal=removal)
            def active(_):
                if stationary:
                    return response(actual._replace(momentum=jnp.zeros(3)), radius, vc)
                return jax.lax.cond(p==0.,
                    lambda _: response(actual._replace(momentum=jnp.zeros(3)),radius,vc),
                    moving,None)
            def moving(_):
                if rule.uses_transfer_ring and not local_transfer:
                    from .nuclear_nieves_transfer import momentum_average
                    orders=(rule.transfer_energy,rule.transfer_momentum,rule.transfer_scan)
                    physics={name:value for name,value in opts.items()
                             if name not in ('initial_mass','final_mass','lepton_mass')}
                    return momentum_average(parameters,actual,spec,energy,p,orders=orders,radius=radius,
                        lindhard_table=lindhard_table,initial_mass=mi,final_mass=mf,lepton_mass=ml,**physics)
                axial = actual._replace(momentum=jnp.array([0.,0.,p]))
                if rule.split_orientation:
                    directions = _split_orientation_rule(
                        axial,p,spec,energy,order=rule.orientation,initial_mass=mi,
                        final_mass=mf,lepton_mass=ml,
                        q2_min=options.get('q2_min',weak.NATIVE_Q2_MIN),
                    )
                    longitudinal = p * directions.cosine
                    weights = directions.weights
                    orientation_boundary = directions.degenerate
                else:
                    initial = com.bind(axial,spec,mi)
                    invariant = initial.energy**2-p*p
                    safe_e = jnp.where(energy>0,energy,1.)
                    projected = initial.energy+(invariant-(mf+ml)**2)/(2*safe_e)
                    cut = projected/jnp.where(p>0,p,1.)
                    cosmax = jnp.where(initial.valid & (p>0.),cut,1.)
                    directions = measure.isotropic_rule(p,cosine_order=rule.orientation,
                        azimuth_order=2,cosine_edges=jnp.atleast_1d(cosmax))
                    # Initial azimuth integrates to one by beam-axis symmetry.
                    longitudinal = directions.vectors.reshape(-1,2,3)[:,0,2]
                    weights = directions.weights.reshape(-1,2).sum(axis=1)
                    orientation_boundary = jnp.asarray(False)
                transverse=_positive_sqrt(p*p-longitudinal*longitudinal)
                vectors=jnp.stack((transverse,jnp.zeros_like(longitudinal),longitudinal),axis=1)
                def angular(item):
                    vector, weight = item
                    def active_direction(_):
                        current=actual._replace(momentum=vector)
                        return response(current,radius,vc)
                    return jax.lax.cond(weight>0.,active_direction,
                        lambda _: _status(jnp.asarray(0.),jnp.asarray(True)),None)
                rows = jax.lax.map(jax.checkpoint(angular),(vectors,weights))
                result = _collapse(weights,rows,signed_density=signed)
                return _status(result.values[0],directions.valid &
                    (result.value_status[0]!=Status.INVALID_INPUT),result.value_status[0],
                    orientation_boundary | (result.gradient_status[0]==Status.UNDEFINED_DERIVATIVE), signed_density=signed)
            return jax.lax.cond(weight > 0, active,
                lambda _: _status(jnp.asarray(0.), jnp.asarray(True)), None)
        rows = jax.lax.map(jax.checkpoint(one_momentum), (sample.momentum, sample.removal, sample.weights))
        row = _collapse(sample.weights, rows,signed_density=signed)
        return _status(row.values[0], valid & sample.valid & (row.value_status[0] != Status.INVALID_INPUT),
                       row.value_status[0], tie | (row.gradient_status[0] == Status.UNDEFINED_DERIVATIVE), signed_density=signed)

    cut = controls.influence_cutoff
    def full(_):
        if local_transfer:
            from .nuclear_nieves_local_transfer import stock_expectation
            return stock_expectation(parameters,template,spec,energy,child,config=config,rule=rule,
                r0=controls.vertex_r0,relative_q_shift=shift,endpoint=lambda r:one_radius(r,False),
                endpoint_vertex_derivative=endpoint_vertex_derivative,
                **dict(opts,initial_mass=mi,final_mass=mf,lepton_mass=ml))
        # All supported nonlocal state laws and their binding Fermi sources
        # are radius-independent. When the response also only uses table
        # inputs, the normalized vertex expectation is its value at one
        # radius, with an exact zero R0 tangent.
        radial_constant = name != 'genie::LocalFGM' and not (
            config.do_coulomb or (bound and (config.do_rpa or config.lindhard_local
                                    or (spec.do_pauli and config.pauli_local))))
        if radial_constant and _radial_part is None:
            row = one_radius(jnp.asarray(0.),False)
            r0 = jnp.asarray(controls.vertex_r0)
            valid = jnp.isfinite(r0*target.a**(1/3)) & (r0>0.)
            if config.vertex_method=='density':
                valid &= nuclear_vertex_policy.realistic_envelope(r0,target).valid
            return _status(row.values[0],valid & (row.value_status[0]!=Status.INVALID_INPUT),
                           row.value_status[0],row.gradient_status[0]==Status.UNDEFINED_DERIVATIVE)
        exact = jnp.asarray(False)
        r0 = jnp.asarray(controls.vertex_r0)
        if endpoint_vertex_derivative:
            clipped = (nuclear_vertex_policy.realistic_envelope(r0,target).clipped
                       if config.vertex_method=='density' else jnp.asarray(False))
            exact = ~clipped & jnp.isfinite(r0) & (r0>0.)
            # Only the native vertex-coordinate tangent is replaced. A
            # shared XML leaf still reaches the Coulomb provider separately.
            vertex_r0 = jnp.where(exact,jax.lax.stop_gradient(r0),r0)
            vertex_controls = controls._replace(vertex_r0=vertex_r0)
        else:
            vertex_controls = controls
        vertex = (generated_vertex_rule(child,vertex_controls,config,rule,mi) if radial_panels is None else
                  generated_vertex_rule(child,vertex_controls,config,rule,mi,radial_panels=radial_panels))
        r,w = vertex.radius,vertex.weights
        include_endpoint = jnp.asarray(True)
        if _radial_part is not None:
            start,size = _radial_part
            first = jnp.argmax(w>0.)
            include_endpoint = (start<=first) & (first<start+size)
            padding = (-r.size)%size
            r = jax.lax.dynamic_slice_in_dim(jnp.pad(r,(0,padding)),start,size)
            w = jax.lax.dynamic_slice_in_dim(jnp.pad(w,(0,padding)),start,size)
        rows = jax.lax.map(jax.checkpoint(lambda node: jax.lax.cond(node[1] > 0,
            lambda _: one_radius(node[0], False),
            lambda _: _status(jnp.asarray(0.), jnp.asarray(True)), None)),
            (r,w))
        row = _collapse(w, rows)
        value = row.values[0]
        endpoint_boundary = jnp.asarray(False)
        if endpoint_vertex_derivative:
            def boundary_term():
                speed = target.a**(1/3)*(3 if config.vertex_method=='density' else 1)
                edge = r0*speed
                radial_law = SimpleNamespace(method=config.vertex_method)
                norm = radial_boundary.vertex_normalization(target,radial_law,edge)
                rho = general.density(edge,target) if config.vertex_method=='density' else 1.
                endpoint = jax.lax.cond(include_endpoint,
                    lambda:one_radius(edge,False),
                    lambda:_status(jnp.asarray(0.),jnp.asarray(True)))
                accepted = (endpoint.value_status[0]<=Status.PHYSICAL_ZERO)&(norm>0.)
                coefficient = edge*edge*rho*speed*(endpoint.values[0]-value)/jnp.where(norm>0.,norm,1.)
                accepted &= jnp.isfinite(coefficient)
                return jnp.where(accepted,coefficient,0.),~accepted
            derivative,endpoint_boundary = jax.lax.cond(exact & vertex.valid & (
                row.value_status[0]<=Status.PHYSICAL_ZERO),boundary_term,
                lambda:(jnp.asarray(0.),jnp.asarray(False)))
            value = _with_vertex_endpoint(value,r0,derivative)
        return _status(value,vertex.valid & (row.value_status[0]!=Status.INVALID_INPUT),
            row.value_status[0],vertex.derivative_boundary | endpoint_boundary |
            (row.gradient_status[0]==Status.UNDEFINED_DERIVATIVE))
    name=child.selection.algorithm.name
    full_route=full
    if _ordinary_binding_invalid:
        if name!='genie::SpectralFunc' or spec.binding_mode!='UseNuclearModel':
            raise ValueError('Immutable bad support applies to the joint spectral remnant law')

        def full_route(_):
            return _status(jnp.asarray(jnp.nan),False)
    elif (not missing_spectral_target and name in ('genie::SpectralFunc','genie::SpectralFunc1d')
          and spec.binding_mode=='UseNuclearModel'):
        if assets is None:
            raise ValueError('Spectral fold requires verified model assets')
        if name=='genie::SpectralFunc':
            support=spectral.remnant_binding_support(assets,template.nucleus_mass,mi)
            certified=jnp.asarray(True)
        else:
            support=sf1d_sampler.remnant_binding_domain(assets,child.parameters,child.spec,
                                                       template.nucleus_mass,mi)
            certified=support.certified

        def full_route(_):
            # Retain positive-mass native-invalid support in the disposition,
            # including branches where no Gaussian node visits that support.
            invalid = certified & support.has_spacelike_support
            row=jax.lax.cond(support.valid & certified & ~invalid, full,
                lambda _: _status(jnp.asarray(jnp.nan),support.valid & ~invalid,Status.UNSUPPORTED),None)
            return row._replace(gradient_status=jnp.where(
                (row.value_status<=Status.PHYSICAL_ZERO)&support.touches_lightcone,
                Status.UNDEFINED_DERIVATIVE,row.gradient_status))
    elif (not missing_spectral_target and bound and (name != 'genie::LocalFGM'
            or spec.binding_mode in ('UseNuclearModel','UseGroundStateRemnant','ValenciaStyleQValue'))):
        if name == 'genie::LocalFGM':
            vertex_factor = 3 if config.vertex_method == 'density' else 1
            end = controls.vertex_r0*target.a**(1/3)*vertex_factor
            # A finite declared Local profile can lack a full support
            # certificate. Classify that omission separately from malformed
            # physical controls or a proved positive bad state interval.
            finite_local = (jnp.isfinite(end)&(end>0.)&jnp.isfinite(hbarc)&(hbarc>0.)
                &jnp.isfinite(template.nucleus_mass)&(template.nucleus_mass>0.)
                &jnp.isfinite(child.parameters.removal)
                &jnp.all(jnp.isfinite(jnp.asarray(child.parameters.momentum))))
            if spec.binding_mode=='UseGroundStateRemnant':
                support = binding_domain.local_generated_momentum_support(child,end,mi,hbarc=hbarc)
                domain = binding_domain.independent_binding(support,template,spec,mi)
            elif spec.binding_mode=='ValenciaStyleQValue':
                domain = binding_domain.local_valencia_binding_domain(
                    child,end,template.nucleus_mass,template.isobar_mass,mi,hbarc=hbarc)
            elif child.flags['use_mb'] and not child.flags['force_positive']:
                domain = binding_domain.local_mb_remnant_domain(
                    child,end,template.nucleus_mass,mi,hbarc=hbarc)
            elif child.flags['momentum_dependent']:
                domain = binding_domain.local_correlated_remnant_domain(
                    child,end,template.nucleus_mass,mi,hbarc=hbarc)
            else:
                support = binding_domain.local_constant_momentum_support(child,end,hbarc=hbarc)
                held = template._replace(removal=child.parameters.removal)
                domain = binding_domain.independent_binding(support,held,spec,mi)
        else:
            # The nonlocal accepted law and Valencia Fermi source are
            # radius-independent. Check positive tails beyond rule nodes.
            support_state, _, _, _ = inputs(jnp.asarray(0.))
            domain = binding_domain.generated(child,support_state,spec,mi,
                                               table=state_table,assets=assets)
        usable_inputs = finite_local if name=='genie::LocalFGM' else domain.valid

        def full_route(_):
            invalid = domain.valid & domain.has_invalid_support
            row = jax.lax.cond(domain.valid & ~invalid,full,
                lambda _: _status(jnp.asarray(jnp.nan),usable_inputs & ~invalid,Status.UNSUPPORTED),None)
            return row._replace(gradient_status=jnp.where(
                (row.value_status<=Status.PHYSICAL_ZERO)&domain.touches_lightcone,
                Status.UNDEFINED_DERIVATIVE,row.gradient_status))
    def stationary_route(_):
        return one_radius(jnp.asarray(0.), True)

    if name=='genie::LocalFGM' and child.flags['use_mb'] and not child.flags['force_positive']:
        def proposal_guard(response_rule, *, radius=None, radius_end=None):
            domain = binding_domain.local_mb_proposal_domain(child,template.nucleus_mass,mi,
                radius=radius,radius_end=radius_end,hbarc=hbarc)
            invalid = domain.valid & domain.has_nonreal_support
            row = jax.lax.cond(domain.valid & ~invalid,
                response_rule,lambda:_status(jnp.asarray(jnp.nan),~invalid,Status.UNSUPPORTED))
            return row._replace(gradient_status=jnp.where(
                (row.value_status<=Status.PHYSICAL_ZERO)&domain.touches_proposal_edge,
                Status.UNDEFINED_DERIVATIVE,row.gradient_status))

        if spec.binding_mode!='UseNuclearModel':
            regular_full = full_route

            def full_route(_):
                end = controls.vertex_r0*target.a**(1/3)*(3 if config.vertex_method=='density' else 1)
                return proposal_guard(lambda:regular_full(None),radius_end=end)

        def stationary_route(_):
            return proposal_guard(lambda:one_radius(jnp.asarray(0.),True),radius=jnp.asarray(0.))

    row = jax.lax.cond(energy > cut,stationary_route,full_route,None)
    slice_valid=jnp.asarray(True) if _radial_part is None else energy<=cut
    return _status(row.values[0],jnp.isfinite(cut)&jnp.isfinite(energy)&(energy>0)&slice_valid
                   & (row.value_status[0] != Status.INVALID_INPUT),
                   row.value_status[0], (energy == cut) |
                   (row.gradient_status[0] == Status.UNDEFINED_DERIVATIVE))


def checked_integral(parameters, template, spec, energy, *, coarse=Rule(),
                     fine=Rule(8, 8, 8, 24, 16, 64), rtol=1e-5, atol=0., **options):
    """Report observed quadrature change and retain failed child statuses."""
    if (any(a>b for a,b in zip(astuple(coarse),astuple(fine))) or coarse==fine
            or coarse.uses_transfer_ring!=fine.uses_transfer_ring or coarse.literal_coulomb!=fine.literal_coulomb):
        raise ValueError('Require at least one rule refinement within the same angular chart')
    a = integral(parameters,template,spec,energy,rule=coarse,**options)
    b = integral(parameters,template,spec,energy,rule=fine,**options)
    result = _compare(a,b,rtol,atol).prediction
    controls = options.get('controls',Controls())
    child = options.get('child')
    missing = child is not None and child.flags.get('native_missing_target_reset',False)
    return require_transfer_refinement(result,coarse,fine,energy,controls.influence_cutoff,missing,
                                       local=local_transfer_profile(coarse,child))
