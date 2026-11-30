"""Exact two-body lab energy projection of a fixed-state invariant Q² rate."""
from typing import NamedTuple

import jax
import jax.numpy as jnp


class EnergyProjection(NamedTuple):
    transfer_center: object
    transfer_slope: object
    energy_center: object
    energy_parallel: object
    energy_transverse: object
    valid: object
    open_phase_space: object

    @property
    def q2_bounds(self):
        return (jnp.maximum(0., self.transfer_center-self.transfer_slope),
                jnp.maximum(0., self.transfer_center+self.transfer_slope))

    def energy_bin_joins(self, lower, upper):
        """Azimuthal extrema contact the requested energy edges at these Q²."""
        return self.affine_energy_joins(jnp.array([lower, upper]), jnp.zeros(2))

    def affine_energy_joins(self, intercept, slope):
        """Azimuthal envelope contacts an energy boundary affine in Q²."""
        parallel = self.energy_parallel + slope*self.transfer_slope
        transverse = self.energy_transverse
        squared_span = parallel**2 + transverse**2
        offsets = intercept + slope*self.transfer_center - self.energy_center
        discriminant = squared_span - offsets**2
        root = _positive_root(discriminant)
        scale = jnp.where(squared_span > 0, squared_span, 1.)
        middle = parallel*offsets/scale
        spread = transverse*root/scale
        positions = jnp.stack((middle-spread, middle+spread))
        accepted = (discriminant >= 0) & (squared_span > 0)
        return jnp.where(accepted, self.transfer_center-self.transfer_slope*positions, self.q2_bounds[0]).ravel()

    def energy_bin_fraction(self, q2, lower, upper):
        """Exact azimuth fraction at a given invariant transfer."""
        cosine = (self.transfer_center-q2)/jnp.where(self.transfer_slope > 0, self.transfer_slope, 1.)
        center = self.energy_center + self.energy_parallel*cosine
        width = self.energy_transverse * _positive_root(1-cosine**2)
        safe_width = jnp.where(width > 0, width, 1.)
        left = (lower-center)/safe_width
        right = (upper-center)/safe_width
        fraction = (_clipped_acos(left)-_clipped_acos(right))/jnp.pi
        at_center = (center >= lower) & (center <= upper)
        return jnp.where((lower < upper) & self.open_phase_space,
                         jnp.where(width > 0, fraction, at_center), 0.)


class EnergyDensityRule(NamedTuple):
    transfer: object
    weights: object
    singular: object
    derivative_boundary: object


def energy_density_rule(projection, outgoing, transfer_edges, rule):
    """Push a native Q² density into outgoing energy at explicit fixed hit state.

    With c the COM cosine, the conditional azimuth density is proportional to
    the inverse square root of a quadratic in c. An angle substitution
    cancels that square root exactly on each supplied transfer panel.
    """
    center = projection.energy_center
    parallel = projection.energy_parallel
    transverse = projection.energy_transverse
    span2 = parallel**2 + transverse**2
    span = _positive_root(span2)
    difference = outgoing-center
    tscale = projection.transfer_slope
    support = projection.open_phase_space & (span > 0.)
    plane = _positive_root(span2-difference**2)
    safe_span2 = jnp.where(span2 > 0.,span2,1.)
    contact_center = parallel*difference/safe_span2
    contact_width = transverse*plane/safe_span2

    def noncollinear():
        cosine = (projection.transfer_center-transfer_edges)/jnp.where(tscale>0.,tscale,1.)
        normalized = (cosine-contact_center)/jnp.where(contact_width > 0.,contact_width,1.)
        angles = _clipped_acos(normalized)
        widths = jnp.diff(angles)
        angle = angles[:-1,None]+widths[:,None]*rule.nodes
        coordinates = contact_center+contact_width*jnp.cos(angle)
        nodes = projection.transfer_center-tscale*coordinates
        # The panel limits have already been solved analytically. Bound only
        # this internal inverse reconstruction against endpoint roundoff.
        nodes = jnp.clip(nodes,transfer_edges[:-1,None],transfer_edges[1:,None])
        active = support & (plane > 0.)
        weights = jnp.where(active,widths[:,None]*(tscale/(jnp.pi*jnp.where(span>0.,span,1.)))*rule.weights,0.)
        boundary = support & ((span2 == difference**2) | ((plane>0.) & jnp.any(jnp.abs(normalized) == 1.)))
        return EnergyDensityRule(nodes,weights,jnp.asarray(False),boundary)

    def collinear():
        coordinate = difference/jnp.where(parallel != 0.,parallel,1.)
        transfer = projection.transfer_center-tscale*coordinate
        low,high = transfer_edges[0],transfer_edges[-1]
        bounded = jnp.clip(transfer,low,high)
        active = support & (transfer >= low) & (transfer <= high) & (high > low)
        node = jnp.full((len(transfer_edges)-1,len(rule.nodes)),bounded)
        weights = jnp.zeros_like(node).at[0,0].set(jnp.where(active,tscale/jnp.where(span>0.,span,1.),0.))
        singular = projection.open_phase_space & (span == 0.) & (difference == 0.) & (high > low)
        boundary = support & ((transfer == low) | (transfer == high) |
                              (active & jnp.any(transfer == transfer_edges[1:-1])))
        return EnergyDensityRule(node,weights,singular,boundary)

    return jax.lax.cond(transverse > 0.,noncollinear,collinear)

def lab_transfer_at_cosine(beam, outgoing, lepton_mass, cosine):
    """Transfer at an outgoing energy and laboratory scattering cosine."""
    incoming = _positive_root((beam-lepton_mass)*(beam+lepton_mass))
    outgoing_p = _positive_root((outgoing-lepton_mass)*(outgoing+lepton_mass))
    return 2*(beam*outgoing-lepton_mass**2-incoming*outgoing_p*jnp.asarray(cosine))


def energy_density_direction_joins(beam, outgoing, hit_energy, momentum, hit_mass,
                                   lepton_mass, recoil_mass, q2_cutoff, upper, *, q2_contacts=(), incident_mass=None):
    """Polar-direction contacts of fixed Eprime and its live transfer floor.

    The unconstrained energy envelope follows P·kprime = (P²+m²-Mf²)/2.
    The floor contact fixes the lab scattering angle from Q², leaving the
    plane (p_hit+q)²=Mf² in the outgoing azimuth. Both contact equations
    reduce to quadratics in the initial nucleon direction cosine.
    """
    offset = lepton_mass**2 if incident_mass is None else (incident_mass**2+lepton_mass**2)/2
    incident_mass = lepton_mass if incident_mass is None else incident_mass
    incoming = _positive_root((beam-incident_mass)*(beam+incident_mass))
    outgoing_p2 = (outgoing-lepton_mass)*(outgoing+lepton_mass)
    kp = incoming*momentum
    energy_intercept = ((beam+hit_energy)*outgoing -
                        (hit_mass**2+2*offset+2*beam*hit_energy-recoil_mass**2)/2)
    energy_middle = kp*(outgoing_p2-energy_intercept)
    energy_constant = energy_intercept**2-(incoming**2+momentum**2)*outgoing_p2

    transfers = jnp.concatenate((jnp.atleast_1d(q2_cutoff),jnp.asarray(q2_contacts)))
    projected = (beam*outgoing-offset-transfers/2)/jnp.where(incoming>0.,incoming,1.)
    transverse2 = outgoing_p2-projected**2
    qz = incoming-projected
    transfer_intercept = (hit_energy*(beam-outgoing)+(hit_mass**2-recoil_mass**2-transfers)/2)
    transfer_middle = transfer_intercept*momentum*qz
    transfer_quadratic = momentum**2*(qz**2+transverse2)
    transfer_constant = transfer_intercept**2-momentum**2*transverse2

    # Each equation is a*c²−2*b*c+d=0. Rejected roots collapse to
    # the lower endpoint rather than contributing any polar measure.
    a = jnp.concatenate((jnp.atleast_1d(kp**2),transfer_quadratic))
    b = jnp.concatenate((jnp.atleast_1d(energy_middle),transfer_middle))
    d = jnp.concatenate((jnp.atleast_1d(energy_constant),transfer_constant))
    valid = jnp.concatenate((jnp.atleast_1d(outgoing_p2>0.),(transverse2>=0.)&(transfers>=q2_cutoff)))
    disc = b*b-a*d
    span = _positive_root(disc)
    safe_a = jnp.where(a>0.,a,1.)
    roots = jnp.stack(((b-span)/safe_a,(b+span)/safe_a))
    accepted = valid & (a>0.) & (disc>=0.)
    roots = jnp.where(accepted,roots,-1.)
    return jnp.sort(jnp.concatenate((jnp.array([-1.,upper]),jnp.clip(roots.ravel(),-1.,upper))))


def ground_remnant_pauli_total_momentum_joins(beam, nucleus_mass, remnant_mass,
                                             recoil_mass, kf, q2_cutoff):
    """Massless full-total recoil-sphere contacts for ground-remnant binding.

    At final energy Ef=hypot(Mf,kF), the transfer-face sphere contact is
    2*kF*p*cos(gamma)=A+2*B*R, R=hypot(Mr,p). Its endpoint equation is
    (B²-kF²)*R²+A*B*R+A²/4+kF²*Mr²=0. The two faces are the transfer
    floor and the massless backward-lepton boundary. Squared extraneous
    roots only subdivide the original accepted law.
    """
    recoil_energy = jnp.hypot(recoil_mass, kf)
    remnant_coefficient = nucleus_mass-recoil_energy
    face_coefficient = jnp.array([remnant_coefficient, remnant_coefficient+2.*beam])
    face_floor = jnp.array([q2_cutoff, 0.])
    quadratic = face_coefficient**2-kf**2
    face_constant = -(quadratic+remnant_mass**2+face_floor)
    linear = face_constant*face_coefficient
    intercept = face_constant**2/4.+kf**2*remnant_mass**2
    # The expanded b²-4ac subtracts large, nearly equal terms. Factoring
    # the exact recoil-sphere discriminant retains its nonnegative form.
    discriminant = kf**2*((quadratic-remnant_mass**2+face_floor)**2
                          + 4.*face_floor*remnant_mass**2)
    radical = _positive_root(discriminant)
    product_root = -.5*(linear+jnp.where(linear>=0.,radical,-radical))
    first = product_root/jnp.where(quadratic!=0.,quadratic,1.)
    second = intercept/jnp.where(product_root!=0.,product_root,1.)
    roots = jnp.stack((first,second))
    allowed = (discriminant>=0.) & (quadratic!=0.)
    kinetic = jnp.where(allowed & (roots>=remnant_mass),roots-remnant_mass,0.)
    contacts = _positive_root(kinetic*(2.*remnant_mass+kinetic)).ravel()
    opening = jnp.maximum(nucleus_mass-recoil_energy+beam-remnant_mass,0.)
    endpoint = _positive_root(opening*(2.*remnant_mass+opening))
    return jnp.concatenate((contacts,jnp.atleast_1d(endpoint)))


def on_shell_pauli_total_momentum_joins(beam, hit_mass, recoil_mass, kf, q2_cutoff):
    """Incoming momenta at the two massless transfer faces of the recoil sphere.

    At a final nucleon momentum kF a collinear contact obeys
    B sqrt(Mi²+p²) = D ± kF p. B is Ef on the lower transfer face
    and Ef-2E on the backward lepton face. A vanishing quadratic
    coefficient leaves one finite root of the energy equation.
    """
    final_energy = jnp.hypot(recoil_mass, kf)
    b = jnp.array([final_energy, final_energy - 2. * beam])
    q = jnp.array([q2_cutoff, 0.])
    g = (b - kf) * (b + kf)
    d = .5 * (g + hit_mass**2 + q)
    # Factoring avoids loss of the low-Q² opening for equal nucleon masses.
    radical = .5 * _positive_root((g - hit_mass**2 + q)**2 + 4. * q * hit_mass**2)
    safe_g = jnp.where(g != 0., g, 1.)
    energy = jnp.stack(((b*d + kf*radical)/safe_g, (b*d - kf*radical)/safe_g))
    momenta = jnp.abs(jnp.stack(((kf*d + b*radical)/safe_g, (kf*d - b*radical)/safe_g)))
    # When one root runs to infinity, rationalization preserves the finite
    # energy without subtracting nearly equal terms at the backward face.
    conjugates = jnp.stack((b*d - kf*radical, b*d + kf*radical))
    constant = d*d + kf*kf*hit_mass**2
    rational = constant / jnp.where(conjugates != 0., conjugates, 1.)
    near_linear = jnp.abs(g) < 1e-6 * (b*b + kf*kf)
    finite = near_linear & (jnp.sign(b*d)*jnp.sign(conjugates)>0.) & (
            jnp.abs(conjugates)>=jnp.abs(b*d))
    energy = jnp.where(finite, rational, energy)
    p_from_energy = _positive_root((energy-hit_mass)*(energy+hit_mass))
    roots = jnp.where((energy>=hit_mass) & ((g!=0.) | finite),
                      jnp.where(finite, p_from_energy, momenta), 0.)
    opening = jnp.maximum(final_energy-beam-hit_mass, 0.)
    return jnp.concatenate((roots.ravel(), jnp.atleast_1d(_positive_root(opening*(2.*hit_mass+opening)))))


def ground_remnant_pauli_momentum_join(beam, outgoing, nucleus_mass, remnant_mass, recoil_mass, kf):
    """Momentum where an Eprime slice meets the exact final-energy Pauli gate."""
    recoil_energy = jnp.hypot(recoil_mass,kf)
    kinetic = (nucleus_mass-remnant_mass)+beam-outgoing-recoil_energy
    allowed = kinetic > 0.
    safe = jnp.where(allowed,kinetic,0.)
    return _positive_root(safe*(2*remnant_mass+safe))


def on_shell_energy_density_momentum_joins(beam, outgoing, lepton_mass, hit_mass, recoil_mass, q2_cutoff, *, q2_contacts=(), incident_mass=None):
    """Solve the lab recoil sphere's Eprime contacts for an on-shell hit."""
    omega = beam-outgoing
    offset = lepton_mass**2 if incident_mass is None else (incident_mass**2+lepton_mass**2)/2
    incident_mass = lepton_mass if incident_mass is None else incident_mass
    incoming_p = _positive_root((beam-incident_mass)*(beam+incident_mass))
    outgoing_p = _positive_root((outgoing-lepton_mass)*(outgoing+lepton_mass))
    center = 2*(beam*outgoing-offset)
    width = 2*incoming_p*outgoing_p
    lower, upper = jnp.maximum(0.,center-width),center+width
    q2 = jnp.concatenate((jnp.array([jnp.maximum(lower,q2_cutoff),upper]),jnp.asarray(q2_contacts)))
    b = (hit_mass**2-recoil_mass**2-q2)/2
    c = b*b+hit_mass**2*(omega**2+q2)
    linear = omega*b
    # Q² Ehit² − 2 omega b Ehit − c = 0. The negative
    # root cannot describe an incoming hit of positive energy.
    radical = _positive_root(linear*linear+q2*c)
    plus, minus = radical+linear,radical-linear
    roots = jnp.where(linear>=0.,plus/jnp.where(q2>0.,q2,1.),
                      c/jnp.where(minus>0.,minus,1.))
    active = (outgoing_p>0.) & (q2>=q2[0]) & (q2<=upper) & (q2>0.)
    hit_energy = jnp.concatenate((jnp.where(active,roots,0.),jnp.atleast_1d(recoil_mass-omega)))
    return _positive_root(jnp.maximum(0.,hit_energy-hit_mass)*(hit_energy+hit_mass))


def on_shell_pauli_momentum_join(beam, outgoing, hit_mass, recoil_mass, kf):
    """On-shell hit momentum above which the final energy clears Pauli."""
    required = outgoing-beam+jnp.hypot(recoil_mass,kf)
    return _positive_root(jnp.maximum(0.,required-hit_mass)*(required+hit_mass))


def ground_remnant_energy_density_momentum_joins(beam, outgoing, lepton_mass, recoil_mass,
                                                   nucleus_mass, remnant_mass, q2_cutoff, *, q2_contacts=(), incident_mass=None):
    """Momentum contacts for a fixed Eprime and a ground-state remnant.

    A lab transfer with energy omega and magnitude q can reach the recoil
    mass shell iff |G| <= p*q, where G=E_hit*omega+(m_hit²-Mf²-Q²)/2.
    With T the remnant kinetic energy, G=G(0)-(M_A+omega)*T
    and p²=T*(2*M_remnant+T). Each endpoint transfer gives a quadratic
    in T. The recoil-energy opening is another exact radial boundary.
    """
    omega = beam-outgoing
    offset = lepton_mass**2 if incident_mass is None else (incident_mass**2+lepton_mass**2)/2
    incident_mass = lepton_mass if incident_mass is None else incident_mass
    incoming_p = _positive_root((beam-incident_mass)*(beam+incident_mass))
    outgoing_p = _positive_root((outgoing-lepton_mass)*(outgoing+lepton_mass))
    center = 2*(beam*outgoing-offset)
    width = 2*incoming_p*outgoing_p
    lab_min,lab_max = jnp.maximum(0.,center-width),center+width
    transfers = jnp.concatenate((jnp.array([jnp.maximum(lab_min,q2_cutoff),lab_max]),jnp.asarray(q2_contacts)))
    q2_spatial = omega**2+transfers
    m_at_zero = nucleus_mass-remnant_mass
    base = m_at_zero*omega+(m_at_zero**2-recoil_mass**2-transfers)/2
    slope = nucleus_mass+omega
    a = slope**2-q2_spatial
    b = base*slope+q2_spatial*remnant_mass
    discriminant = b*b-a*base**2
    stable = b+jnp.copysign(_positive_root(discriminant),b)
    roots = jnp.stack((stable/jnp.where(a!=0.,a,1.),
                       base**2/jnp.where(stable!=0.,stable,1.)))
    active = (a>0.) & (discriminant>=0.) & (stable!=0.) & (outgoing_p>0.)
    active &= (transfers>=transfers[0]) & (transfers<=lab_max)
    kinetic = jnp.where(active,roots,0.)
    opening = m_at_zero+omega-recoil_mass
    kinetic = jnp.maximum(0.,jnp.concatenate((kinetic.ravel(),jnp.atleast_1d(opening))))
    return _positive_root(kinetic*(2*remnant_mass+kinetic))


def stationary_energy_branches(energy, cosine, lepton_mass, target_mass):
    """Outgoing energies and |dQ²/dcos| on both stationary elastic branches."""
    incident = _positive_root((energy-lepton_mass)*(energy+lepton_mass))
    a = energy+target_mass
    b = incident*cosine
    c = target_mass*energy+lepton_mass**2
    denominator = a*a-b*b
    radial2 = c*c-denominator*lepton_mass**2
    radial = _positive_root(radial2)
    signed = jnp.array([radial, -radial])
    outgoing = (a*c+b*signed)/denominator
    momentum = _positive_root((outgoing-lepton_mass)*(outgoing+lepton_mass))
    active = ((energy > lepton_mass) & (jnp.abs(cosine) <= 1) & (radial2 >= 0) &
              (b*c+a*signed >= 0) & (momentum > 0))
    # At a double root one branch is a redundant instance of the same point.
    same_root = (b == 0) | (radial == 0)
    active &= jnp.array([True, ~same_root])
    derivative = jnp.abs(a*momentum-b*outgoing)
    jacobian = 2*target_mass*incident*momentum**2/jnp.where(derivative > 0, derivative, 1.)
    return outgoing, jacobian, active, (radial2 == 0) | (derivative == 0)


def massless_energy_angle_bin(geometry, incoming, lower, upper, cosine_lower, cosine_upper):
    """Exact support panels and azimuth fraction for a massless lepton pair.

    At fixed Q², cos(theta_lab)=1-Q²/(2 E_lab Eprime). Angle edges thus
    bound Eprime by functions linear in Q². All possible mask transitions
    occur at an envelope contact or where angle and energy edges cross.
    """
    energy_edges = jnp.asarray([lower, upper])
    angle_cuts = 2*incoming*(1-jnp.asarray([cosine_lower, cosine_upper]))
    present = angle_cuts > 0
    slopes = 1/jnp.where(present, angle_cuts, 1.)
    angle_joins = geometry.affine_energy_joins(jnp.zeros(2), slopes).reshape(2, 2)
    angle_joins = jnp.where(present, angle_joins, geometry.q2_bounds[0]).ravel()
    intersections = (angle_cuts[:, None]*energy_edges).ravel()
    joins = jnp.concatenate((geometry.energy_bin_joins(lower, upper), angle_joins, intersections))

    def fraction(q2):
        energies = q2*slopes
        e_lo = jnp.where(present[0], jnp.maximum(lower, energies[0]), upper)
        e_hi = jnp.where(present[1], jnp.minimum(upper, energies[1]), upper)
        return geometry.energy_bin_fraction(q2, e_lo, e_hi)

    return fraction, joins


@jax.custom_jvp
def _bracketed_root(coefficients, lower, upper):
    """Roots of one polynomial inside monotonic panels."""
    def evaluate(x):
        return jnp.polyval(coefficients[::-1], x)

    flo, fhi = evaluate(lower), evaluate(upper)
    crossing = jnp.signbit(flo) != jnp.signbit(fhi)

    def step(_, bracket):
        lo, hi = bracket
        middle = (lo+hi)/2
        same_sign = jnp.signbit(evaluate(middle)) == jnp.signbit(flo)
        return jnp.where(same_sign, middle, lo), jnp.where(same_sign, hi, middle)

    left, right = jax.lax.fori_loop(0, 55, step, (lower, upper))
    return jnp.where(flo == 0, lower, jnp.where(fhi == 0, upper,
                    jnp.where(crossing, (left+right)/2, -1.)))


@_bracketed_root.defjvp
def _bracketed_root_jvp(primal, tangent):
    coefficients, lower, upper = primal
    change, _, _ = tangent
    roots = _bracketed_root(*primal)
    derivative = jnp.polyval((coefficients[1:]*jnp.arange(1, coefficients.size))[::-1], roots)
    in_domain = (roots >= lower) & (roots <= upper) & (roots > -1.) & (roots < 1.)
    regular = in_domain & (derivative != 0)
    velocity = -jnp.polyval(change[::-1], roots)/jnp.where(regular, derivative, 1.)
    return roots, jnp.where(regular, velocity, 0.)


def _unit_polynomial_roots(coefficients):
    """All sign-changing quartic roots in [-1,1] via derivative extrema.

    Stationary tangencies may add panel edges but do not flip membership. The
    polynomial and its derivative remain live on each ordinary support cell.
    """
    edges = jnp.asarray([-1., 1.])
    derivative = coefficients[1:]*jnp.arange(1, 5)
    second = derivative[1:]*jnp.arange(1, 4)
    # Isolate the second derivative using the analytic linear-derivative root.
    extremum = -second[1]/jnp.where(second[2] != 0, 2*second[2], 1.)
    extremum = jnp.where(second[2] != 0, jnp.clip(extremum, -1., 1.), -1.)
    partition = jnp.sort(jnp.concatenate((edges, jnp.array([extremum]))))
    critical = _bracketed_root(second, partition[:-1], partition[1:])
    partition = jnp.sort(jnp.concatenate((edges, critical)))
    critical = _bracketed_root(derivative, partition[:-1], partition[1:])
    partition = jnp.sort(jnp.concatenate((edges, critical)))
    return _bracketed_root(coefficients, partition[:-1], partition[1:])


def massive_energy_angle_bin(geometry, incoming, mass, lower, upper, cosine_lower, cosine_upper,
                             *, incident_mass=None):
    """Exact azimuth fractions and Q² panels for a massive outgoing lepton."""
    equal_masses = incident_mass is None
    if equal_masses:
        incident_mass = mass
        invariant_offset = mass**2
    else:
        invariant_offset = (incident_mass**2+mass**2)/2
    incoming_p = _positive_root((incoming-incident_mass)*(incoming+incident_mass))
    lower = jnp.maximum(lower, mass)
    edges_e = jnp.array([lower, upper])
    edges_cosine = jnp.array([cosine_lower, cosine_upper])
    intercept = jnp.array([geometry.energy_center, geometry.energy_parallel])
    ellipse = jnp.convolve(intercept, intercept) - jnp.array(
        [geometry.energy_transverse**2, 0., -geometry.energy_transverse**2])
    # B=(Q²+m_initial²+m_final²)/2, linear in COM cosine.
    b = jnp.array([geometry.transfer_center/2+invariant_offset, -geometry.transfer_slope/2])

    def joins(cosine):
        cp = incoming_p*cosine
        a = incoming**2-cp**2
        # Eliminate Eprime between its COM envelope equation and the
        # squared lab-angle constraint. Extra sign roots are harmless splits.
        linear = 2*(a*intercept-incoming*b)
        constant = jnp.convolve(b, b)-a*ellipse + jnp.array([cp**2*mass**2, 0., 0.])
        quartic = (jnp.convolve(constant, constant) +
                   2*jnp.convolve(intercept, jnp.convolve(linear, constant)) +
                   jnp.convolve(ellipse, jnp.convolve(linear, linear)))
        # At cos(theta_lab)=0 the squared condition has repeated roots.
        line = b-incoming*intercept
        quadratic = jnp.convolve(line, line) - incoming**2*jnp.array(
            [geometry.energy_transverse**2, 0., -geometry.energy_transverse**2])
        polynomial = jnp.where(cosine == 0, jnp.pad(quadratic, (0, 2)), quartic)
        collinear = (a*jnp.convolve(intercept, intercept) -
                     2*incoming*jnp.convolve(intercept, b) +
                     jnp.convolve(b, b) + jnp.array([cp**2*mass**2, 0., 0.]))
        collinear_polynomial = jnp.where(cosine == 0, jnp.pad(line, (0, 3)),
                                        jnp.pad(collinear, (0, 2)))
        polynomial = jnp.where(geometry.energy_transverse == 0, collinear_polynomial, polynomial)
        locations = _unit_polynomial_roots(polynomial)
        return geometry.transfer_center-geometry.transfer_slope*locations

    lab_p = _positive_root((edges_e-mass)*(edges_e+mass))
    corner = 2*(incoming*edges_e[:, None]-incoming_p*lab_p[:, None]*edges_cosine)-2*invariant_offset
    turning_root = _positive_root(incoming**2-(incoming_p*edges_cosine)**2)
    turning = 2*mass*(turning_root-mass) if equal_masses else 2*(mass*turning_root-invariant_offset)
    panel_joins = jnp.concatenate((geometry.energy_bin_joins(lower, upper),
                                  jax.vmap(joins)(edges_cosine).ravel(), corner.ravel(), turning))

    def fraction(q2):
        b = q2/2+invariant_offset

        def roots(cosine):
            cp = incoming_p*cosine
            a = incoming**2-cp**2
            rad = _positive_root(b*b-a*mass**2)
            center = incoming*b/jnp.where(a > 0, a, 1.)
            spread = cp*rad/jnp.where(a > 0, a, 1.)
            candidates = jnp.array([center-spread, center+spread])
            # A massless incident beam and a forward/backward angle make
            # the squared laboratory equation linear in outgoing energy.
            linear = incoming*b
            root = (b*b+cp*cp*mass*mass)/(2*jnp.where(linear > 0.,linear,1.))
            candidates = jnp.where(a == 0.,jnp.array([jnp.where(linear > 0.,root,lower),lower]),candidates)
            return jnp.clip(jnp.where(b*b >= a*mass**2, candidates, lower), lower, upper)

        endpoints = jnp.sort(jnp.concatenate((edges_e, jax.vmap(roots)(edges_cosine).ravel())))
        midpoint = (endpoints[:-1]+endpoints[1:])/2
        p = _positive_root((midpoint-mass)*(midpoint+mass))
        cosine = (incoming*midpoint-b)/jnp.where(p > 0, incoming_p*p, 1.)
        accepted = (p > 0) & (cosine >= cosine_lower) & (cosine <= cosine_upper) & (lower < upper)
        columns = jax.vmap(lambda lo, hi: geometry.energy_bin_fraction(q2, lo, hi))(endpoints[:-1], endpoints[1:])
        return jnp.sum(jnp.where(accepted, columns, 0.))

    return fraction, panel_joins

def _positive_root(value):
    return jnp.where(value > 0, jnp.sqrt(jnp.where(value > 0, value, 1.)), 0.)


def _clipped_acos(value):
    active = jnp.abs(value) < 1
    interior = jnp.arccos(jnp.where(active, value, 0.))
    return jnp.where(value <= -1, jnp.pi, jnp.where(value >= 1, 0., interior))


def geometry(energy, hit_p4, incident_mass, lepton_mass, recoil_mass):
    """Relativistic geometry for uniform COM azimuth about the incoming beam."""
    hit_p4 = jnp.asarray(hit_p4)
    incident_p = _positive_root((energy-incident_mass)*(energy+incident_mass))
    total_p = hit_p4[:3] + jnp.array([0., 0., incident_p])
    total_e = energy + hit_p4[3]
    total_p2 = jnp.dot(total_p, total_p)
    s = total_e**2 - total_p2
    valid = (jnp.isfinite(energy) & (energy > incident_mass) & jnp.all(jnp.isfinite(hit_p4)) &
             (s > 0) & (total_e > 0) & (hit_p4[3] > 0) &
             (hit_p4[3]**2 > jnp.dot(hit_p4[:3], hit_p4[:3])))
    root = jnp.sqrt(jnp.where(valid, s, 1.))
    safe_e = jnp.where(valid, total_e, 1.)
    beta = total_p/safe_e
    gamma = safe_e/root
    incident_e_star = (safe_e*energy-total_p[2]*incident_p)/root
    # (gamma - 1)/beta² = gamma²/(gamma + 1), regular at zero boost.
    beam_star = jnp.array([0., 0., incident_p]) + (
        gamma**2/(gamma+1)*beta[2]*incident_p-gamma*energy)*beta
    beam_momentum = _positive_root(jnp.dot(beam_star, beam_star))
    beam_axis = beam_star/jnp.where(beam_momentum > 0, beam_momentum, 1.)
    lepton_e_star = (s + lepton_mass**2 - recoil_mass**2)/(2*root)
    recoil_p = _positive_root((lepton_e_star-lepton_mass)*(lepton_e_star+lepton_mass))
    open_phase_space = valid & (s > (recoil_mass+lepton_mass)**2) & (beam_momentum > 0) & (recoil_p > 0)
    transfer_center = 2*incident_e_star*lepton_e_star-incident_mass**2-lepton_mass**2
    transfer_slope = 2*beam_momentum*recoil_p
    transverse = jnp.cross(beta, beam_axis)
    return EnergyProjection(transfer_center, transfer_slope, gamma*lepton_e_star,
                            gamma*recoil_p*jnp.dot(beta, beam_axis),
                            gamma*recoil_p*_positive_root(jnp.dot(transverse, transverse)),
                            valid, open_phase_space)
