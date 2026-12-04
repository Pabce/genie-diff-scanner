"""Native moving-removal recoil contacts within one polynomial momentum cell."""

import jax
import jax.numpy as jnp

from .elastic_outgoing import _bracketed_root, _positive_root


def _unit_roots(coefficients):
    """Isolate roots on monotone intervals bounded by derivative roots."""
    degree = coefficients.size - 1
    derivatives = [coefficients]
    for _ in range(degree-1):
        current = derivatives[-1]
        derivatives.append(current[1:]*jnp.arange(1,current.size))
    const,slope = derivatives[-1]
    root = -const/jnp.where(slope!=0.,slope,1.)
    roots = jnp.atleast_1d(jnp.where(slope!=0.,jnp.clip(root,-1.,1.),-1.))
    edges = jnp.array([-1.,1.])
    for polynomial in reversed(derivatives[:-1]):
        partition = jnp.sort(jnp.concatenate((edges,roots)))
        roots = _bracketed_root(polynomial,partition[:-1],partition[1:])
    return roots


def _norm_polynomial(center, halfwidth, mass):
    return jnp.array([mass**2+center**2,2*center*halfwidth,halfwidth**2])


def _physical_roots(polynomial,residual,center,halfwidth):
    normalized = jax.lax.stop_gradient(_unit_roots(polynomial))
    p = jax.lax.stop_gradient(center+halfwidth*normalized)
    value,slope = jax.jvp(residual,(p,),(jnp.ones_like(p),))
    tolerance = 1e-10
    on_shell = (halfwidth>0.) & (jnp.abs(value)<tolerance)
    interior = on_shell & (jnp.abs(normalized)<1.)
    regular = interior & (jnp.abs(slope)>tolerance)
    # This implicit derivative follows the unsquared mass-shell equation.
    # Squaring introduces spurious sign roots and amplifies roundoff near
    # a vanishing factor, so derivatives of the squared polynomial are
    # deliberately discarded.
    shift = (jax.lax.stop_gradient(value)-value)/jnp.where(regular,slope,1.)
    return jnp.where(regular,p+shift,0.), jnp.any(on_shell & ~regular)


def spline_contacts(energy_coefficients, lower, upper, omega, recoil_mass,
                    transfer_momentum, *, pauli_energy=None):
    """Contacts for a cubic hit energy in the normalized local coordinate.

    energy_coefficients list the four E_hit coefficients in x=(p-center)/halfwidth.
    An optional Pauli energy replaces the kinematic sphere by a fixed recoil
    energy; this also handles the unblocked zero-momentum recoil opening.
    """
    halfwidth = (upper-lower)/2.
    center = (lower+upper)/2.
    hit = energy_coefficients.at[0].add(omega)
    if pauli_energy is not None:
        difference = hit.at[0].add(-pauli_energy)

        def residual(p):
            x = (p-center)/jnp.where(halfwidth>0.,halfwidth,1.)
            return jnp.polyval(difference[::-1],x)

        return _physical_roots(difference,residual,center,halfwidth)

    def branch(sign):
        q = sign*transfer_momentum
        polynomial = jnp.convolve(hit,hit)-jnp.pad(
            _norm_polynomial(center+q,halfwidth,recoil_mass),(0,4))

        def residual(p):
            x = (p-center)/jnp.where(halfwidth>0.,halfwidth,1.)
            return jnp.polyval(hit[::-1],x)-jnp.hypot(recoil_mass,p+q)

        return _physical_roots(polynomial,residual,center,halfwidth)

    roots,ties = jax.lax.map(branch,jnp.array([-1.,1.]))
    return roots.ravel(),jnp.any(ties)


def spline_total_pauli_joins(energy_coefficients, lower, upper, beam, recoil_mass, kf, q2_floor):
    """Collinear and opening contacts for one native SF1d removal spline cell."""
    center, half = (lower+upper)/2, (upper-lower)/2
    ef = jnp.hypot(recoil_mass,kf)

    def face(entry):
        shift, floor = entry
        energy = energy_coefficients.at[0].add(shift-ef)
        squared = jnp.convolve(energy,energy)

        def branch(sign):
            momentum = jnp.stack((center+sign*kf,half))
            polynomial = squared.at[:3].add(-jnp.convolve(momentum,momentum)).at[0].add(floor)

            def residual(p):
                x = (p-center)/jnp.where(half>0.,half,1.)
                return jnp.polyval(energy[::-1],x)**2 + floor - (p+sign*kf)**2

            return _physical_roots(polynomial,residual,center,half)

        return jax.lax.map(branch,jnp.array([-1.,1.]))

    roots, ties = jax.lax.map(face,(jnp.array([0.,2*beam]),jnp.array([q2_floor,0.])))
    opening, opening_tie = spline_contacts(energy_coefficients,lower,upper,beam,recoil_mass,0.,pauli_energy=ef)
    return jnp.concatenate((roots.ravel(),opening)),jnp.any(ties)|opening_tie


def local_correlated_contacts(energy_offset, denominator, lower, upper, omega,
                              nucleon_mass, recoil_mass, transfer_momentum,
                              *, pauli_energy=None):
    """Contacts for E_hit=B+sqrt(m²+p²)−p²/(2D) in a LocalFGM cell."""
    halfwidth = (upper-lower)/2.
    center = (lower+upper)/2.
    background = -_norm_polynomial(center,halfwidth,0.)/(2*denominator)
    background = background.at[0].add(energy_offset+omega)
    inherited = _norm_polynomial(center,halfwidth,nucleon_mass)
    if pauli_energy is not None:
        difference = background.at[0].add(-pauli_energy)
        polynomial = jnp.convolve(difference,difference)-jnp.pad(inherited,(0,2))

        def residual(p):
            x = (p-center)/jnp.where(halfwidth>0.,halfwidth,1.)
            return jnp.polyval(difference[::-1],x)+jnp.hypot(nucleon_mass,p)

        return _physical_roots(polynomial,residual,center,halfwidth)

    def branch(sign):
        q = sign*transfer_momentum
        recoil = _norm_polynomial(center+q,halfwidth,recoil_mass)
        squared = jnp.convolve(background,background)
        difference = jnp.pad(recoil-inherited,(0,2))-squared
        polynomial = jnp.convolve(difference,difference)-jnp.pad(4*jnp.convolve(squared,inherited),(0,2))

        def residual(p):
            x = (p-center)/jnp.where(halfwidth>0.,halfwidth,1.)
            return jnp.polyval(background[::-1],x)+jnp.hypot(nucleon_mass,p)-jnp.hypot(recoil_mass,p+q)

        return _physical_roots(polynomial,residual,center,halfwidth)

    roots,ties = jax.lax.map(branch,jnp.array([-1.,1.]))
    return roots.ravel(),jnp.any(ties)


def correlated_total_pauli_joins(beam, nucleon_mass, recoil_mass, offset,
                                denominator, cap, kf, q2_floor):
    """Collinear recoil-sphere contacts for a momentum-dependent LocalFGM removal.

    Write H = B0 + sqrt(M²+p²) - p²/(2D). At each massless transfer face
    (shift,q), the physical condition is (H-Ef+shift)²+q = (p ± kF)².
    Squaring once isolates all candidate momenta on monotone polynomial
    intervals. The original residual rejects spurious roots and supplies
    each simple root's first derivative.
    """
    half = cap / 2.
    ef = jnp.hypot(recoil_mass,kf)
    p = jnp.array([half,half])
    p2 = jnp.convolve(p,p)
    inherited = p2.at[0].add(nucleon_mass**2)
    background = -p2/(2*denominator)

    def face(entry):
        shift,q = entry
        b = background.at[0].add(offset-ef+shift)
        b2 = jnp.convolve(b,b)
        constant = b2.at[0].add(nucleon_mass**2-kf**2+q)

        def branch(sign):
            linear = constant.at[:2].add(-2*sign*kf*p)
            poly = jnp.convolve(linear,linear)-jnp.pad(4*jnp.convolve(b2,inherited),(0,2))

            def residual(momentum):
                h = offset + jnp.hypot(nucleon_mass,momentum) - momentum**2/(2*denominator)
                return (h-ef+shift)**2+q-(momentum+sign*kf)**2

            return _physical_roots(poly,residual,half,half)

        return jax.lax.map(branch,jnp.array([-1.,1.]))

    roots,ties = jax.lax.map(face,(jnp.array([0.,2*beam]),jnp.array([q2_floor,0.])))
    opening,opening_tie = local_correlated_contacts(offset,denominator,0.,cap,beam,nucleon_mass,recoil_mass,
                                                   0.,pauli_energy=ef)
    return jnp.concatenate((roots.ravel(),opening.ravel())),jnp.any(ties) | opening_tie


def _massive_faces(beam, lepton_mass, kf, floor):
    incoming = _positive_root((beam-lepton_mass)*(beam+lepton_mass))
    signs = jnp.array([-1.,1.])
    endpoints = jnp.concatenate((signs*kf,(signs[:,None]*kf+signs[None,:]*incoming).ravel()))
    shifts = jnp.concatenate((jnp.zeros(2), jnp.full(4,beam)))
    extension = jnp.concatenate((jnp.full(2,floor), jnp.full(4,-lepton_mass**2)))
    # At fixed Q² the two collinear energies solve a quadratic. Use the
    # product of its roots to evaluate the lower one for small lepton mass.
    m2 = lepton_mass**2
    d = m2 + floor/2
    top = beam*d + incoming*_positive_root((floor/2)*(2*m2+floor/2))
    lower = (d**2 + incoming**2*m2)/jnp.where(top>0.,top,1.)
    outgoing = jnp.stack((lepton_mass,lower,top/m2))
    return (shifts,endpoints,extension),outgoing


def massive_polynomial_total_pauli_joins(energy_coefficients, lower, upper, beam,
                                         lepton_mass, recoil_mass, kf, floor):
    """Find recoil-sphere contacts on a quadratic or cubic hit-energy cell."""
    center, half = (upper+lower)/2, (upper-lower)/2
    ef = jnp.hypot(recoil_mass,kf)
    at_fermi = energy_coefficients.at[0].add(-ef)
    faces, outgoing = _massive_faces(beam,lepton_mass,kf,floor)

    def hit_difference(p):
        x = (p-center)/jnp.where(half>0.,half,1.)
        return jnp.polyval(at_fermi[::-1],x)

    def crossing(args):
        shift,endpoint,extension = args
        h = at_fermi.at[0].add(shift)
        p = jnp.stack((center+endpoint,half))
        polynomial = jnp.convolve(h,h).at[:3].add(-jnp.convolve(p,p)).at[0].add(extension)
        def residual(momentum):
            difference = hit_difference(momentum)
            value = (difference+shift)**2 + extension - (momentum+endpoint)**2
            return jnp.where(beam+difference>=lepton_mass,value,1.)
        return _physical_roots(polynomial,residual,center,half)

    def energy_crossing(out):
        offset = beam-out
        return _physical_roots(at_fermi.at[0].add(offset),
                               lambda p:hit_difference(p)+offset,center,half)

    roots,ties = jax.lax.map(crossing,faces)
    openings,opening_ties = jax.lax.map(energy_crossing,outgoing)
    return jnp.concatenate((roots.ravel(),openings.ravel())),jnp.any(ties)|jnp.any(opening_ties)


def massive_radical_total_pauli_joins(beam, lepton_mass, recoil_mass, kf, floor, cap,
                                    offset, radical_mass, radical_sign):
    """Pauli contacts for H(p) = offset ± hypot(radical_mass, p).

    Along the Fermi surface the lepton energy is Eout = beam + H(p) − Ef.
    At the Q² cutoff the spatial transfer squared is (H-Ef)² + floor.
    At a collinear lepton face its magnitude is |k_in ± k_out|. Both
    signs are needed for massive leptons even when the Q² floor is positive.
    """
    ef = jnp.hypot(recoil_mass, kf)
    half = cap/2
    def hit(p):
        return offset + radical_sign * jnp.hypot(radical_mass, p)

    def crossing(args):
        shift, endpoint, extension, omit_zero_transfer = args
        a = offset - ef + shift
        # The polynomial in p follows by isolating the single square root.
        # Factoring the constant protects small roots near a heavy remnant.
        quad = (a-endpoint)*(a+endpoint)
        linear = endpoint*(quad+radical_mass**2+extension)
        const = -.25*((a-radical_mass)**2+extension-endpoint**2)*(
            (a+radical_mass)**2+extension-endpoint**2)
        coeff = jnp.stack((const+half*linear+half**2*quad,
                           half*linear+2*half**2*quad, half**2*quad))
        def residual(p):
            difference = hit(p) - ef
            value = (difference+shift)**2 + extension - (p+endpoint)**2
            # Squaring the collinear condition removes the sign of the
            # outgoing energy. Below its rest mass the orbit does not exist.
            return jnp.where(beam+difference >= lepton_mass, value, 1.)
        def without_zero_transfer():
            # On shell the two forward lepton faces contain p=kF at Q²=0.
            # A positive floor excludes that root. Divide out its analytic
            # factor in the centered momentum coordinate before solving.
            known = (kf-half)/jnp.where(half>0.,half,1.)
            reduced = jnp.stack((coeff[1]+coeff[2]*known,coeff[2]))
            root, boundary = _physical_roots(reduced,residual,half,half)
            return jnp.concatenate((root,jnp.zeros(1))), boundary

        return jax.lax.cond(omit_zero_transfer,without_zero_transfer,
                           lambda:_physical_roots(coeff,residual,half,half))

    # kF extrema parallel/antiparallel to q. Both signs of the incident
    # momentum cover the forward and backward collinear lepton orbits.
    faces,outgoing = _massive_faces(beam,lepton_mass,kf,floor)
    equal_mass = (offset==0.) & (radical_mass==recoil_mass) & (radical_sign==1.)
    excluded = equal_mass & (floor>0.) & jnp.array([False,False,True,True,False,False])
    roots,ties = jax.lax.map(crossing,(*faces,excluded))
    radical = radical_sign * (outgoing+ef-beam-offset)
    opening = _positive_root((radical-radical_mass)*(radical+radical_mass))
    opening = jnp.where((radical>=radical_mass)&(opening<=cap),opening,0.)
    return jnp.concatenate((roots.ravel(),opening)),jnp.any(ties)


def ground_remnant_massive_phase_openings(beam, lepton, recoil, floor, cap, nucleus, remnant):
    """Momentum at physical collinear production and transfer-floor contacts."""
    return radical_massive_phase_openings(beam,lepton,recoil,floor,cap,nucleus,remnant,-1.)


def radical_massive_phase_openings(beam, lepton, recoil, floor, cap, offset, radical_mass, radical_sign):
    """Collinear phase contacts for hit energy offset ± hypot(radical_mass,p)."""
    incident = _positive_root((beam-lepton)*(beam+lepton))
    half = cap/2
    lepton2 = lepton*lepton
    d = lepton2+floor/2
    discriminant = incident*_positive_root((d-lepton2)*(d+lepton2))
    top = beam*d+discriminant
    outgoing = jnp.stack(((d*d+incident*incident*lepton2)/jnp.where(top>0.,top,1.),
                          top/lepton2))
    outgoing_pz = (beam*outgoing-d)/jnp.where(incident>0.,incident,1.)
    transfer = jnp.concatenate((beam-outgoing,jnp.asarray([beam])))
    parallel = jnp.concatenate((incident-outgoing_pz,jnp.asarray([incident])))
    final_mass = jnp.stack((recoil,recoil,recoil+lepton))
    same_mass = (offset == 0.) & (radical_mass == recoil) & (radical_sign == 1.)
    admissible = jnp.concatenate((outgoing>=lepton,jnp.atleast_1d(~same_mass)))

    def roots(record):
        omega, qz, mass, allowed = record
        a = offset+omega
        ext = -mass*mass

        def sign(which):
            b = which*qz
            quad = (a-b)*(a+b)
            linear = b*(quad+radical_mass*radical_mass+ext)
            const = -.25*((a-radical_mass)**2+ext-b*b)*((a+radical_mass)**2+ext-b*b)
            polynomial = jnp.stack((const+half*linear+half*half*quad,
                                    half*linear+2*half*half*quad,half*half*quad))
            def residual(p):
                final_energy = a+radical_sign*jnp.hypot(radical_mass,p)
                value = final_energy*final_energy-mass*mass-(p+b)**2
                return jnp.where(allowed & (final_energy>=mass) & (incident>0.),value,1.)
            return _physical_roots(polynomial,residual,half,half)
        return jax.lax.map(sign,jnp.array([-1.,1.]))

    roots,ties = jax.lax.map(roots,(transfer,parallel,final_mass,admissible))
    comoving = recoil*incident/lepton
    comoving = jnp.where(same_mass & (comoving>0.) & (comoving<cap),comoving,0.)
    return jnp.concatenate((roots.ravel(),jnp.atleast_1d(comoving))),jnp.any(ties)


def _polynomial_massive_phase_faces(beam, lepton, recoil, floor):
    incident = _positive_root((beam-lepton)*(beam+lepton))
    _, outgoing = _massive_faces(beam, lepton, 0., floor)
    collinear = outgoing[1:]
    d = lepton**2+floor/2
    outgoing_pz = (beam*collinear-d)/jnp.where(incident>0.,incident,1.)
    transfer = jnp.concatenate((beam-collinear,jnp.atleast_1d(beam)))
    parallel = jnp.concatenate((incident-outgoing_pz,jnp.atleast_1d(incident)))
    final_mass = jnp.stack((recoil,recoil,recoil+lepton))
    allowed = (incident>0.) & jnp.concatenate((collinear>=lepton,jnp.array([True])))
    return transfer, parallel, final_mass, allowed


def polynomial_massive_phase_openings(coefficients, cap, beam, lepton, recoil, floor):
    """Collinear two-body openings for a quadratic hit energy on [0, cap]."""
    faces = _polynomial_massive_phase_faces(beam, lepton, recoil, floor)
    # Existing polynomial contact isolation accepts cubic energy coefficients.
    cubic = jnp.pad(coefficients, (0, 1))

    def contacts(face):
        omega, qz, mass, allowed = face
        roots, tie = spline_contacts(cubic, 0., cap, omega, mass, qz)
        return jnp.where(allowed, roots, 0.), allowed & tie

    roots, ties = jax.lax.map(contacts, faces)
    return roots.ravel(), jnp.any(ties)


def correlated_massive_phase_openings(offset, denominator, cap, beam, lepton, recoil, floor):
    """Collinear two-body openings for local correlated kinetic removal."""
    faces = _polynomial_massive_phase_faces(beam, lepton, recoil, floor)

    def contacts(face):
        omega, qz, mass, allowed = face
        roots, tie = local_correlated_contacts(offset,denominator,0.,cap,omega,recoil,mass,qz)
        return jnp.where(allowed,roots,0.),allowed & tie

    roots,ties = jax.lax.map(contacts,faces)
    return roots.ravel(),jnp.any(ties)


def correlated_massive_total_pauli_joins(offset, denominator, cap, beam, lepton, recoil, kf, floor):
    """Massive recoil-sphere contacts for the local correlated hit energy."""
    half = cap/2
    fermi_energy = jnp.hypot(recoil,kf)
    p2 = _norm_polynomial(half,half,0.)
    inherited = p2.at[0].add(recoil**2)
    background = -p2/(2*denominator)
    faces,outgoing = _massive_faces(beam,lepton,kf,floor)

    def crossing(face):
        shift,endpoint,extension = face
        base = background.at[0].add(offset-fermi_energy+shift)
        squared = jnp.convolve(base,base)
        difference = inherited - _norm_polynomial(half+endpoint,half,0.)
        difference = difference.at[0].add(extension)
        mixed = squared.at[:3].add(difference)
        polynomial = jnp.convolve(mixed,mixed)-jnp.pad(4*jnp.convolve(squared,inherited),(0,2))

        def residual(momentum):
            h = offset+jnp.hypot(recoil,momentum)-momentum**2/(2*denominator)
            delta = h-fermi_energy
            value = (delta+shift)**2+extension-(momentum+endpoint)**2
            return jnp.where(beam+delta>=lepton,value,1.)

        return _physical_roots(polynomial,residual,half,half)

    def opening(final_energy):
        return local_correlated_contacts(offset,denominator,0.,cap,beam,recoil,recoil,
                                         0.,pauli_energy=fermi_energy+final_energy)

    roots,ties = jax.lax.map(crossing,faces)
    openings,opening_ties = jax.lax.map(opening,outgoing)
    return jnp.concatenate((roots.ravel(),openings.ravel())),jnp.any(ties)|jnp.any(opening_ties)
