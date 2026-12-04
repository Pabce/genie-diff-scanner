"""Unqualified finite-mass Berger--Sehgal coherent total quadrature.

Integrates the native dQ² dy dt rectangle with live support, pion-response
cuts, and both integrator caps. The declared profile has tmax < 2*Mtarget².
No default native adaptive result or arbitrary derivative is certified here.
"""
import jax
import jax.numpy as jnp
import numpy as np

from genie_diff_scanner.core.contracts import Status
from . import coherent_bs as inputs
from . import coherent_bs_fm as point
from .coherent_bs_integrals import _pcac_crossings
from .coherent_rs import Result, _edges, limits
from .mec_map_roots import real_roots

PARAMETER_KEYS = inputs.PARAMETER_KEYS + (
    'integrator::COH-Q2-max', 'integrator::COH-t-max')


def _quadratic_roots(a, b, c, fallback):
    """Both roots, with inactive lower-degree/singular branches made safe."""
    disc = b*b-4*a*c
    quadratic = (a != 0) & (disc > 0)
    radical = jnp.sqrt(jnp.where(quadratic, disc, 1.))
    v = -.5*(b+jnp.where(b >= 0, radical, -radical))
    r1 = v/jnp.where(a != 0, a, 1.)
    r2 = c/jnp.where(v != 0, v, 1.)
    linear = (a == 0) & (b != 0)
    r1 = jnp.where(linear, -c/jnp.where(b != 0, b, 1.), r1)
    return jnp.concatenate((jnp.where(quadratic | linear, r1, fallback),
                            jnp.where(quadratic & (v != 0), r2, fallback)))


def _affine_bounds(parameters, energy, mass, pion, epsilon, *, floor=None):
    # Lower rectangle/x curves first, then upper cap/x/COM/front curves.
    return (jnp.asarray([0., 2*mass*epsilon, 0., 2*mass*(1-epsilon),
                         2*mass, -4*energy]),
            jnp.asarray([epsilon if floor is None else floor, 0., parameters['integrator::COH-Q2-max'],
                         0., -2*mass*pion-pion*pion, 4*energy*energy]))


def _response_energies(pion, fit, table, use_rs):
    # The fit uses |Epi| through sqrt(max(Epi²-mpi²,0)). Both signs are
    # retained as panel candidates, even though this bounded profile's
    # accepted support has positive pion energy.
    changes = jnp.hypot(jnp.asarray(fit.high_threshold), pion)
    values = [jnp.asarray([pion, -pion]), changes, -changes]
    if not use_rs:
        values += [pion+jnp.asarray(table.kinetic_energy),
                   jnp.asarray([pion+1.])]
    return jnp.concatenate(values)


def _rule(edges, order, logarithmic=False):
    z, w = np.polynomial.legendre.leggauss(order)
    a = jnp.log(edges) if logarithmic else edges
    width = a[1:]-a[:-1]
    points = a[:-1, None]+width[:, None]*jnp.asarray((z+1)/2)
    weights = width[:, None]*jnp.asarray(w/2)
    if logarithmic:
        points = jnp.exp(points)
        weights = weights*points
    return points.ravel(), weights.ravel()


def _pcac_angular_gap(t, energy, nu_lower, nu_upper, mass, lepton_mass, pion):
    """Concave plus-momentum angular edge minus the CC PCAC lower bound.

    Its zero locates a candidate t panel boundary. The complete angular band,
    including the other sign of the native denominator, remains in q_nodes.
    """
    recoil = t/(2*mass)
    transfer = jnp.sqrt(t+recoil*recoil)
    low = jnp.minimum(jnp.maximum(nu_lower,recoil+pion),nu_upper)
    ml2 = lepton_mass*lepton_mass

    def angular(nu):
        epi = nu-recoil
        p2 = jnp.maximum((epi-pion)*(epi+pion),0.)
        momentum = jnp.sqrt(p2)
        return epi,momentum

    def bisect(_, bracket):
        left,right = bracket
        nu = left+(right-left)/2
        epi,momentum = angular(nu)
        safe = jnp.where(momentum>0,momentum,1.)
        derivative = 2*(transfer*epi/safe-recoil)-ml2*energy/(energy-nu)**2
        increasing = jnp.where(momentum>0,derivative>0,transfer>0)
        return jnp.where(increasing,nu,left),jnp.where(increasing,right,nu)

    left,right = jax.lax.fori_loop(0,42,bisect,(low,nu_upper))
    nu = (left+right)/2
    epi,momentum = angular(nu)
    gap = t-pion*pion+2*(transfer*momentum-recoil*epi)-ml2*nu/(energy-nu)
    # At a zero-width ν interval no physical integration cell is open.
    return jnp.where(nu_upper>low,gap,-pion*pion)


def _pcac_angular_cuts(edges, energy, nu_lower, nu_upper, mass, lepton_mass, pion):
    def gap(t):
        return _pcac_angular_gap(t,energy,nu_lower,nu_upper,mass,lepton_mass,pion)

    gaps = jax.lax.map(gap,edges)

    def candidate(data):
        lo,hi,gl,gh = data
        def root(_):
            def bisect(_, bracket):
                left,right = bracket
                mid = left+(right-left)/2
                same_side = (gap(mid)>0)==(gl>0)
                return jnp.where(same_side,mid,left),jnp.where(same_side,right,mid)
            left,right = jax.lax.fori_loop(0,42,bisect,(lo,hi))
            return (left+right)/2
        return jax.lax.cond((hi>lo)&((gl>0)!=(gh>0)),root,lambda _:lo,None)

    return jax.lax.map(candidate,(edges[:-1],edges[1:],gaps[:-1],gaps[1:]))


def t_nodes(parameters, energy, *, target_mass, lepton_mass, current,
            fit, nucleus_table, constants, use_rs_pion_xsec,
            order=8, panels=8, physical=False, bounds=None):
    """Resolve the small-t peak while retaining every live response cut."""
    c = constants
    _, _, yl, yh, above, _ = limits(energy, target_mass, lepton_mass,
                                    current=current, constants=c)
    mpi = c.pion_mass if current == 'CC' else c.neutral_pion_mass
    lo, hi = c.epsilon, parameters['integrator::COH-t-max']
    if physical:
        lo=0.
        if bounds is not None:
            yl,yh=jnp.maximum(yl,bounds[2]),jnp.minimum(yh,bounds[3])
            lo,hi=jnp.maximum(lo,bounds[4]),jnp.minimum(hi,bounds[5])
        hi=jnp.maximum(lo,jnp.minimum(hi,2*target_mass*(energy*yh-mpi)))
    response = _response_energies(mpi, fit, nucleus_table, use_rs_pion_xsec)
    shifted_log = physical and bounds is None
    if shifted_log:
        # The positive physical support includes t=0 and can extend far past
        # the diffraction peak. Shift the log chart, retaining its Jacobian.
        shift = .002
        resolution = shift*jnp.expm1(jnp.linspace(0.,jnp.log1p(hi/shift),2*panels+1))
    elif physical:
        resolution = lo+(hi-lo)*jnp.linspace(0.,1.,panels+1)**3
    else:
        resolution = jnp.exp(jnp.linspace(jnp.log(lo),jnp.log(hi),panels+1))
    cuts = [jnp.asarray([lo, hi]), 2*target_mass*(energy*yl-response),
            2*target_mass*(energy*yh-response), resolution[1:-1]]
    edges = _edges(jnp.clip(jnp.concatenate(cuts), lo, hi))
    if shifted_log:
        if current=='CC':
            opened = _pcac_angular_cuts(edges,energy,energy*yl,energy*yh,target_mass,lepton_mass,mpi)
            edges = _edges(jnp.concatenate((edges,opened)))
        mapped, weight = _rule(jnp.log1p(edges/shift), order)
        t = shift*jnp.expm1(mapped)
        weight *= t+shift
    else:
        t, weight = _rule(edges, order, logarithmic=not physical)
    return t, jnp.where(above & (yh > yl), weight, 0.)


def nu_nodes(parameters, t, energy, *, target_mass, lepton_mass, current,
             fit, nucleus_table, constants, use_rs_pion_xsec,
             order=8, panels=4, physical=False, bounds=None, floor=None):
    """Live energy-transfer panels, including angular/support intersections.

    Squared-root solutions are only panel candidates: the owning point
    density and exact angular interval still apply their original support.
    """
    c = constants; mass = target_mass
    mpi = c.pion_mass if current == 'CC' else c.neutral_pion_mass
    _, _, yl, yh, above, _ = limits(energy, mass, lepton_mass,
                                    current=current, constants=c)
    recoil = t/(2*mass); r2 = recoil*recoil+t; center = t-mpi*mpi
    if physical:
        yl=jnp.maximum(yl,(recoil+mpi)/energy)
        if bounds is not None:
            yl,yh=jnp.maximum(yl,bounds[2]),jnp.minimum(yh,bounds[3])
    opened = above & (yh > yl)
    lo = jnp.where(opened, energy*yl, 1.)
    hi = jnp.where(opened, energy*yh, 1.)
    a, b = _affine_bounds(parameters, energy, mass, mpi, c.epsilon,floor=floor)
    cuts = [jnp.asarray([lo, hi]),
            recoil+_response_energies(mpi, fit, nucleus_table, use_rs_pion_xsec)]
    for i in range(5):
        den = a[i]-a[i+1:]
        cuts.append(jnp.where(den != 0, (b[i+1:]-b[i])/jnp.where(den != 0, den, 1.), lo))
    # With e=nu-T, angular equality has either sign s:
    # -t*e² - s*T*e*(q-center) + (q-center)²/4 + R²*mpi² = 0.
    for sign in (-1., 1.):
        d = b-center
        aa = -t-sign*recoil*a+.25*a*a
        bb = 2*t*recoil-sign*recoil*(d-a*recoil)+.5*a*d
        cc = -t*recoil*recoil+sign*recoil*recoil*d+.25*d*d+r2*mpi*mpi
        cuts.append(_quadratic_roots(aa, bb, cc, lo))
        # Separate native p=0 branch (|Epi|<=mpi); squaring p² would
        # incorrectly continue the massive branch through this interval.
        den = a-sign*2*recoil
        cuts.append(jnp.where(den != 0,
                    -(d+sign*2*recoil*recoil)/jnp.where(den != 0, den, 1.), lo))
    if current == 'CC':
        cuts.append(_pcac_crossings(a, b, energy, lepton_mass, lo))
        den = jnp.asarray([energy, -1.])
        epi_den = jnp.convolve(jnp.asarray([-recoil, 1.]), den)
        q_den = jnp.asarray([-center*energy, lepton_mass*lepton_mass+center])
        for sign in (-1., 1.):
            polynomial = (-t*jnp.convolve(epi_den, epi_den)
                          -sign*recoil*jnp.pad(jnp.convolve(epi_den, q_den), (0, 1))
                          +.25*jnp.pad(jnp.convolve(q_den, q_den), (0, 2))
                          +r2*mpi*mpi*jnp.pad(jnp.convolve(den, den), (0, 2)))
            cuts.append(real_roots(polynomial, lo, hi).roots)
            # p=0 angular equality after multiplying by E-nu.
            poly = jnp.pad(q_den, (0, 1))-sign*2*recoil*epi_den
            cuts.append(_quadratic_roots(poly[2:3], poly[1:2], poly[:1], lo))
    cuts.append(jnp.exp(jnp.linspace(jnp.log(lo), jnp.log(hi), panels+1))[1:-1])
    edges = _edges(jnp.clip(jnp.concatenate(cuts), lo, hi))
    nu, weight = _rule(edges, order)
    return nu, jnp.where(opened, weight/energy, 0.)


def q_interval(parameters, t, nu, energy, *, target_mass, lepton_mass, current, constants, floor=None):
    """Exact native angular band intersected with its other Q² bounds."""
    c = constants; mass = target_mass
    mpi = c.pion_mass if current == 'CC' else c.neutral_pion_mass
    a, b = _affine_bounds(parameters, energy, mass, mpi, c.epsilon,floor=floor)
    bounds = a*nu+b
    recoil = t/(2*mass); epi = nu-recoil
    p2 = epi*epi-mpi*mpi
    momentum = jnp.where(p2 > 0, jnp.sqrt(jnp.where(p2 > 0, p2, 1.)), 0.)
    angular = 2*jnp.abs(recoil*epi-momentum*jnp.sqrt(recoil*recoil+t))
    center = t-mpi*mpi
    low = jnp.maximum(jnp.maximum(bounds[0], bounds[1]), center-angular)
    if current == 'CC':
        low = jnp.maximum(low, lepton_mass*lepton_mass*nu/(energy-nu))
    high = jnp.minimum(jnp.min(bounds[2:]), center+angular)
    return low, high, angular


def q_nodes(parameters, t, nu, energy, *, target_mass, lepton_mass,
            current, constants, order=8, panels=3, floor=None):
    low, high, angular = q_interval(parameters, t, nu, energy, target_mass=target_mass,
                                    lepton_mass=lepton_mass,current=current,constants=constants,floor=floor)
    c=constants
    opened = (high > low) & (angular > 0)
    lo = jnp.where(opened, low, c.epsilon)
    hi = jnp.where(opened, high, c.epsilon)
    edges = _edges(jnp.concatenate((jnp.asarray([lo, hi]),
        jnp.exp(jnp.linspace(jnp.log(lo), jnp.log(hi), panels+1))[1:-1])))
    q, weight = _rule(edges, order, logarithmic=True)
    return q, jnp.where(opened, weight, 0.)


def integral(parameters, energy, *, mass_number, target_mass, lepton_mass,
             current, use_rs_pion_xsec, fit, nucleus_table, constants,
             t_order=8, y_order=8, q_order=8, t_panels=8, y_panels=4,
             q_panels=3, signed_native_compatibility=False, physical=False,
             bounds=None,allow_literal_continuation=False,fixed_q=False,fixed_t=False):
    """Raw fixed-rule total, GeV^-2/nucleus; no refinement certificate.

    The native pion-response extrapolation can be negative. The explicit
    signed compatibility profile retains its integral while separating it
    from an accepted nonnegative probability measure. No negative sample
    is clamped. All raw gradient statuses remain UNQUALIFIED.
    """
    if (fixed_q or fixed_t) and (physical or bounds is not None or fixed_q==fixed_t):
        raise ValueError('Exactly one face of the native owner rectangle required')
    if set(parameters) != set(PARAMETER_KEYS):
        raise ValueError('All five FM coherent total controls are required')
    if current not in ('CC', 'NC') or type(mass_number) is not int or mass_number <= 1:
        raise NotImplementedError('Weak coherent nuclear target profile required')
    if type(use_rs_pion_xsec) is not bool or type(signed_native_compatibility) is not bool:
        raise TypeError('Explicit response and signed-measure selectors required')
    if any(type(n) is not int or n < 2 for n in
           (t_order, y_order, q_order, t_panels, y_panels, q_panels)):
        raise ValueError('Static Gaussian orders and panel counts >=2 required')
    if fit is None or (not use_rs_pion_xsec and nucleus_table is None):
        return Result(jnp.nan, Status.MISSING_ASSET, Status.MISSING_ASSET, jnp.nan)
    e, mass, ml = map(jnp.asarray, (energy, target_mass, lepton_mass)); c = constants
    pp = {k: parameters[k] for k in inputs.PARAMETER_KEYS}
    good = inputs._valid(pp, e, mass, ml, c, fit,
                         None if use_rs_pion_xsec else nucleus_table)
    if not physical:
        for key in PARAMETER_KEYS[-2:]:
            good &= jnp.isfinite(parameters[key]) & (parameters[key] > c.epsilon)
    if bounds is not None:
        if not physical:
            raise ValueError('FM bins use the physical on-shell pion measure')
        bounds=jnp.asarray(bounds)
        if bounds.shape!=(6,):
            raise ValueError('FM bins require Q², y and t lower/upper pairs')
        good &= jnp.all(jnp.isfinite(bounds))&jnp.all(bounds[::2]<=bounds[1::2])
        bounds=jnp.where(good,bounds,jnp.zeros(6))
    mpi = c.pion_mass if current == 'CC' else c.neutral_pion_mass
    profile = (mass > mpi/2) & (physical | allow_literal_continuation |
                               (parameters['integrator::COH-t-max'] < 2*mass*mass))
    safe = {k: jnp.where(good & profile, v, 1.) for k, v in parameters.items()}
    en = jnp.where(good & profile & (e > 0), e, 5.)
    sm = jnp.where(good & profile, mass, 12.)
    sl = jnp.where(good & profile, ml, 0.)
    floor=None
    if physical:
        safe['integrator::COH-Q2-max']=2*sm*en
        safe['integrator::COH-t-max']=2*sm*en
        floor=0.
        if bounds is not None:
            floor=jnp.maximum(floor,bounds[0])
            safe['integrator::COH-Q2-max']=jnp.minimum(safe['integrator::COH-Q2-max'],bounds[1])
    pointp = {k: safe[k] for k in inputs.PARAMETER_KEYS}
    common = dict(target_mass=sm, lepton_mass=sl, current=current, constants=c)
    assets = dict(fit=fit, nucleus_table=nucleus_table, use_rs_pion_xsec=use_rs_pion_xsec)
    if fixed_t:
        ts,tw=jnp.atleast_1d(safe['integrator::COH-t-max']),jnp.ones(1)
    else:
        ts,tw=t_nodes(safe,en,**common,**assets,order=t_order,panels=t_panels,physical=physical,bounds=bounds)

    def t_ordinate(tw_pair):
        t, wt = tw_pair

        def evaluate_t(_):
            nus, nw = nu_nodes(safe, t, en, **common, **assets,
                               order=y_order, panels=y_panels,physical=physical,bounds=bounds,floor=floor)

            def nu_ordinate(pair):
                nu, wn = pair

                def evaluate_nu(_):
                    if fixed_q:
                        qs=jnp.atleast_1d(safe['integrator::COH-Q2-max'])
                        lo,hi,angular=q_interval(safe,t,nu,en,**common,floor=floor)
                        qw=jnp.where((qs>=lo)&(qs<=hi)&(angular>0),1.,0.)
                    else:
                        qs,qw=q_nodes(safe,t,nu,en,**common,order=q_order,panels=q_panels,floor=floor)
                    raw = point.density(pointp, en, qs, nu/en, t,
                        mass_number=mass_number,signed_native_compatibility=signed_native_compatibility,
                        literal_angular=allow_literal_continuation and not physical,
                        physical_angular=physical, **common, **assets)
                    active = qw != 0
                    value = wn*jnp.sum(jnp.where(active, qw*raw.value, 0.))
                    negative = jnp.any(active & (raw.value < 0))
                    return value, negative

                return jax.lax.cond(wn != 0, evaluate_nu,
                    lambda _: (jnp.asarray(0., dtype=jnp.float64), jnp.asarray(False)), None)

            vals, neg = jax.lax.map(jax.checkpoint(nu_ordinate), (nus, nw))
            return wt*jnp.sum(vals), jnp.any(neg)

        return jax.lax.cond(wt != 0, evaluate_t,
            lambda _: (jnp.asarray(0., dtype=jnp.float64), jnp.asarray(False)), None)

    values, negative = jax.lax.map(jax.checkpoint(t_ordinate), (ts, tw))
    value = jnp.sum(values)
    above = limits(e, mass, ml, current=current, constants=c)[4]
    value = jnp.where(above, value, 0.)
    physical = ~jnp.any(negative) & (value >= 0)
    assessed = jnp.isfinite(value) & (physical | signed_native_compatibility)
    status = jnp.where(~good, Status.INVALID_INPUT,
        jnp.where(~profile | ~assessed, Status.UNQUALIFIED,
        jnp.where(value == 0, Status.PHYSICAL_ZERO, Status.OK)))
    return Result(jnp.where(good & profile, value, jnp.nan), status,
                  jnp.where(status > 1, status, Status.UNQUALIFIED), jnp.nan)
