"""Pure JAX inverse beta decay for the pinned native GENIE contracts.

Strumia--Vissani equations are independently expressed from the native
implementation by Corey Reed / GENIE Collaboration (b230cbdd). The raw native
Q² density checks beam energy, but does not enforce Q² support. Its physical
projection and QELXSec total therefore have a separate, explicit support rule.
Natural units: GeV^-4 for dσ/dQ²; GeV^-2 for Q² integrals, per free nucleon.
"""
from typing import NamedTuple
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models.free_weak import weak_q2_limits
from genie_diff_scanner.numerics.cubic import not_a_knot, evaluate as evaluate_spline

KEYS = ('CabibboAngle', 'QEL-FA0', 'QEL-Ma', 'QEL-Mv',
        'AnomMagnMoment-P', 'AnomMagnMoment-N')


class Constants(NamedTuple):
    proton_mass: float = .938272081
    neutron_mass: float = .939565413
    electron_mass: float = .0005109989461
    pion_mass: float = .13957018
    gf: float = 1.16639e-5
    alpha: float = 1 / 137.03599976


class PhaseSpace(NamedTuple):
    """PDG masses/cut used by native KPhaseSpace, distinct from formula constants."""
    proton_mass: float = .938272081
    neutron_mass: float = .939565413
    electron_mass: float = .0005109989461
    q2_min: float = 1e-10


def _channel(probe, hit):
    if (probe, hit) not in ((-12, 2212), (12, 2112)):
        raise ValueError('IBD requires electron antineutrino/proton or electron neutrino/neutron')


def _parameters(p):
    if set(p) != set(KEYS):
        raise ValueError('StrumiaVissani requires exactly its six active XML physics parameters')


def q2_limits(energy, *, probe=-12, hit=2212, phase_space=PhaseSpace()):
    _channel(probe, hit)
    p = phase_space
    mi, mf = ((p.proton_mass, p.neutron_mass) if hit == 2212
              else (p.neutron_mass, p.proton_mass))
    return weak_q2_limits(jnp.asarray(energy), mi, mf, p.electron_mass, q2_min=p.q2_min)


def _valid(p, energy, q2, constants, phase_space, epsilon):
    return (jnp.isfinite(energy) & (energy > 0) & jnp.isfinite(q2)
            & jnp.all(jnp.isfinite(jnp.asarray(tuple(p.values()))))
            & (p['QEL-Ma'] != 0) & (p['QEL-Mv'] != 0)
            & jnp.all(jnp.isfinite(jnp.asarray(constants)))
            & jnp.all(jnp.asarray(constants) > 0)
            & jnp.all(jnp.isfinite(jnp.asarray(phase_space)))
            & jnp.all(jnp.asarray(phase_space) > 0)
            & jnp.isfinite(epsilon) & (epsilon > 0))


def strumia_vissani_native_dq2(p, energy, q2, *, probe=-12, hit=2212,
                               constants=Constants(), phase_space=PhaseSpace(), epsilon=1e-10):
    """Raw native dσ/dQ² with native energy checks and assertion domains.

    Numeric assertion failures become NaN, never zero or an analytic continuation.
    Epsilon is a numerical assertion threshold (10**-EpsilonMag), not a fit
    coordinate. This interface does not invent a Q² veto absent from native XSec.
    Use supported_dq2 / integral for the physical native phase-space projection.
    """
    _channel(probe, hit); _parameters(p)
    energy, q2 = jnp.asarray(energy), jnp.asarray(q2)
    c = constants
    m = (c.proton_mass + c.neutron_mass) / 2
    delta = c.neutron_mass - c.proton_mass
    mi, mf = ((c.proton_mass, c.neutron_mass) if hit == 2212
              else (c.neutron_mass, c.proton_mass))
    t, m2, e2 = -q2, m*m, c.electron_mass**2
    ee = energy + (t-mf*mf+mi*mi)/(2*mi)
    su = (2*mi*(energy+ee)-e2) * (1 if hit == 2212 else -1)
    denom = 2*jnp.pi*(2*mi*energy)**2
    tau = t/(4*m2)
    xi = p['AnomMagnMoment-P'] - 1 - p['AnomMagnMoment-N']
    fd = (1-tau)*(1-t/p['QEL-Mv']**2)**2
    gd = 1-t/p['QEL-Ma']**2
    pd = c.pion_mass**2-t
    f1, f2 = (1-(1+xi)*tau)/fd, xi/fd
    g1 = p['QEL-FA0']/gd**2
    g2 = 2*m2*g1/pd
    f12, f22, g12, g22 = f1*f1, f2*f2, g1*g1, g2*g2
    fg, ff, gg = g1*(f1+f2), f1*f2, g1*g2
    a = (t-e2)*(4*f12*(4*m2+t+e2) + 4*g12*(-4*m2+t+e2)
                   + f22*(t*t/m2+4*(t+e2)) + 4*g22*e2*t/m2
                   + 8*ff*(2*t+e2) + 16*gg*e2)
    a -= delta**2*((4*f12+t*f22/m2)*(4*m2+t-e2) + 4*g12*(4*m2-t+e2)
                   + 4*g22*e2*(t-e2)/m2 + 8*ff*(2*t-e2) + 16*gg*e2)
    a -= 32*e2*m*delta*fg
    b = 16*t*fg + 4*e2*delta*(f22+ff+2*gg)/m2
    cc = 4*f12+4*g12-t*f22/m2
    value = c.gf**2*jnp.cos(p['CabibboAngle'])**2/denom*(a-su*b+su*su*cc)/16
    # Safe inactive arguments avoid NaN derivatives for open zero-energy domains.
    safe_ee = jnp.where(ee > epsilon, ee, c.electron_mass*2)
    radiative = 1+c.alpha/jnp.pi*(6+1.5*jnp.log(c.proton_mass/(2*safe_ee))
                                 +1.2*(c.electron_mass/safe_ee)**1.5)
    assertion_ok = ((jnp.abs(denom) > epsilon) & (jnp.abs(fd) > epsilon)
                    & (jnp.abs(gd) > epsilon) & (jnp.abs(pd) > epsilon) & (ee > epsilon))
    if hit == 2112:
        velocity2 = 1-e2/safe_ee**2
        eta = 2*jnp.pi*c.alpha/jnp.sqrt(jnp.where(velocity2 > 0, velocity2, 1.))
        value *= eta/(-jnp.expm1(-eta))
        assertion_ok &= velocity2 > 0
    value *= radiative
    ps = phase_space
    pi, pf = ((ps.proton_mass, ps.neutron_mass) if hit == 2212
              else (ps.neutron_mass, ps.proton_mass))
    threshold = jnp.maximum(0., ((pf+ps.electron_mass)**2-pi*pi)/(2*pi))
    native_energy = (energy > threshold) & (energy <= m/2)
    valid = _valid(p, energy, q2, c, ps, epsilon)
    return jnp.where(valid, jnp.where(native_energy, jnp.where(assertion_ok, value, jnp.nan), 0.), jnp.nan)


def strumia_vissani_supported_dq2(p, energy, q2, *, probe=-12, hit=2212, **options):
    """Restrict the raw density to the native QELXSec phase-space interval."""
    energy,q2=map(jnp.asarray,(energy,q2))
    lo, hi, above = q2_limits(energy, probe=probe, hit=hit,
                             phase_space=options.get('phase_space', PhaseSpace()))
    value = strumia_vissani_native_dq2(p, energy, q2, probe=probe, hit=hit, **options)
    support = above & (q2 >= lo) & (q2 <= hi)
    # Malformed inputs are not hidden by the support mask.
    valid = _valid(p, energy, q2, options.get('constants', Constants()),
                   options.get('phase_space', PhaseSpace()), options.get('epsilon', 1e-10))
    return jnp.where(valid, jnp.where(support, value, 0.), jnp.nan)


def strumia_vissani_integral(p, energy, *, probe=-12, hit=2212,
                             q2_lower=None, q2_upper=None, order=64, **options):
    """Q² integral with live endpoints; fixed-rule error must be refined separately."""
    _channel(probe, hit); _parameters(p)
    if order < 2: raise ValueError('Quadrature order must be at least two')
    energy = jnp.asarray(energy)
    lo, hi, above = q2_limits(energy, probe=probe, hit=hit,
                             phase_space=options.get('phase_space', PhaseSpace()))
    if q2_lower is not None: lo = jnp.maximum(lo, q2_lower)
    if q2_upper is not None: hi = jnp.minimum(hi, q2_upper)
    width = jnp.where(above, jnp.maximum(hi-lo, 0.), 0.)
    x, w = map(jnp.asarray, np.polynomial.legendre.leggauss(order))
    q = lo+width*(x+1)/2
    raw = strumia_vissani_native_dq2(p, energy, q, probe=probe, hit=hit, **options)
    value = width*jnp.dot(w, raw)/2
    valid = _valid(p, energy, jnp.asarray(0.), options.get('constants', Constants()),
                   options.get('phase_space', PhaseSpace()), options.get('epsilon', 1e-10))
    if q2_lower is not None: valid &= jnp.isfinite(q2_lower)
    if q2_upper is not None: valid &= jnp.isfinite(q2_upper)
    if q2_lower is not None and q2_upper is not None: valid &= q2_lower <= q2_upper
    return jnp.where(valid, jnp.where(width > 0, value, 0.), jnp.nan)


class LeptonMeasure(NamedTuple):
    cosine: object
    dsigma_d_energy: object
    valid: object


def strumia_vissani_lepton_measure(p, energy, lepton_energy, *, probe=-12, hit=2212, **options):
    """Analytic delta measure dσ/dEe δ(cosθ-cosθ(Ee)) on the free-target curve.

    Ee includes the charged-lepton rest mass. The density is GeV^-3. This is
    not an ordinary two-dimensional density; finite energy bins use its pushforward.
    """
    _channel(probe,hit)
    ps=options.get('phase_space',PhaseSpace());e,ee=map(jnp.asarray,(energy,lepton_energy))
    mi,mf=((ps.proton_mass,ps.neutron_mass) if hit==2212 else (ps.neutron_mass,ps.proton_mass))
    q2=2*mi*(e-ee)+mi*mi-mf*mf
    pe2=ee*ee-ps.electron_mass**2
    pe=jnp.sqrt(jnp.where(pe2>0,pe2,1.))
    cosine=(2*e*ee-ps.electron_mass**2-q2)/(2*e*pe)
    value=2*mi*strumia_vissani_supported_dq2(p,e,q2,probe=probe,hit=hit,**options)
    valid=jnp.isfinite(ee)&(ee>ps.electron_mass)&(pe2>0)&jnp.isfinite(value)
    return LeptonMeasure(jnp.where(valid,cosine,jnp.nan),jnp.where(valid,value,jnp.nan),valid)


def strumia_vissani_energy_bin(p, energy, lower, upper, *, probe=-12, hit=2212, **options):
    """Exact pushforward of a total-lepton-energy bin into the native Q² measure."""
    _channel(probe,hit)
    ps=options.get('phase_space',PhaseSpace())
    mi,mf=((ps.proton_mass,ps.neutron_mass) if hit==2212 else (ps.neutron_mass,ps.proton_mass))
    qlo=2*mi*(energy-upper)+mi*mi-mf*mf
    qhi=2*mi*(energy-lower)+mi*mi-mf*mf
    value=strumia_vissani_integral(p,energy,probe=probe,hit=hit,q2_lower=qlo,q2_upper=qhi,**options)
    valid=jnp.isfinite(lower)&jnp.isfinite(upper)&(lower>=ps.electron_mass)&(lower<=upper)
    return jnp.where(valid,value,jnp.nan)


def oxygen_total(parameters, energy, *, probe, knots, cross_sections, target=1000080160):
    """KLV O16 total-only interpolation in GeV^-2 per nucleus.

    The native fixed tabulation is an explicit numerical asset, supplied by the
    caller with its provenance. This module contains no copied table payload and
    performs no native lookup. There are no active XML physics parameters in KLV.
    Native XSec's constant-one placeholder is intentionally not a density API.
    """
    if parameters:raise ValueError('KLV oxygen has no active XML physics parameters')
    if probe not in (-12,12) or target!=1000080160:
        raise ValueError('KLV oxygen requires electron (anti)neutrino on O16')
    minimum=.015 if probe==12 else .0114
    e=jnp.asarray(energy);x,y=map(jnp.asarray,(knots,cross_sections))
    spline=not_a_knot(x,y)
    valid=(spline.valid&jnp.all(y>=0)&(x[0]==minimum)&(x[-1]==.1)
           &jnp.isfinite(e)&(e>0))
    value=evaluate_spline(spline,e)
    return jnp.where(valid,jnp.where((e>=minimum)&(e<=.1),value,0.),jnp.nan)


class MapSelection(NamedTuple):
    model: str
    matched_key: int | None
    ignored_keys: tuple


def select_native_ibd_model(target_pdg, *, default_model='genie::StrumiaVissaniIBDPXSec/Default',
                            refinements=None, isotopes_use_same_model=True):
    """Resolve pinned IBDXSecMap exactly, including its inconsistent key lookup.

    LoadConfig inserts Z keys when isotopes_use_same_model=True, but SelectModel
    always looks up the target PDG. Those refinements are consequently inactive
    for nuclear PDGs. This is explicit native configuration compatibility, not a
    proposed fix to GENIE. Missing/unsupported selected physics is still an error
    for a caller that tries to compile it; routing never manufactures a density.
    """
    from genie_diff_scanner.core.contracts import Target
    if not isinstance(isotopes_use_same_model,bool):raise ValueError('Isotope selection is discrete')
    a,z=(target_pdg//10)%1000,(target_pdg//10000)%1000
    Target(target_pdg,a,z)
    mapping={};origins={};ignored=[]
    refs=refinements or {}
    for pdg in sorted(refs,key=lambda k:((k//10000)%1000,(k//10)%1000)):
        ai,zi=(pdg//10)%1000,(pdg//10000)%1000;Target(pdg,ai,zi)
        if not (1<=zi<140 and zi<=ai<3*zi):ignored.append(pdg);continue
        key=zi if isotopes_use_same_model else pdg
        if key in mapping:ignored.append(pdg);continue
        mapping[key]=refs[pdg];origins[key]=pdg
    if isotopes_use_same_model:ignored.extend(origins.values())
    return MapSelection(mapping.get(target_pdg,default_model),origins.get(target_pdg),tuple(sorted(ignored)))


def strumia_vissani_lepton_angle_bin(p, energy, lower, upper, *, cosine_lower=-1.,
                                      cosine_upper=1., probe=-12, hit=2212,
                                      order=64, **options):
    """Finite total-lepton-energy/cosine rectangle on the physical delta measure."""
    import jax
    from .leptonic import _angular_energy_segments

    _channel(probe, hit)
    e, lower, upper, c0, c1 = map(jnp.asarray, (energy, lower, upper, cosine_lower, cosine_upper))
    ps = options.get('phase_space', PhaseSpace())
    constants = options.get('constants', Constants())
    epsilon = options.get('epsilon', 1e-10)
    mi, mf = ((ps.proton_mass, ps.neutron_mass) if hit == 2212
              else (ps.neutron_mass, ps.proton_mass))
    qlo, qhi, above = q2_limits(e, probe=probe, hit=hit, phase_space=ps)
    center = e + (mi**2-mf**2)/(2*mi)
    lo = jnp.maximum(lower, center-qhi/(2*mi))
    hi = jnp.maximum(lo, jnp.minimum(upper, center-qlo/(2*mi)))
    es = jnp.where(above, e, 1.)
    start, end = _angular_energy_segments(lo, hi, c0, c1, mass=ps.electron_mass,
                                          boost_ratio=mi/es,
                                          offset=-mi+(mf**2-mi**2-ps.electron_mass**2)/(2*es))
    integral = jax.vmap(lambda a,b: strumia_vissani_energy_bin(
        p, e, a, b, probe=probe, hit=hit, order=order, **options))(start,end)
    value = jnp.where(above, jnp.sum(integral), 0.)
    valid = (_valid(p,e,jnp.asarray(0.),constants,ps,epsilon)
             & jnp.isfinite(lower) & jnp.isfinite(upper) & (lower >= ps.electron_mass) & (lower <= upper)
             & jnp.isfinite(c0) & jnp.isfinite(c1) & (c0 >= -1) & (c0 <= c1) & (c1 <= 1))
    return jnp.where(valid, value, jnp.nan)


def is_native_map_refinement_key(pdg):
    """Whether native LoadConfig visits this exact canonical registry key."""
    if type(pdg) is not int:
        return False
    z,a=(pdg//10000)%1000,(pdg//10)%1000
    return pdg==1000000000+10000*z+10*a and 1<=z<140 and z<=a<3*z


def resolve_ibd_map(target, *, default_model, refinements, isotopes_use_same_model,
                    policy='native_literal'):
    """Resolve canonical native keys, with a separately named corrected policy.

    The loading order and first-insert collision behavior are source-defined.
    Only the lookup key differs in the opt-in corrected isotope policy.
    """
    from genie_diff_scanner.core.contracts import Target

    if not isinstance(target, Target):
        raise TypeError('A typed target is required for IBD map routing')
    if type(isotopes_use_same_model) is not bool:
        raise ValueError('Isotope map mode is discrete')
    if policy not in ('native_literal','isotope_z_corrected'):
        raise ValueError('Unknown IBD map key policy')
    if policy=='isotope_z_corrected' and not isotopes_use_same_model:
        raise ValueError('Corrected element lookup requires isotope mode')
    if any(type(pdg) is not int for pdg in refinements):
        raise ValueError('Explicit integer native target PDG keys required')

    def cell(pdg):
        return (pdg//10000)%1000, (pdg//10)%1000

    mapping, ignored = {}, []
    for pdg in sorted(refinements, key=cell):
        z,_=cell(pdg)
        if not is_native_map_refinement_key(pdg):
            ignored.append(pdg)
            continue
        key=z if isotopes_use_same_model else pdg
        if key in mapping:
            ignored.append(pdg)
            continue
        mapping[key]=(refinements[pdg],pdg)

    if isotopes_use_same_model and policy=='native_literal':
        ignored.extend(origin for _,origin in mapping.values())
        return MapSelection(default_model,None,tuple(sorted(ignored)))
    key=target.Z if policy=='isotope_z_corrected' and target.kind=='nucleus' else target.pdg
    selected, origin=mapping.get(key,(default_model,None))
    return MapSelection(selected,origin,tuple(sorted(ignored)))
