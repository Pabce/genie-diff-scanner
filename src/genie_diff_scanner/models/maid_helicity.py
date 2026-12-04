"""Developing MAID2007/2008 helicity dependency with explicit resolved inputs.

Source: GENIE b230cbdd MAIDHelicityAmplModelEMp::{ComputeMAID2007,KCM},
MAIDHelicityAmplModelEMn and MAIDHelicityAmpl; GENIE Collaboration. The native
fit namespace/override resolver is separate from these pure equations. No
RSOriginal provider, cross section, total or derivative qualification follows.
"""
from typing import NamedTuple

import jax.numpy as jnp

from genie_diff_scanner.core.contracts import Status


P33_SCALARS = (
    'DeltaMass', 'DipoleMass2', 'AM@P33(1232)', 'AE@P33(1232)',
    'AS@P33(1232)', 'BetaM@P33(1232)', 'BetaE@P33(1232)',
    'BetaS@P33(1232)', 'GammaM@P33(1232)', 'GammaE@P33(1232)',
    'GammaS@P33(1232)', 'DeltaS@P33(1232)',
)
AMPLITUDE_NAMES = ('A12', 'A32', 'S12', 'Minus1', 'Plus1', 'Minus3',
                   'Plus3', '0Minus', '0Plus')


class Amplitudes(NamedTuple):
    values: object
    native_valid: object
    value_status: object
    gradient_status: object


def polynomial(coefficients, q2):
    """One resolved [a0,c1,c2,c4,beta] fit; native Q⁸ term retained."""
    c = jnp.asarray(coefficients)
    if c.shape != (5,):
        raise ValueError('Expected one five-coefficient amplitude fit')
    q = jnp.asarray(q2)
    q4 = q*q
    return c[0]*(1+c[1]*q+c[2]*q4+c[3]*q4*q4)*jnp.exp(-c[4]*q)


def kcm(pole_mass, q2, mass):
    """Native virtual-photon CM momentum on a positive finite mass domain."""
    w, q, m = map(jnp.asarray, (pole_mass, q2, mass))
    omega = (w*w-m*m-q)/(2*w)
    radicand = omega*omega+q
    # Keep an inactive negative-root branch from contaminating ordinary AD.
    return jnp.where(radicand > 0, jnp.sqrt(jnp.where(radicand > 0, radicand, 1.)), 0.)


def compute(parameters, w, q2, mass, *, resonance, coefficients=None,
            has=(True, True, True), alpha, apply_width_scale=False,
            apply_p33_width_scale=False):
    """Raw MAID2007/2008 source, amplitudes in native GeV conventions.

    The caller supplies the actual resolved target/source coefficients. For
    P11, rows 0 and 2 are the native A12/S12 fits and row 1 is ignored. For
    a generic provider ``coefficients=None`` means the native map is missing.
    Missing/real-photon-only providers return the native zero amplitude vector
    with native_valid=False and UNQUALIFIED status, for explicit fallback.
    All raw derivatives remain unqualified, including coefficient-driven
    provider-availability changes. Malformed inputs remain distinct as NaNs.
    """
    if not isinstance(resonance, str):
        raise TypeError('Static resonance name required')
    if (type(apply_width_scale) is not bool or type(apply_p33_width_scale) is not bool
            or len(has) != 3 or any(type(x) is not bool for x in has)):
        raise TypeError('Static native boolean selectors required')
    w, q, m = jnp.broadcast_arrays(*map(jnp.asarray, (w, q2, mass)))
    valid = jnp.isfinite(w)&jnp.isfinite(q)&jnp.isfinite(m)&(w > 0)&(q >= 0)&(m > 0)
    p = lambda key: jnp.asarray(parameters[key])
    enabled = apply_width_scale or (resonance == 'P33(1232)' and apply_p33_width_scale)
    scale = p('LuisWidthScale') if enabled else jnp.asarray(1.)
    valid &= jnp.isfinite(scale)
    zero = jnp.zeros_like(q)
    native = jnp.ones_like(valid)
    if resonance == 'P33(1232)':
        valid &= jnp.all(jnp.isfinite(jnp.asarray([p(key) for key in P33_SCALARS])))
        valid &= jnp.isfinite(alpha)&(alpha > 0)&(p('DeltaMass') > 0)&(p('DipoleMass2') > 0)
        mr = p('DeltaMass')
        k, kr = kcm(mr, q, m), kcm(mr, zero, m)
        native &= (k > 0)&(kr > 0)
        safe_kr = jnp.where(kr > 0, kr, 1.)
        gd = 1/(1+q/p('DipoleMass2'))**2
        tau = q/(4*m*m)
        am = p('AM@P33(1232)')*(1+p('BetaM@P33(1232)')*q)*jnp.exp(-p('GammaM@P33(1232)')*q)*gd*k/safe_kr
        ae = p('AE@P33(1232)')*(1+p('BetaE@P33(1232)')*q)*jnp.exp(-p('GammaE@P33(1232)')*q)*gd*k/safe_kr
        scalar = p('AS@P33(1232)')*(1+p('BetaS@P33(1232)')*q)/(1+p('DeltaS@P33(1232)')*tau)*jnp.exp(-p('GammaS@P33(1232)')*q)*gd*k*k/(safe_kr*safe_kr)
        a12 = -.5*(am+3*ae)*1e-3*scale
        a32 = .5*jnp.sqrt(3.)*(ae-am)*1e-3*scale
        s12 = -jnp.sqrt(2.)*scalar*1e-3*scale
        norm = jnp.sqrt((m/mr)*safe_kr/(2*jnp.pi*alpha))
        fm1, fm3 = -norm*a12, -norm*a32
        f0p = norm*q/jnp.where(k*k > 0, k*k, 1.)*s12
        values = jnp.stack((a12, a32, s12, fm1, -fm1, fm3, -fm3, -f0p, f0p), axis=-1)
    elif coefficients is None:
        values = jnp.zeros(q.shape+(9,))
        native &= False
    else:
        coeff = jnp.asarray(coefficients)
        if coeff.shape != (3, 5):
            raise ValueError('Expected resolved three by five coefficient array')
        used = (True, False, True) if resonance == 'P11(1440)' else has
        valid &= jnp.all(jnp.isfinite(jnp.stack([coeff[i] for i in range(3) if used[i]]))) if any(used) else True
        parts = [polynomial(coeff[i], q)*1e-3*scale if used[i] else zero for i in range(3)]
        if resonance != 'P11(1440)':
            depends = jnp.any(jnp.asarray([has[i] & jnp.any(coeff[i, 1:] != 0) for i in range(3)]))
            native &= jnp.asarray(any(has))&((q <= 1e-12)|depends)
        values = jnp.stack((*parts, zero, zero, zero, zero, zero, zero), axis=-1)
    values = jnp.where(native[..., None], values, 0.)
    finite = jnp.all(jnp.isfinite(values), axis=-1)
    status = jnp.where(~valid, Status.INVALID_INPUT, jnp.where(~native|~finite, Status.UNQUALIFIED, Status.OK))
    return Amplitudes(jnp.where(valid[..., None], values, jnp.nan), valid&native,
                      status, jnp.where(status == Status.INVALID_INPUT, status, Status.UNQUALIFIED))
