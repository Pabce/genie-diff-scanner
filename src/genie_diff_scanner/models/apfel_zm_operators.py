"""Massless APFEL 3.1.1 per-component NLO operator assembly.

Five supplied coefficient columns remain explicit inputs. This module does
not construct or freeze a PDF/grid/coefficient table, evolve PDFs, convolve
structure functions, or qualify an NLO cross section. The optional operator
float32 assignment has no straight-through derivative.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Status

CKM_KEYS = ('Mud', 'Mus', 'Mub', 'Mcd', 'Mcs', 'Mcb', 'Mtd', 'Mts', 'Mtb')
PARAMETER_KEYS = CKM_KEYS + ('Sin2ThW', 'MassW', 'MassZ', 'Rho')
COEFFICIENT_KEYS = ('C2q', 'C2g', 'CLq', 'CLg', 'C3q')


class Result(NamedTuple):
    operators: object
    value_status: object
    gradient_status: object


@jax.custom_jvp
def _rounded_operator(value):
    return value.astype(jnp.float32).astype(jnp.float64)


@_rounded_operator.defjvp
def _rounded_operator_jvp(primals, tangents):
    (value,), (tangent,) = primals, tangents
    # The literal quantized map is not the continuous construction profile.
    # NaN makes an attempted derivative explicit instead of supplying JAX's
    # ordinary straight-through narrowing tangent.
    return _rounded_operator(value), tangent*jnp.asarray(jnp.nan, dtype=value.dtype)


def _cc_even(cq, cg, v, nf, eta, r):
    """Native grouped F2/FL expressions; cq/cg have [N,2] shape."""
    ud, us, ub, cd, cs, cb, td, ts, tb = v
    kl, kc, kb, kt = ud+us, cd+cs, ub+cb, td+ts+tb
    z = jnp.zeros_like(cq)
    light = [z, 2*kl*(cq/6), 2*kl*cg, z,
             -eta*r*(2*ud+us)*cq/2, -eta*us*cq/2, z, z, z,
             r*us*cq/2, (2*ud-us)*cq/6, kl*cq/6, kl*cq/10, kl*cq/15]
    charm = [z, 2*kc*(cq/6), 2*kc*cg, z,
             -eta*r*cd*cq/2, eta*(cd-2*cs)*cq/6, eta*kc*cq/3, z, z,
             -r*cd*cq/2, (cd-2*cs)*cq/6, -kc*cq/6, kc*cq/10, kc*cq/15]
    bottom = [z, 2*kb*(cq/6), 2*kb*cg, z,
              -eta*r*ub*cq/2, -eta*ub*cq/6, -eta*(ub-3*cb)*cq/12,
              -eta*kb*cq/4, z, r*ub*cq/2, ub*cq/6,
              (ub-3*cb)*cq/12, -3*kb*cq/20, kb*cq/15]
    top = [z, 2*kt*(cq/6), 2*kt*cg, z,
           -eta*r*td*cq/2, eta*(td-2*ts)*cq/6, eta*(td+ts)*cq/12,
           eta*(td+ts-4*tb)*cq/20, eta*kt*cq/5,
           -r*td*cq/2, (td-2*ts)*cq/6, (td+ts)*cq/12,
           (td+ts-4*tb)*cq/20, -2*kt*cq/15]
    rows = [jnp.stack(c, axis=-2) for c in (light, charm, bottom, top)]
    return jnp.stack([row if h <= nf else jnp.zeros_like(row)
                      for h, row in enumerate(rows, 3)], axis=1)


def _cc_odd(cq, v, nf, eta, r):
    ud, us, ub, cd, cs, cb, td, ts, tb = v
    kl, kc, kb, kt = ud+us, cd+cs, ub+cb, td+ts+tb
    z = jnp.zeros_like(cq)
    light = [z, z, z, kl*cq/3, r*us*cq/2, (2*ud-us)*cq/6,
             kl*cq/6, kl*cq/10, kl*cq/15,
             -eta*r*(2*ud+us)*cq/2, -eta*us*cq/2, z, z, z]
    charm = [z, z, z, kc*cq/3, -r*cd*cq/2, (cd-2*cs)*cq/6,
             -kc*cq/6, kc*cq/10, kc*cq/15,
             -eta*r*cd*cq/2, eta*(cd-2*cs)*cq/6, eta*kc*cq/3, z, z]
    bottom = [z, z, z, kb*cq/3, r*ub*cq/2, ub*cq/6,
              (ub-3*cb)*cq/12, -3*kb*cq/20, kb*cq/15,
              -eta*r*ub*cq/2, -eta*ub*cq/6,
              -eta*(ub-3*cb)*cq/12, -eta*kb*cq/4, z]
    top = [z, z, z, kt*cq/3, -r*td*cq/2, (td-2*ts)*cq/6,
           (td+ts)*cq/12, (td+ts-4*tb)*cq/20, -2*kt*cq/15,
           -eta*r*td*cq/2, eta*(td-2*ts)*cq/6, eta*(td+ts)*cq/12,
           eta*(td+ts-4*tb)*cq/20, eta*kt*cq/5]
    rows = [jnp.stack(c, axis=-1) for c in (light, charm, bottom, top)]
    return jnp.stack([row if h <= nf else jnp.zeros_like(row)
                      for h, row in enumerate(rows, 3)], axis=1)


def _nc_component(cq, cg, weights, h, nf, r, odd=False):
    """Native nf-dimensional projection of the six-flavor singlet."""
    zero = jnp.zeros_like(cq)
    values = [zero for _ in range(14)]
    if h > nf:
        return jnp.stack(values, axis=-1)
    singlet, base = (3, 2) if odd else (1, 7)
    if h == 3:
        # Input charge order is PDG d,u,s,c,b,t, as in ComputeChargesDIS.
        d, u, s = weights[:3]
        total = d+u+s
        if odd:
            values[singlet] = total*cq/nf
        else:
            values[singlet] = total*(cq/nf)
            values[2] = total*cg
        values[base+2] = r*(u-d)*cq/2
        values[base+3] = (d+u-2*s)*cq/6
        for k in range(4, nf+1):
            values[base+k] = total*cq/k/(k-1)
    else:
        charge = weights[h-1]
        values[singlet] = charge*cq/nf if odd else charge*(cq/nf)
        if not odd:
            values[2] = charge*cg
        values[base+h] = -charge*cq/h
        for k in range(h+1, nf+1):
            values[base+k] = charge*cq/k/(k-1)
    return jnp.stack(values, axis=-1)


def assemble(nlo_coefficients, alpha_s, q2, parameters, *, nf, current,
             target, probe_sign, operator_storage='continuous'):
    """Return [N,4,14,3] operators for h=3..6, PDF basis0..13, F2/FL/xF3.

    N includes the supplied explicit terminal coefficient slot. Five input
    columns are the NLO first-row coefficients in COEFFICIENT_KEYS order;
    the caller owns continuous versus native SC float32 storage. LO delta
    is added at displacement zero only. Current Q² and alpha_s are explicit.

    `operator_storage='float32'` narrows EACH grouped native entry and
    widens it for downstream double arithmetic. Its JVP is deliberately
    NaN, never a straight-through derivative. Neither policy qualifies
    coefficient construction, a whole grid, or an observable derivative.
    """
    if set(parameters) != set(PARAMETER_KEYS):
        raise ValueError('All thirteen HEDIS EW consumer controls are required')
    if type(nf) is not int or nf not in (3, 4, 5, 6):
        raise ValueError('Static native nf must be 3..6')
    if current not in ('CC', 'NC') or target not in ('proton', 'neutron'):
        raise ValueError('Explicit CC/NC and proton/neutron selectors required')
    if type(probe_sign) is not int or probe_sign not in (-1, 1):
        raise ValueError('Static neutrino sign must be +1 or -1')
    if operator_storage not in ('continuous', 'float32'):
        raise ValueError('Unknown per-entry operator storage policy')
    coeff = jnp.asarray(nlo_coefficients, dtype=jnp.float64)
    if coeff.ndim != 2 or coeff.shape[1] != 5 or coeff.shape[0] < 2:
        raise ValueError('Five NLO columns with explicit terminal slot required')
    p = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in parameters.items()}
    if any(v.ndim != 0 for v in p.values()):
        raise ValueError('EW controls are scalars')
    a, q = jnp.asarray(alpha_s, dtype=jnp.float64), jnp.asarray(q2, dtype=jnp.float64)
    if a.ndim or q.ndim:
        raise ValueError('One Q²/alpha_s operator profile per call')
    valid = (jnp.all(jnp.isfinite(coeff)) & jnp.isfinite(a) & (a >= 0)
             & jnp.isfinite(q) & (q > 0)
             & jnp.all(jnp.stack([jnp.isfinite(v) for v in p.values()])))
    # All XML scalars must be finite; positive boson masses and effective
    # weak-angle constraints belong to the active NC charge construction.
    rho_den = jnp.where(p['Rho'] != -1, 1+p['Rho'], 1.)
    mz = jnp.where(p['MassZ'] != 0, p['MassZ'], 1.)
    effective = 1-p['MassW']*p['MassW']/mz/mz/rho_den
    s = jnp.where(p['Rho'] == 0, p['Sin2ThW'], effective)
    if current == 'NC':
        valid &= (p['MassW'] > 0) & (p['MassZ'] > 0) & (p['Rho'] != -1)
        valid &= jnp.isfinite(s) & (s > 0) & (s < 1)
    safe = jnp.where(valid, coeff, 0.)
    coupling = jnp.where(valid, a, 0.)/4/jnp.pi
    delta = (jnp.arange(coeff.shape[0]) == 0).astype(jnp.float64)
    c2q = delta+coupling*safe[:, 0]
    c2g = coupling*safe[:, 1]
    clq = coupling*safe[:, 2]
    clg = coupling*safe[:, 3]
    c3q = delta+coupling*safe[:, 4]
    r = 1 if target == 'proton' else -1
    if current == 'CC':
        v = [jnp.where(valid, p[k], 0.)**2 for k in CKM_KEYS]
        even = _cc_even(jnp.stack((c2q, clq), axis=-1),
                        jnp.stack((c2g, clg), axis=-1), v, nf, probe_sign, r)
        odd = _cc_odd(c3q, v, nf, probe_sign, r)
        result = jnp.concatenate((even, odd[..., None]), axis=-1)
    else:
        s = jnp.where(valid, s, .25); massz = jnp.where(valid, p['MassZ'], 91.)
        sq = jnp.where(valid, q, 1.)
        pz = sq/(sq+massz*massz)/(4*s*(1-s))
        vd, vu = -.5+2/3*s, .5-4/3*s
        vector = jnp.stack((vd, vu, vd, vu, vd, vu))
        axial = jnp.asarray([-.5, .5, -.5, .5, -.5, .5])
        b = .5*(vector*vector+axial*axial)*(pz*pz)
        d = 2*vector*axial*.5*(pz*pz)
        result = jnp.stack([jnp.stack((
            _nc_component(c2q, c2g, b, h, nf, r),
            _nc_component(clq, clg, b, h, nf, r),
            _nc_component(c3q, jnp.zeros_like(c3q), d, h, nf, r, odd=True)),
            axis=-1) for h in range(3, 7)], axis=1)
    if operator_storage == 'float32':
        result = _rounded_operator(result)
    finite = jnp.all(jnp.isfinite(result))
    status = jnp.where(~valid, Status.INVALID_INPUT,
                       jnp.where(finite, Status.OK, Status.UNQUALIFIED))
    return Result(jnp.where(valid, result, jnp.nan), status,
                  jnp.where(status > 1, status, Status.UNQUALIFIED))
