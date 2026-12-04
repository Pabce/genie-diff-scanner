"""Live Newton-form evaluation of the native BBA07 cardinal polynomials."""
from math import comb, factorial
from typing import NamedTuple

import jax.numpy as jnp

from .elastic_form_factors import NATIVE_PROTON_MASS, NATIVE_NEUTRON_MASS, _dipole


class FormFactors(NamedTuple):
    corrections: object
    rational: object
    moments: object
    axial: object


def prepare(parameters):
    """Change basis exactly in real arithmetic; all XML entries remain live."""
    matrix = jnp.asarray([[(-1)**(k-i) * comb(k, i) / factorial(k) if i <= k else 0.
                           for i in range(7)] for k in range(7)])
    values = jnp.asarray([[parameters[f'BBA07-{form}-p{i}'] for i in range(1, 8)]
                          for form in ('Gep', 'Gmp', 'Gen', 'Gmn')])
    rational = jnp.asarray([[parameters[f'BBA07-{form}-{key}'] for key in ('a1', 'b1', 'b2', 'b3')]
                            for form in ('Gep', 'Gmp')])
    moments = jnp.asarray([parameters['AnomMagnMoment-P'], parameters['AnomMagnMoment-N']])
    axial = jnp.asarray([parameters['QEL-FA0'], parameters['QEL-Ma']])
    return FormFactors(values @ matrix.T, rational, moments, axial)


def evaluate(parameters, q2, initial_mass, pion_mass):
    """F1V, xiF2V, FA and Fp for the LS CC BBA07/Dipole provider."""
    proton = q2 / (4 * NATIVE_PROTON_MASS**2)
    neutron = q2 / (4 * NATIVE_NEUTRON_MASS**2)

    def argument(tau):
        return 12 * jnp.sqrt(tau) / (jnp.sqrt(tau) + jnp.sqrt(1 + tau))

    xp, xn = argument(proton), argument(neutron)

    def correction(coefficients, x):
        result = coefficients[-1]
        for i in range(5, -1, -1):
            result = coefficients[i] + (x - i) * result
        return result

    def base(coefficients):
        a, b, c, d = coefficients
        return (1 + proton * a) / (1 + proton * (b + proton * (c + proton * d)))

    cp, cm, cn, c_mn = parameters.corrections
    rp, rm = parameters.rational
    mu_p, mu_n = parameters.moments
    gp = correction(cp, xp) * base(rp)
    mp = correction(cm, xp) * base(rm)
    gn = correction(cn, xn) * gp * 1.7 * neutron / (1 + 3.3 * neutron)
    mn = mu_n * correction(c_mn, xn) * mp
    electric = gp - gn
    magnetic = mu_p * mp - mn
    tau = q2 / (4 * initial_mass**2)
    f1 = (electric + tau * magnetic) / (1 + tau)
    f2 = (magnetic - electric) / (1 + tau)
    fa = parameters.axial[0] * _dipole(q2, parameters.axial[1])
    fp = 2 * initial_mass**2 * fa / (pion_mass**2 + q2)
    return f1, f2, fa, fp
