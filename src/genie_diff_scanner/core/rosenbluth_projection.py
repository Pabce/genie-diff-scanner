"""Physical stationary free Rosenbluth angular and finite-bin projections."""
import jax.numpy as jnp

from .contracts import Measure
from .prediction_adapter import scalar_prediction
from ..models import free_elastic


ANGLE = 'elastic_angular_density'
BIN = 'elastic_outgoing_bin'


def build(observable, model, mass, lepton, proton, alpha, cut, order, form_factor_options):
    """Return a source measure, scalar evaluator and selected cut-boundary test."""
    kwargs = dict(proton=proton, alpha=alpha, lepton_mass=lepton, **form_factor_options)

    if observable == ANGLE:
        coordinates = ('energy_GeV', 'costheta_l')
        measure = Measure(('costheta_l',), 'GeV^-2', 'per_nucleon',
                          support_description='Two-body elastic delta support Eprime=Eelastic(E,costheta)')

        def point(p, row):
            result = free_elastic.rosenbluth_elastic_measure(
                model, p, *row, mass, scale=p['QEL-EM-XSecScale'], q2_min=cut(p), **kwargs)
            return scalar_prediction(jnp.where(cut(p) > 0, result.dsigma_dcosine, jnp.nan))

        def cut_tie(p, rows):
            energy, cosine = rows.T
            q2 = free_elastic.q2_from_cosine(energy, cosine, mass, lepton)
            low, high = free_elastic.native_em_q2_limits(energy, mass, lepton, 0.)
            return (q2 == cut(p)) & (q2 >= low) & (q2 <= high)

    elif observable == BIN:
        coordinates = ('energy_GeV', 'Eprime_lower_GeV', 'Eprime_upper_GeV',
                       'costheta_lower', 'costheta_upper')
        measure = Measure((), 'GeV^-2', 'per_nucleon', kind='integral',
                          support_description='Finite outgoing Eprime/costheta rectangle of the elastic measure')

        def point(p, row):
            e, el, eh, cl, ch = row

            def panel(lower, upper):
                return free_elastic.rosenbluth_bin(
                    model, p, e, lower, upper, cl, ch, mass, scale=p['QEL-EM-XSecScale'],
                    q2_min=cut(p), order=order, **kwargs)

            if model == 'BBA03':
                middle = jnp.clip(e-p['BBA03-Q2Max']/(2*mass), el, eh)
                value = panel(el, middle) + panel(middle, eh)
            else:
                value = panel(el, eh)
            return scalar_prediction(value)

        def cut_tie(p, rows):
            energy, el, eh, cl, ch = rows.T
            low, high = free_elastic.native_em_q2_limits(energy, mass, lepton, 0.)
            low = jnp.maximum(jnp.maximum(low, 2*mass*(energy-eh)),
                              free_elastic.q2_from_cosine(energy, ch, mass, lepton))
            high = jnp.minimum(jnp.minimum(high, 2*mass*(energy-el)),
                               free_elastic.q2_from_cosine(energy, cl, mass, lepton))
            return (low < high) & ((cut(p) == low) | (cut(p) == high))
    else:
        raise ValueError('Unknown Rosenbluth elastic projection')
    return coordinates, measure, point, cut_tie
