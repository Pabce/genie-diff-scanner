import jax
import jax.numpy as jnp

from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import elastic_outgoing, nuclear_elastic, nuclear_general
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre


jax.config.update('jax_enable_x64', True)


def test_outgoing_density_distinguishes_disjoint_angle_support_from_invalid_bounds():
    parameters = dict(zip(
        ('WeinbergAngle', 'EL-Axial-Eta', 'QEL-FA0', 'QEL-Ma', 'QEL-Mv',
         'AnomMagnMoment-P', 'AnomMagnMoment-N'),
        (.5, .12, -1.267, 1., .84, 2.793, -1.913), strict=True))
    profile = nuclear_elastic.Profile(nuclear_general.Target(12,6,True),
        14, 'none', .939565413, 0., .0001, 1.16639e-5, assume_free=True)
    state = nuclear_elastic.State(1.2, .9, 0., 1.2)
    projection = elastic_outgoing.EnergyProjection(.6, .5, 1.1, .22, .17, True, True)
    rule = gauss_legendre(12)

    def evaluate(upper):
        return nuclear_elastic.outgoing_energy_density(parameters,state,profile,projection,
            1.18,rule,lab_transfer_limits=(.001,upper))

    separated, change = jax.jvp(lambda upper: evaluate(upper).value,
        (jnp.asarray(.03),),(jnp.asarray(1.),))
    assert separated == 0 and change == 0
    assert evaluate(.03).value_status == Status.PHYSICAL_ZERO
    assert evaluate(.03).gradient_status == Status.PHYSICAL_ZERO
    assert evaluate(projection.q2_bounds[0]).gradient_status == Status.UNDEFINED_DERIVATIVE
    assert evaluate(.8).value > 0
    for invalid in (0., float('nan'), float('inf')):
        assert evaluate(invalid).value_status == Status.INVALID_INPUT
