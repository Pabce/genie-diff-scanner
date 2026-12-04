import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from genie_diff_scanner.models import high_energy_born as born,high_energy_lepton as model
from genie_diff_scanner.core.contracts import Target,Status

C=born.Constants(1.16639e-5,80.385,91.1876,2.07002,2.48009)
MI=.0005109989461
P={'Xsec-Wmin':2.}
CH=model.Channel('GLRES',-12,'CC',11)
OPTIONS=dict(constants=C,electron_mass=MI,outgoing_mass=MI,target=Target(1000060120,12,6))


def test_electron_count_and_free_electron_contract():
    free=model.prediction(P,CH,6.32e6,-.8,.2,assume_free_electron=True,**OPTIONS)
    carbon=jax.jit(lambda:model.prediction(P,CH,6.32e6,-.8,.2,**OPTIONS))()
    assert free.values[0]>0
    np.testing.assert_allclose(carbon.values,6*free.values,rtol=3e-14)


def test_invalid_radiative_input_is_not_hidden_by_below_threshold_zero():
    channel=model.Channel('GLRES',-12,'CC',13)
    options=dict(OPTIONS,outgoing_mass=.1056583745)
    for e,n2 in ((float('nan'),.4),(1.,-.1)):
        r=model.prediction(P,channel,e,0.,n2,**options)
        assert r.value_status[0]==Status.INVALID_INPUT and np.isnan(r.values[0])


def test_declared_radiative_endpoints_are_explicitly_unsupported():
    for n2 in (0.,1.):
        r=model.prediction(P,CH,6.32e6,-.8,n2,**OPTIONS)
        assert r.value_status[0]==Status.UNSUPPORTED and np.isnan(r.values[0])


def test_native_positive_t_veto_is_a_physical_zero():
    r=model.prediction(P,model.Channel('GLRES',-12,'CC',13),1.,0.,.4,
                       **dict(OPTIONS,outgoing_mass=.1056583745))
    assert r.values[0]==0 and r.value_status[0]==Status.PHYSICAL_ZERO
