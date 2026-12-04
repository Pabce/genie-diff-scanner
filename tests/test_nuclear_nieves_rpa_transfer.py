"""Catch the spurious tangent of an artificial outgoing RPA partition."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import nuclear_general as nuclear
from genie_diff_scanner.models import nuclear_nieves_local_coulomb as chart
from genie_diff_scanner.models import nuclear_qel_com as com
from test_nuclear_nieves_coulomb import fixture

jax.config.update('jax_enable_x64', True)


def test_rpa_interior_outer_partitions_preserve_coulomb_scale_fd():
    meta,_,parameters,_,_=fixture()
    spec=com.Spec(nuclear.Target(12,6,True),14,'UseNuclearModel',True)
    state=com.State(jnp.zeros(3),.02,11.1748631,0.,0.,0.,0.,0.)
    momentum=.2647886751345948
    voltage=-.004414882488574488
    options=dict(initial_mass=meta['masses']['2112'],final_mass=meta['masses']['2212'],
        lepton_mass=meta['masses']['13'],gf=meta['gf'],pion_mass=meta['pion_mass'],
        hbarc=meta['pauli_hbarc'],q2_min=meta['q2_min'])

    def response(scale):
        return chart.moving_response(parameters,state,spec,1.,.8,momentum,voltage*scale,
            .03,(32,32,16),do_rpa=True,split_rpa_outer=True,**options)

    value,tangent=jax.jit(lambda x:jax.jvp(lambda c:response(c).total,(x,),(jnp.ones_like(x),)))(
        jnp.asarray(1.))
    assert response(1.).value_status[0]==Status.OK
    for step in (4e-5,1.4e-5):
        finite=(response(1.+step).total-response(1.-step).total)/(2*step)
        np.testing.assert_allclose(tangent,finite,rtol=2e-7,atol=0.)
    np.testing.assert_allclose(value,response(1.).total,rtol=1e-12,atol=0.)


def test_rpa_scope_rejects_asymmetric_population():
    meta,_,parameters,state,spec=fixture()
    import pytest
    with pytest.raises(ValueError,match='equal species'):
        chart.moving_response(parameters,state,spec,1.,.8,.18,0.,.03,(2,2,2),
            initial_mass=meta['masses']['2112'],final_mass=meta['masses']['2212'],
            lepton_mass=meta['masses']['13'],gf=meta['gf'],pion_mass=meta['pion_mass'],
            hbarc=meta['pauli_hbarc'],q2_min=meta['q2_min'],do_rpa=True)
