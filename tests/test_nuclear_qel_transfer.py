from dataclasses import replace

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.models import nuclear_nieves_transfer as nieves
from genie_diff_scanner.models import nuclear_nieves_total as total
from genie_diff_scanner.models import nuclear_qel_transfer as phase
from genie_diff_scanner.core.contracts import Status


def test_transfer_ring_preserves_the_lab_mass_shell_and_recoil():
    e,el,eb,p = .8,.47,.9,.23
    mi,mf,ml = .939565413,.938272081,.1056583755
    eo = jnp.hypot(mi,p)
    box = phase.transfer_range(el,e,e+eb,p,ml,mf)
    assert box.lower<box.upper
    d = .4*box.lower+.6*box.upper
    for phi in (0.,.29,1.41,2.9):
        probe,lepton,hit = phase.vectors(e,el,d,p,eo,ml,box.recoil_momentum,phi)
        transfer = probe-lepton
        recoil = hit.at[0].set(eb)+transfer
        square = lambda v: v[0]**2 - v[1:]@v[1:]
        np.testing.assert_allclose(probe[1:]-lepton[1:],[0.,0.,d],atol=2e-16)
        np.testing.assert_allclose([square(probe),square(lepton),square(hit),square(recoil)],
                                   [0.,ml**2,mi**2,mf**2],atol=3e-16)
        np.testing.assert_allclose(jnp.linalg.norm(recoil[1:]),box.recoil_momentum,rtol=2e-15)


def test_lindhard_momentum_contact_is_live_and_satisfies_both_finite_mass_faces():
    mi,mf,kf=.939565413,.938272081,.228
    target=lambda x:nieves.zero_energy_recoil_contact(x,mi,mf)
    contact=target(kf)
    d=contact+jnp.sqrt(contact*contact+(mi-mf)*(mi+mf))
    m=(mi+mf)/2
    eps=2*jnp.pi*nieves.provider.NATIVE_SMALL/(m*m)
    np.testing.assert_allclose(jnp.hypot(d,2*m),2*jnp.hypot(m,kf)+2*eps*d,rtol=3e-16)
    ad=jax.grad(target)(kf)
    step=1e-5
    fd=(target(kf+step)-target(kf-step))/(2*step)
    np.testing.assert_allclose(ad,fd,rtol=2e-10)


def test_transfer_rule_requires_the_complete_live_coordinate_rule():
    assert not total.Rule().uses_transfer_ring
    with pytest.raises(ValueError,match='requires two orders'):
        total.Rule(transfer_energy=8)
    with pytest.raises(ValueError,match='split momentum'):
        total.Rule(transfer_energy=8,transfer_momentum=8,transfer_scan=16)
    assert total.Rule(split_momentum=True,transfer_energy=8,
        transfer_momentum=8,transfer_scan=16).uses_transfer_ring


def test_transfer_refinement_checks_the_rule_on_the_selected_cutoff_side():
    coarse=total.Rule(split_momentum=True,transfer_energy=8,
        transfer_momentum=8,transfer_scan=16)
    prediction=total._status(jnp.asarray(1.),True)
    fine=replace(coarse,momentum=2*coarse.momentum)
    assert total.require_transfer_refinement(prediction,coarse,fine,1.,1.).value_status[0]==Status.OK
    assert total.require_transfer_refinement(prediction,coarse,fine,2.,1.).value_status[0]==Status.UNQUALIFIED
    assert total.require_transfer_refinement(prediction,coarse,fine,1.,1.,True).value_status[0]==Status.UNQUALIFIED
    other=replace(coarse,cosine=2*coarse.cosine)
    assert total.require_transfer_refinement(prediction,coarse,other,2.,1.).value_status[0]==Status.OK
    assert total.require_transfer_refinement(prediction,coarse,other,.5,1.).value_status[0]==Status.UNQUALIFIED
