"""Nuclear projected measure and status composition, independent synthetic child."""
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import bosted_christy_nuclear_projection as m
from genie_diff_scanner.models.bosted_christy_xsec import Result


def test_physical_mass_jacobian_no_extra_target_count(monkeypatch):
    captured={}
    def density(p,e,w,q,**kw):
        captured.update(w=w,q=q,kw=kw);return Result(3.,Status.OK,Status.UNQUALIFIED,np.nan)
    monkeypatch.setattr(m.point,'density',density)
    e,ep,c,mass,mi,ml=4.,2.3,.8,.94,.11,.16
    result=m.outgoing_density({},e,ep,c,mass_number=40,charge=18,probe=-11,use_mec=True,constants=None,tables=None,mass=mass,incident_mass=mi,final_mass=ml)
    pi=np.sqrt(e*e-mi*mi);pf=np.sqrt(ep*ep-ml*ml);q=2*(e*ep-pi*pf*c)-mi*mi-ml*ml;w=np.sqrt(mass*mass+2*mass*(e-ep)-q)
    np.testing.assert_allclose([captured['w'],captured['q']],[w,q],rtol=2e-15)
    np.testing.assert_allclose(result.value,3*2*mass*pi*pf/w,rtol=2e-15)
    assert captured['kw']['mass_number']==40 and captured['kw']['charge']==18


def test_projection_preserves_unqualified_child_and_invalid_input(monkeypatch):
    monkeypatch.setattr(m.point,'density',lambda *a,**kw:Result(3.,Status.UNQUALIFIED,Status.UNQUALIFIED,np.nan))
    kw=dict(mass_number=12,charge=6,probe=11,use_mec=True,constants=None,tables=None,mass=.94,incident_mass=.0005,final_mass=.0005)
    assert m.outgoing_density({},4.,2.3,.8,**kw).value_status==Status.UNQUALIFIED
    bad=m.outgoing_density({},np.inf,2.3,.8,**kw);assert bad.value_status==Status.INVALID_INPUT and np.isnan(bad.value)
    empty=m.outgoing_density({},4.,9.,-.8,**kw);assert empty.value==0 and empty.value_status==Status.PHYSICAL_ZERO
