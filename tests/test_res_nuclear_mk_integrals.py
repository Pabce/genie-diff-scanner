"""Independent stationary MK geometry tests; no native integral acceptance."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import res_mk as mk,res_nuclear as n,res_nuclear_mk_integrals as integral

F=Path(__file__).resolve().parents[1]/'audit/full-port-execution-2026-10-31/weak-res/mk-angular-xml-v1/native-fixture.json'
D=json.loads(F.read_text());C=mk.Constants(**D['constants']);BR=tuple(D['branching'])


def test_native_nc_and_unblocked_four_dimensional_measure_are_distinct():
    with pytest.raises(NotImplementedError,match='NC'):
        integral.native_total(D['parameters']['NC'],2.,channel=4,probe=14)
    with pytest.raises(ValueError):
        integral.supported_integral(D['parameters']['NC'],2.,spec=n.NuclearSpec('MK',12,6,2212,'WQ2ctpphi'),
                                    channel=4,probe=14,branching=BR,constants=C)


def test_constant_density_measure_and_live_partition_cancellation(monkeypatch):
    monkeypatch.setattr(mk,'density',lambda *args,**kw:jnp.asarray(1.))
    monkeypatch.setattr(mk,'raw',lambda p,e,w,q,ct,**kw:jnp.ones_like(q+ct))
    monkeypatch.setattr(n,'multiplier',lambda w,q,**kw:n.PauliResult(jnp.ones_like(q)*6,jnp.asarray(True),jnp.asarray(True)))
    spec=n.NuclearSpec('MK',12,6,2212,'WQ2ctp');lower,upper=1.1,1.3;mass=(C.proton_mass+C.neutron_mass)/2
    def fn(energy,kf):
        return integral.supported_integral(D['parameters']['NC'],energy,spec=spec,channel=4,probe=14,
            branching=BR,constants=C,table={1000060120:jnp.array([kf,kf])},
            w_lower=lower,w_upper=upper,w_order=24,q_order=4,pion_order=4).value
    def exact(energy):
        s=mass*mass+2*mass*energy
        return 12*(s-mass*mass)/s*(s*(upper-lower)-(upper**3-lower**3)/3)
    compiled=jax.jit(fn)
    for kf in (.1,.228,.4):
        value,gradient=jax.value_and_grad(compiled,argnums=(0,1))(2.,kf)
        np.testing.assert_allclose(value,exact(2.),rtol=2e-12)
        np.testing.assert_allclose(gradient[0],jax.grad(exact)(2.),rtol=2e-12)
        np.testing.assert_allclose(gradient[1],0.,atol=2e-12)
