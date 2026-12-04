import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import pytest
from genie_diff_scanner.models import res_mk as mk,res_mk_integrals as integral
F=Path(__file__).resolve().parents[1]/'audit/full-port-execution-2026-10-31/weak-res/mk-angular-xml-v1/native-fixture.json'
D=json.loads(F.read_text());C=mk.Constants(**D['constants']);BR=D['branching']


def test_literal_native_nc_total_is_explicitly_unsupported():
    with pytest.raises(NotImplementedError,match='sqrt'):
        integral.native_total(D['parameters']['NC'],.01,channel=4,probe=14,branching=BR,constants=C)


def test_open_below_threshold_cc_total_has_zero_energy_derivative():
    # Support/validity is resonance-independent. One explicit resonance keeps
    # this guard test bounded; full18-resonance rules have native campaign tests.
    kwargs=dict(channel=2,probe=16,branching=BR,constants=C,resonances=(0,),w_order=2,q_order=2,pion_order=2)
    fn=jax.jit(lambda e:integral.native_total(D['parameters']['CC'],e,**kwargs))
    assert fn(.1)==0 and jax.grad(fn)(.1)==0
    cube=jax.jit(lambda e:integral.unit_cube_density(D['parameters']['CC'],e,jnp.array([.2,.3,.4]),**{k:v for k,v in kwargs.items() if not k.endswith('_order')}))
    assert cube(.1)==0 and jax.grad(cube)(.1)==0
    bad={**D['parameters']['CC'],'QEL-Ma':0.}
    assert jnp.isnan(integral.native_total(bad,.1,**kwargs))
