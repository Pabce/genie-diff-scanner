"""Empty-support validation of the raw cached-KNO integration API."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.core import Current
from genie_diff_scanner.models import kno_cached_integrals as model

ROOT=Path(__file__).resolve().parents[1]
P=json.loads((ROOT/'audit/full-port-execution-2026-10-31/dis-general/kno-integrals-EM-v1/nominal-12.json').read_text())['request']['parameters']
OPTS=dict(mass=.938272081,nucleon_mass=.938272081,lepton_mass=.00051099895,
          current=Current.EM,hit_pdg=2212,probe_pdg=11)


def test_empty_support_keeps_native_join_and_cache_contract():
    fn=jax.jit(lambda p:model.panel_edges(p,10.,w_bounds=(1.4,1.4),**OPTS))
    edges,valid,opened=fn(P)
    assert bool(valid) and not bool(opened)
    np.testing.assert_array_equal(edges,np.full(edges.shape,1.1))
    for cut in (0.,-1.,np.nan,np.inf,1e-3):
        p={**P,'join':{**P['join'],'Wcut':cut}}
        _,valid,opened=fn(p)
        assert not bool(valid) and not bool(opened)


def test_empty_integral_does_not_mask_invalid_cache(monkeypatch):
    # Isolate the empty-domain dispatch from the already separately qualified
    # DIS density. Cache construction and model validity are the real code.
    monkeypatch.setattr(model.dis_general,'qpm_dxy',lambda *a,**k:jnp.asarray(1.))
    monkeypatch.setattr(model,'_nodes',lambda *a,**k:(jnp.asarray([.2]),jnp.asarray([.4]),jnp.asarray([0.]),jnp.asarray(True)))
    fn=jax.jit(lambda p:model.integral(None,p,10.,w_bounds=(1.4,1.4),**OPTS))
    assert float(fn(P))==0.
    for cut in (0.,-1.,1e-3):
        assert np.isnan(fn({**P,'join':{**P['join'],'Wcut':cut}}))
