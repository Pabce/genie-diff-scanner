import json
from pathlib import Path

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.core.contracts import Target
from genie_diff_scanner.models.anomaly_gamma import total

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT/'audit/full-port-execution-2026-10-31/anomaly-gamma/qualification-v2/fixtures.json').read_text())
META = DATA['meta']
KW = dict(cm2_in_gev_minus2=META['cm2_in_gev_minus2'], mean_nucleon_mass=META['mean_nucleon_mass'])
P = {'AMNuGamma-Gw': 20.}
C12 = Target(1000060120, 12, 6)


def test_native_total_species_probes_and_cutoff():
    groups = {}
    for row, value in zip(DATA['rows'], DATA['native']):
        pdg, hit, probe, energy, assume = row
        groups.setdefault((pdg, hit, probe, assume), []).append((energy, value))
    for (pdg, hit, probe, assume), rows in groups.items():
        target = Target(pdg, (pdg//10)%1000, (pdg//10000)%1000)
        fn = jax.jit(lambda e: total(P, e, target=target, hit_pdg=hit, probe_pdg=probe,
                                   assume_free_nucleon=bool(assume), **KW))
        np.testing.assert_allclose(fn(jnp.array([r[0] for r in rows])), [r[1] for r in rows], rtol=8e-14, atol=1e-40)


def test_xml_operators_and_species_addition():
    def fn(v):
        p = {'AMNuGamma-Gw':v[0]}
        return total(p, jnp.array([.03,.2]), target=C12, hit_pdg=2212, probe_pdg=14, **KW)
    v=jnp.array([20.]); direction=jnp.array([.31]); cotangent=jnp.array([1.,-2.])
    value,jvp=jax.jvp(fn,(v,),(direction,)); _,pull=jax.vjp(fn,v)
    np.testing.assert_allclose(jnp.vdot(jvp,cotangent), jnp.vdot(direction,pull(cotangent)[0]), rtol=1e-14)
    np.testing.assert_allclose(jax.jacfwd(fn)(v)[:,0], value*4/20, rtol=1e-14)
    free=total(P,.2,target=C12,hit_pdg=2212,probe_pdg=14,assume_free_nucleon=True,**KW)
    proton=total(P,.2,target=C12,hit_pdg=2212,probe_pdg=14,**KW)
    neutron=total(P,.2,target=C12,hit_pdg=2112,probe_pdg=-16,**KW)
    np.testing.assert_allclose(proton+neutron,12*free,rtol=1e-14)


def test_cutoff_zeros_have_finite_derivatives_and_invalid_inputs_differ():
    fn=lambda e,g:total({'AMNuGamma-Gw':g},e,target=C12,hit_pdg=2212,probe_pdg=12,**KW)
    for e in (0., .5, 1e300):
        assert fn(e,20.)==0
        assert jax.grad(fn,0)(e,20.)==0
        assert jax.grad(fn,1)(e,20.)==0
    cutoff=KW['mean_nucleon_mass']/2
    assert fn(cutoff,20.)>0 and fn(np.nextafter(cutoff,np.inf),20.)==0
    assert fn(.2,0.)==0 and jax.grad(fn,1)(.2,0.)==0
    np.testing.assert_allclose(fn(.2,-20.),fn(.2,20.),rtol=1e-15)
    for e in (-.1,jnp.nan,jnp.inf): assert jnp.isnan(fn(e,20.))
    assert jnp.isnan(fn(.2,jnp.nan))


@pytest.mark.parametrize('change',[
    {'probe_pdg':11}, {'hit_pdg':11}, {'assume_free_nucleon':1},
    {'cm2_in_gev_minus2':None}, {'target':Target(11,0,0,'electron')},
])
def test_unsupported_contracts_fail_before_tracing(change):
    kw=dict(target=C12,hit_pdg=2212,probe_pdg=12,**KW);kw.update(change)
    with pytest.raises(ValueError): total(P,.2,**kw)
    with pytest.raises(ValueError): total({**P,'invented':1.},.2,target=C12,hit_pdg=2212,probe_pdg=12,**KW)
