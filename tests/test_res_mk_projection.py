import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import res_mk as mk,res_mk_projection as projection
ROOT=Path(__file__).resolve().parents[1]
DATA=json.loads((ROOT/'audit/full-port-execution-2026-10-31/weak-res/mk-angular-xml-v1/native-fixture.json').read_text())
C=mk.Constants(**DATA['constants']);BR=DATA['branching']


def test_native_isobar_boost_and_mean_mass_inverse_jacobian():
    evidence=json.loads((ROOT/'audit/full-port-execution-2026-10-31/weak-res/mk-projection-v1/summary.json').read_text())
    for case in evidence['cases']:
        cur,_=mk.channel_info(case['channel'],case['probe']);mf=mk.LEPTON_MASSES[abs(case['probe'])] if cur=='CC' else 0.
        args=dict(final_mass=mf,constants=C)
        w,q,jac=projection.to_wq2(case['energy'],case['eprime'],case['cosine'],**args)
        np.testing.assert_allclose([w,q],[case['w'],case['q2']],rtol=2e-11,atol=1e-13)
        np.testing.assert_allclose(jac,case['native_inverse_jacobian_fd'],rtol=3e-7)
        derivative=jax.jacfwd(lambda x:jnp.array(projection.to_wq2(case['energy'],*x,**args)[:2]))(jnp.array([case['eprime'],case['cosine']]))
        np.testing.assert_allclose(jnp.abs(jnp.linalg.det(derivative)),jac,rtol=2e-12)


def test_projected_nc_density_matches_native_pion_integral():
    evidence=json.loads((ROOT/'audit/full-port-execution-2026-10-31/weak-res/mk-projection-v1/summary.json').read_text());case=evidence['cases'][1]
    result=jax.jit(lambda:projection.density(DATA['parameters']['NC'],case['energy'],case['eprime'],case['cosine'],channel=4,probe=14,constants=C,branching=BR))()
    np.testing.assert_allclose(result,case['native'],rtol=2e-9,atol=1e-26)


def test_projection_noninvertible_and_malformed_geometry_are_nan():
    mf=mk.LEPTON_MASSES[14]
    assert all(jnp.isnan(x) for x in projection.to_wq2(5.,mf,.9,final_mass=mf,constants=C))
    assert all(jnp.isnan(x) for x in projection.to_wq2(jnp.inf,1.,.9,final_mass=mf,constants=C))
    assert all(jnp.isnan(x) for x in projection.to_wq2(5.,1.,1.1,final_mass=mf,constants=C))
