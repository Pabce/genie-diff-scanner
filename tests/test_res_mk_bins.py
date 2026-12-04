import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import res_mk as mk,res_mk_bins as bins

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'audit/full-port-execution-2026-10-31/weak-res'
DATA=json.loads((BASE/'mk-angular-xml-v1/native-fixture.json').read_text())
C=mk.Constants(**DATA['constants']);BR=DATA['branching']


def test_bin_value_matches_native_massive_and_massless_profiles():
    records=json.loads((BASE/'mk-bins-pilot-v1/progress.json').read_text())['rules']['4']
    for record in records:
        case=record['case'];current,_=mk.channel_info(case['channel'],case['probe'])
        p={**DATA['parameters'][current],'MK-WMax':1.55}
        fn=jax.jit(lambda:bins.integral(p,case['energy'],*case['bin'],channel=case['channel'],probe=case['probe'],branching=BR,constants=C,energy_order=4,cosine_order=4,pion_order=4))
        result=fn();assert result.topology_regular
        np.testing.assert_allclose(result.value,record['native'],rtol=2e-11,atol=1e-27)


def test_empty_bin_zero_derivative_and_malformed_input_are_distinct():
    p=DATA['parameters']['CC']
    kwargs=dict(channel=2,probe=16,branching=BR,constants=C,resonances=(0,),energy_order=2,cosine_order=2,pion_order=2)
    def fn(e,lower,ma):
        return bins.integral({**p,'QEL-Ma':ma},e,lower,.5,-1.,1.,**kwargs).value
    run=jax.jit(lambda e,lo,ma:jax.jvp(lambda ee:fn(ee,lo,ma),(e,),(jnp.asarray(1.),)))
    value,derivative=run(jnp.asarray(.1),jnp.asarray(0.),jnp.asarray(p['QEL-Ma']))
    assert value==0 and derivative==0
    for e,lo,ma in ((jnp.inf,0.,p['QEL-Ma']),(.1,jnp.nan,p['QEL-Ma']),(.1,0.,0.)):
        assert jnp.isnan(run(jnp.asarray(e),jnp.asarray(lo),jnp.asarray(ma))[0])
    with pytest.raises(ValueError,match='integers'):
        bins.integral(p,5.,2.,3.,.9,1.,**{**kwargs,'energy_order':True})
