import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import res_mk as mk
ROOT=Path(__file__).resolve().parents[1]
FIX=ROOT/'audit/full-port-execution-2026-10-31/weak-res/mk-angular-xml-v1/native-fixture.json'
DATA=json.loads(FIX.read_text());CONSTANTS=mk.Constants(**DATA['constants']);BR=DATA['branching']


def test_native_all_channels_and_massive_angular_values():
    for row,native in zip(DATA['rows'],DATA['native'][1:]):
        channel,probe,e,w,q,cosine,phi,dim=row;cur,_=mk.channel_info(channel,probe)
        result=mk.density(DATA['parameters'][cur],e,w,q,cosine,channel=channel,probe=probe,branching=BR,constants=CONSTANTS,phi=phi if dim==4 else None)
        np.testing.assert_allclose(result,native['value'],rtol=2e-11,atol=1e-27)


def test_all_xml_columns_have_independent_native_angular_integral_receipts():
    result=json.loads((FIX.parent/'xml/summary.json').read_text());keys=set(mk.parameter_keys('CC'))|set(mk.parameter_keys('NC'))
    assert result['state']=='passed' and set(result['xml_keys'])==keys
    assert len(result['checks'])==2*len(keys)==58
    assert result['pion_integral_cases']==4


def test_complex_interference_jvp_vjp_and_native_jacobian():
    fixture=json.loads((FIX.parent/'xml/fixtures.json').read_text());keys=fixture['keys'];p={**DATA['parameters']['CC'],**DATA['parameters']['NC']};x=jnp.array([p[k] for k in keys])
    def fn(v):
        pars={key:v[keys.index(key)] for key in mk.parameter_keys('CC')}
        return mk.density(pars,5.,1.2,.1,-.7,channel=1,probe=14,branching=BR,constants=CONSTANTS,phi=.4)
    direction=jnp.linspace(.001,.002,len(keys));_,jvp=jax.jvp(fn,(x,),(direction,));_,vjp=jax.vjp(fn,x);reverse=vjp(jnp.asarray(1.))[0]
    np.testing.assert_allclose(jvp,jnp.dot(reverse,direction),rtol=2e-11,atol=1e-27)
    np.testing.assert_allclose(reverse,fixture['jacobian'][0],rtol=3e-10,atol=1e-25)


def test_massive_cm_momentum_exact_zero_matches_native_formula():
    c=CONSTANTS._replace(proton_mass=1.,neutron_mass=1.,pion_mass=.1)
    # sqrt(s)=2 and E_final_CM=.25 exactly; native Pf_CM=0.
    low,high=mk.bounds(1.5,1.75,final_mass=.25,constants=c)[2:]
    np.testing.assert_array_equal([low,high],[.3125,.3125])


def test_invalid_parameters_cannot_become_below_threshold_zeros():
    p=DATA['parameters']['CC'];kwargs=dict(channel=2,probe=16,branching=BR,constants=CONSTANTS)
    for key,value in [('QEL-Ma',0.),('EL-Mv',0.),('FermiConstant',jnp.nan),('RES-Omega',0.)]:
        assert jnp.isnan(mk.density({**p,key:value},.1,1.3,.2,0.,**kwargs))
    assert mk.density(p,.1,1.3,.2,0.,**kwargs)==0
    assert jax.grad(lambda e:mk.density(p,e,1.3,.2,0.,**kwargs))(.1)==0
    with pytest.raises(ValueError):mk.density(p,5.,1.3,.2,0.,channel=1,probe=-14,branching=BR)


def test_massless_moving_coordinates_have_native_finite_derivatives():
    evidence=json.loads((FIX.parent.parent/'mk-massless-current-v1/summary.json').read_text())
    for case in evidence['coordinate_checks']:
        def fn(x):return mk.density(DATA['parameters']['NC'],*x,.2,channel=case['channel'],probe=case['probe'],branching=BR,constants=CONSTANTS,phi=.7)
        derivative=np.asarray(jax.jit(jax.jacfwd(fn))(jnp.array(case['point'])))
        assert np.all(np.isfinite(derivative))
        np.testing.assert_allclose(derivative,case['gradient'],rtol=2e-11,atol=1e-25)
        for check in case['finite_differences']:
            assert abs(derivative[check['coordinate']]-check['native_fd'])/abs(case['value'])<1e-6
