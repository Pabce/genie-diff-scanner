import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import res_weak as rs

BASE=Path(__file__).resolve().parents[1]/'audit/full-port-execution-2026-10-31/weak-res'
PILOT=json.loads((BASE/'rs-qualified-v1/pilot-values.json').read_text())
C=rs.Constants(**PILOT['constants']);COUNTS=tuple(PILOT['counts']);P=PILOT['parameters'];TABLES=PILOT['tau_tables']


@pytest.mark.parametrize('current',('CC','NC'))
def test_native_all_resonance_points_and_exact_bw_normalizations(current):
    for row,reference in zip(PILOT['rows'],PILOT['native']):
        r,cc,hit,probe,e,w,q,_=row
        if cc!=int(current=='NC'):continue
        actual=rs.density(P[current],e,w,q,current=current,probe=probe,hit=hit,resonance=r,counts=COUNTS,constants=C,tau_table=TABLES.get(str(probe)))
        np.testing.assert_allclose(actual,reference,rtol=3e-11,atol=1e-28)
    norms=[rs.normalization(P[current],C,r,COUNTS[r]) for r in range(18)]
    np.testing.assert_allclose(norms,[r['norm'] for r in PILOT['meta']['resonances']],rtol=3e-13)


def test_native_totals_and_all_xml_derivative_receipts():
    d=json.loads((BASE/'rs-qualified-v1/qualification-fixtures.json').read_text())
    for row,reference in zip(d['rows'],d['native']):
        r,cc,hit,probe,e,w,q,total=row
        if not total:continue
        current='NC' if cc else 'CC'
        actual=rs.integral(P[current],e,current=current,probe=probe,hit=hit,resonance=r,counts=COUNTS,constants=C,tau_table=TABLES.get(str(probe)),w_order=48,q_order=48)
        np.testing.assert_allclose(actual,reference,rtol=2e-7,atol=1e-27)
    summary=json.loads((BASE/'rs-qualified-v1/summary.json').read_text())
    assert summary['state']=='passed' and not summary['full_P14_complete']
    keys=set(rs.parameter_keys('CC'))|set(rs.parameter_keys('NC'))
    assert set(summary['xml_parameter_keys'])==keys and len(summary['xml_checks'])==2*len(keys)


def test_threshold_open_zero_domain_invalid_inputs_and_missing_tau_assets():
    args=dict(current='CC',probe=16,hit=2112,resonance=0,counts=COUNTS,constants=C,tau_table=TABLES['16'])
    fn=lambda e:rs.integral(P['CC'],e,**args)
    for e in (.1,.5,2.):
        assert fn(e)==0 and jax.grad(fn)(e)==0
    for e in (0.,-.1,jnp.nan,jnp.inf):assert jnp.isnan(fn(e))
    assert jnp.isnan(rs.integral({**P['CC'],'RES-Ma':0.},.1,**args))
    bad_table=(TABLES['16'][0],[jnp.nan,*TABLES['16'][1][1:]])
    assert jnp.isnan(rs.integral(P['CC'],.1,**{**args,'tau_table':bad_table}))
    assert jnp.isnan(rs.integral(P['CC'],5.,w_lower=1.5,w_upper=1.1,**args))
    with pytest.raises(ValueError):rs.integral(P['CC'],5.,**{**args,'tau_table':None})
    with pytest.raises(ValueError):rs.density(P['CC'],5.,1.2,.2,**{**args,'hit':1000060120})


def test_discrete_native_normalization_counts_are_not_silently_stale():
    p={**P['CC'],'MaxNWidthForN0Res':P['CC']['MaxNWidthForN0Res']+1.}
    assert jnp.isnan(rs.normalization(p,C,0,COUNTS[0]))
    counts=rs.normalization_counts(p,C);assert counts[0]!=COUNTS[0]
    assert jnp.isfinite(rs.normalization(p,C,0,counts[0]))


def test_tau_zero_neighbor_rule_and_native_last_knot_jump():
    table=TABLES['16'];np.testing.assert_allclose(rs.tau_reduction(3.5,table),.807*.5,rtol=0,atol=1e-15)
    assert rs.tau_reduction(2.5,table)==0
    assert rs.tau_reduction(table[0][-1],table)==1
    assert rs.tau_reduction(table[0][-1]-.001,table)<1


def test_live_w_bound_bin_additivity_and_total_jvp_vjp():
    args=dict(current='CC',probe=14,hit=2112,resonance=0,counts=COUNTS,constants=C,w_order=48,q_order=48)
    total=rs.integral(P['CC'],5.,**args)
    parts=rs.integral(P['CC'],5.,w_upper=1.35,**args)+rs.integral(P['CC'],5.,w_lower=1.35,**args)
    np.testing.assert_allclose(total,parts,rtol=2e-8)
    fn=lambda upper:rs.integral(P['CC'],5.,w_upper=upper,**args)
    step=1e-5;derivative=jax.grad(fn)(1.35)
    np.testing.assert_allclose(derivative,(fn(1.35+step)-fn(1.35-step))/(2*step),rtol=2e-7)
    keys=rs.parameter_keys('CC');x=jnp.array([P['CC'][k] for k in keys]);direction=jnp.linspace(.001,.01,len(keys))
    fn=lambda vector:rs.integral(dict(zip(keys,vector)),5.,**args)
    _,jvp=jax.jvp(fn,(x,),(direction,));_,pull=jax.vjp(fn,x)
    np.testing.assert_allclose(jvp,jnp.dot(direction,pull(jnp.array(1.))[0]),rtol=2e-12,atol=1e-27)


def test_tau_exact_interior_knots_use_native_previous_interval():
    # Native zero-neighbor interpolation is asymmetric, so interval choice
    # changes values for a nonzero-to-zero pair, not just a knot derivative.
    table=([0.,1.,2.,3.,4.],[0.,1.,0.,2.,2.])
    np.testing.assert_allclose([rs.tau_reduction(e,table) for e in (.5,1.,1.5,2.,2.5,3.)],[.5,1.,.5,1.,1.,2.])
    assert jax.grad(lambda e:rs.tau_reduction(e,TABLES['16']))(4.)==.807


def test_zero_oscillator_parameter_is_invalid_without_python_exception():
    bad={**P['CC'],'RES-Omega':0.}
    args=dict(current='CC',probe=14,hit=2112,resonance=0,counts=COUNTS,constants=C)
    point=lambda:rs.density(bad,5.,1.3,.2,**args)
    total=lambda:rs.integral(bad,5.,**args)
    for fn in (point,total):assert jnp.isnan(fn()) and jnp.isnan(jax.jit(fn)())
