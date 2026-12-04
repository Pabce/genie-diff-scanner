"""Structure-function algebra and consumer contracts without native assets."""
import copy
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import dis_structure as sf
from genie_diff_scanner.models.dis_structure_domain import smooth_for_all_xml
from genie_diff_scanner.core import Current,Target
from test_res_dis import grid

ROOT=Path(__file__).resolve().parents[1]
P=json.loads((ROOT/'audit/full-port-execution-2026-10-31/dis-general/structure-pilot-v2/BY-comparison.json').read_text())['parameters']
C12=Target(1000060120,12,6)


def calculate(p=P,x=.21,q2=1.7,**options):
    opts=dict(target=C12,hit_pdg=2212,probe_pdg=14,current=Current.CC);opts.update(options)
    return sf.structure_functions(grid(),p,x,q2,**opts)


@pytest.mark.parametrize('current,probe',[(Current.CC,14),(Current.CC,-14),(Current.NC,14),(Current.NC,-14),(Current.EM,11)])
def test_quark_channel_sum_equals_inclusive_structure_functions(current,probe):
    choices=((2,False),(2,True),(-2,True),(1,False),(1,True),(-1,True),(3,True),(-3,True),(4,True),(-4,True))
    for hit in (2212,2112):
        whole=calculate(current=current,probe_pdg=probe,hit_pdg=hit)
        pieces=sum(calculate(current=current,probe_pdg=probe,hit_pdg=hit,hit_quark=q) for q in choices)
        np.testing.assert_allclose(pieces,whole,rtol=2e-14,atol=1e-14)
        assert whole[3]==0 and whole[5]==0


def test_native_nc_sign_is_already_in_f3_and_em_has_no_f3():
    nu=calculate(current=Current.NC,probe_pdg=14);anti=calculate(current=Current.NC,probe_pdg=-14)
    np.testing.assert_allclose(nu[jnp.array([0,1,3,4,5])],anti[jnp.array([0,1,3,4,5])],rtol=1e-14)
    np.testing.assert_allclose(nu[2],-anti[2],rtol=1e-14)
    assert calculate(current=Current.EM,probe_pdg=-13)[2]==0


def test_nuclear_and_2016_relations_preserve_the_correct_x():
    free=calculate(assume_free_nucleon=True)
    corrected=calculate()
    np.testing.assert_allclose(corrected,free*sf.nuclear_factor(.21,12),rtol=2e-14)
    np.testing.assert_allclose(calculate(no_nuclear_correction=True),free,rtol=1e-14)
    legacy=calculate();modern=calculate(use2016=True)
    np.testing.assert_allclose(modern[1],legacy[1],rtol=1e-14)
    np.testing.assert_allclose(modern[4],modern[1]/.21,rtol=1e-14)
    xi=sf.scaling_variable(P['structure'],.21,1.7,'BY',sf.Constants())
    np.testing.assert_allclose(legacy[4],legacy[1]/xi,rtol=1e-14)
    assert not np.isclose(float(modern[0]),float(legacy[0]),rtol=1e-3)


def test_charm_and_pdf_consumer_cutoffs_remain_independently_live():
    p=copy.deepcopy(P);p['structure']['PDF-Q2min']=.91;p['pdf']['PDF-Q2min']=.86
    def fn(value,consumer):
        changed={k:dict(v) for k,v in p.items()};changed[consumer]['PDF-Q2min']=value
        return calculate(changed,q2=.2)[0]
    assert abs(jax.grad(lambda v:fn(v,'structure'))(.91))>1e-5
    assert jax.grad(lambda v:fn(v,'pdf'))(.86)==0
    p['structure']['PDF-Q2min']=.86;p['pdf']['PDF-Q2min']=.91
    assert jax.grad(lambda v:fn(v,'structure'))(.86)==0
    assert abs(jax.grad(lambda v:fn(v,'pdf'))(.91))>1e-5
    # Explicit high-Q² points have an open slow-rescaled charm contribution.
    enabled=calculate(x=.063,q2=11.);disabled=calculate(x=.063,q2=11.,charm_off=True)
    assert np.max(np.abs(np.asarray(enabled-disabled)))>1e-3
    assert sf.pdf_values(grid(),p['pdf'],.2,2.,'BYPDF')[-1]==0  # GRV gluon is not charm


def test_malformed_inputs_and_unavailable_selectors_do_not_become_zeros():
    for x,q in [(-.1,1.),(.2,0.),(.2,jnp.nan)]:assert jnp.isnan(calculate(x=x,q2=q)).all()
    for options in [dict(pdf_model='LHAPDF'),dict(model='invented')]:
        with pytest.raises(NotImplementedError):calculate(**options)
    for options in [dict(probe_pdg=11),dict(hit_quark=(2,1)),dict(include_r=1)]:
        with pytest.raises(ValueError):calculate(**options)
    p=copy.deepcopy(P);p['structure']['invented']=1.
    with pytest.raises(ValueError):calculate(p)


def test_full_coordinate_guard_preserves_native_pdf_floor_and_equal_consumer_cutoffs():
    options=dict(target=C12,hit_pdg=2212,probe_pdg=14,current=Current.CC)
    assert not smooth_for_all_xml(grid(),P,.21,.2,**options)  # exact native .8 floor
    p=copy.deepcopy(P);p['structure']['PDF-Q2min']=.91;p['pdf']['PDF-Q2min']=.86
    assert smooth_for_all_xml(grid(),p,.21,.2,**options)
    p['pdf']['PDF-Q2min']=.91
    assert not smooth_for_all_xml(grid(),p,.21,.2,**options)


def test_disabled_charm_never_evaluates_singular_unused_pdf():
    p=copy.deepcopy(P)
    uv,dv,*_=sf.grv98(grid(),.5,2.)
    p['pdf'].update({'BY-X0':float(-(uv+dv)/uv),'BY-X1':0.,'BY-X2':0.})
    fn=lambda p,x:calculate(p,x=x,q2=2.,charm_off=True)
    eager=fn(p,.21)
    assert np.isfinite(eager).all()
    np.testing.assert_allclose(jax.jit(fn)(p,.21),eager,rtol=3e-14)
    batch=jax.jit(jax.vmap(fn,in_axes=(None,0)))
    xs=jnp.asarray([.21,.23])
    assert np.isfinite(batch(p,xs)).all()
    for mode in (jax.jacfwd,jax.jacrev):
        derivative=mode(lambda par:batch(par,xs))(p)
        assert all(np.isfinite(v).all() for v in jax.tree_util.tree_leaves(derivative))
