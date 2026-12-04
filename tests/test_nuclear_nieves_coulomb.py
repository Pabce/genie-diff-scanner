import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_nieves_coulomb as model,nuclear_nieves_medium as medium,nuclear_nieves as plain,nuclear_qel_com as com,nuclear_general as nuclear,free_weak,nuclear_coulomb
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
from genie_diff_scanner.core.contracts import Status


def fixture(mode='UseNuclearModel'):
    p=Path(__file__).resolve().parents[1]/'audit/full-port-execution-2026-10-31/nuclear-nieves/medium-pilot-v2/pauli-1.jsonl'
    meta,*rows=map(json.loads,p.read_text().splitlines())
    row=next(r for r in rows if r['binding_mode']==mode and r['value']>0 and r['energy']==8 and r['probe']==14 and r['a']==40)
    pars={k:float(v['value']) for group in ('registry','elastic_registry','axial_registry') for k,v in meta[group].items() if k in free_weak.cc_parameter_keys()}
    state=com.State(*(jnp.asarray(row[k]) for k in ('momentum','removal_input','nucleus_mass','remnant_mass','isobar_mass','kf_initial','kf_final','pauli_kf')))
    spec=com.Spec(nuclear.Target(row['a'],row['z'],row['probe']>0),row['probe'],mode,True)
    return meta,row,pars,state,spec


def test_zero_potential_recovers_both_sealed_profiles():
    for mode in ('UseNuclearModel','OnShell'):
        meta,r,p,state,spec=fixture(mode);args=(p,state,spec,r['energy'],r['cosine'],r['phi'])
        for rpa in (False,True):
            value=model.differential_at_potential(*args,potential=0.,radius=r['radius'],hbarc=meta['pauli_hbarc'],do_rpa=rpa)
            expected=medium.differential(*args,radius=r['radius'],hbarc=meta['pauli_hbarc']) if rpa else plain.differential(*args,lindhard_kf_initial=r['lindhard_kf_initial'],lindhard_kf_final=r['lindhard_kf_final'])
            np.testing.assert_allclose(value.values,expected.values,rtol=3e-13)
            assert value.gradient_status[0]==Status.UNQUALIFIED and np.isnan(value.errors[0])


def test_on_shell_still_has_live_coulomb_and_shift():
    _,r,p,state,spec=fixture('OnShell')
    def fn(v):return model.differential_at_potential(p,state,spec,r['energy'],r['cosine'],r['phi'],potential=v[0],relative_q_shift=v[1],radius=jnp.nan).values[0]
    jac=jax.jit(jax.jacfwd(fn))(jnp.array([-.01,.05]))
    assert np.isfinite(jac).all() and np.all(np.asarray(jac)!=0)
    assert fn(jnp.array([-.01,.05]))!=fn(jnp.zeros(2))


def test_invalid_and_coulomb_threshold_zero_are_distinct():
    _,r,p,state,spec=fixture()
    for v,shift in ((jnp.nan,0.),(0.,jnp.inf)):
        pred=model.differential_at_potential(p,state,spec,.0001,.6,.9,potential=v,relative_q_shift=shift,radius=1.3)
        assert pred.value_status[0]==Status.INVALID_INPUT and np.isnan(pred.values[0])
    def fn(v):return model.differential_at_potential(p,state,spec,r['energy'],r['cosine'],r['phi'],potential=v,radius=1.3)
    pred=fn(100.);assert pred.value_status[0]==Status.PHYSICAL_ZERO and pred.values[0]==0.
    assert jax.grad(lambda v:fn(v).values[0])(100.)==0.


def test_wrapper_shift_selection_and_clamp_status():
    meta,r,p,state,spec=fixture();rule=gauss_legendre(64);cp=nuclear_coulomb.Parameters(hbarc=meta['pauli_hbarc']);radius=nuclear_coulomb.maximum_radius(cp,spec.target)
    qpars={'QvalueShiftDefault':-.2,'QvalueShift@Pdg=1000180400':.05}
    args=(p,state,spec,r['energy'],r['cosine'],r['phi'])
    pred=model.differential(*args,radius=radius,coulomb_parameters=cp,rule=rule,qvalue_parameters=qpars)
    vc=nuclear_coulomb.potential(cp,spec.target,radius,rule).values[0]
    expected=model.differential_at_potential(*args,potential=vc,radius=radius,relative_q_shift=.05,hbarc=cp.hbarc)
    np.testing.assert_array_equal(pred.values,expected.values)
    assert pred.gradient_status[0]==Status.UNDEFINED_DERIVATIVE
