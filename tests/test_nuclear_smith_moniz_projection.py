from pathlib import Path
import json
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.core.contracts import Prediction,Status
from genie_diff_scanner.models import nuclear_smith_moniz as smith,nuclear_smith_moniz_projection as projection
from genie_diff_scanner.models.nuclear_general import Target
ROOT=Path(__file__).resolve().parents[1]


def fixtures():
    rows=[json.loads(s) for s in (ROOT/'audit/full-port-execution-2026-10-31/nuclear-smith-moniz/pilot-v2/nominal.jsonl').read_text().splitlines()]
    for row in rows[1:]:
        medium=smith.Medium(*(row[k] for k in ('initial_mass','final_mass','target_mass','lepton_mass','resolved_fermi_momentum','resolved_binding_energy')))
        yield row,medium


def test_moving_bounds_match_public_native_utility():
    for row,medium in fixtures():
        r=projection.momentum_bounds(medium,row['q2'],row['nu'])
        assert r.valid
        np.testing.assert_allclose([r.low,r.high],row['momentum_bounds'],rtol=5e-11,atol=2e-13)


def test_lightlike_transfer_and_singular_native_interval():
    medium=smith.Medium(.939565413,.938272081,3.7500865,.0005109989461,.055,-.001630013511556844)
    q2=jnp.array([0.,2.6569440478578738e-6])
    nu=jnp.array([-.08,0.])
    bounds=jax.jit(lambda q,v:projection.momentum_bounds(medium,q,v))(q2,nu)
    np.testing.assert_array_equal(bounds.valid,[True,False])
    np.testing.assert_allclose([bounds.low[0],bounds.high[0]],2.1567240971842137,rtol=1e-13)
    assert np.isnan(bounds.low[1]) and np.isnan(bounds.high[1])


def test_constant_integrand_measure_and_live_endpoint_derivative(monkeypatch):
    def constant(parameters,medium,spec,e,q,v,p,**kw):
        return Prediction(jnp.ones((1,)+p.shape),jnp.zeros((1,)+p.shape,dtype=int),jnp.zeros((1,)+p.shape,dtype=int),jnp.full((1,)+p.shape,jnp.nan))
    monkeypatch.setattr(smith,'density',constant)
    row,medium=next(fixtures());spec=smith.Spec(Target(12,6,True),12)
    def value(binding):return projection.density({'QEL-CC-XSecScale':1.3},medium._replace(binding_energy=binding),spec,8.,.5,.3,order=8).total
    actual,derivative=jax.jit(jax.value_and_grad(value))(medium.binding_energy)
    bounds=projection.momentum_bounds(medium,.5,.3)
    # The lower endpoint subtracts two nearly equal mass squares. Eager
    # versus fused JIT arithmetic has the same independently native-checked
    # 2e-13 endpoint allowance, propagated through species and scale.
    np.testing.assert_allclose(actual,6*1.3*(bounds.high-bounds.low),rtol=2e-14,atol=6*1.3*2e-13)
    for step in (1e-5,3e-6):
        fd=(float(value(medium.binding_energy+step))-float(value(medium.binding_energy-step)))/(2*step)
        np.testing.assert_allclose(derivative,fd,rtol=2e-6,atol=2e-8)


def test_invalid_child_is_not_hidden_by_zero_width(monkeypatch):
    def bad(parameters,medium,spec,e,q,v,p,**kw):
        return Prediction(jnp.full((1,)+p.shape,jnp.nan),jnp.full((1,)+p.shape,Status.INVALID_INPUT),jnp.full((1,)+p.shape,Status.INVALID_INPUT),jnp.full((1,)+p.shape,jnp.nan))
    monkeypatch.setattr(smith,'density',bad)
    _,medium=next(fixtures());spec=smith.Spec(Target(12,6,True),12)
    result=projection.density({'QEL-CC-XSecScale':1.},medium,spec,8.,.5,.01,order=4)
    assert int(result.value_status[0])==Status.INVALID_INPUT and np.isnan(result.total)


def test_native_per_z_first_key_clamp_and_a6_selector():
    table={1000060120:(.22,.23),1000020040:(.18,.19)}
    registry={'RFG-NucRemovalE@Pdg=1000060140':.04,'RFG-NucRemovalE@Pdg=1000060120':-.02}
    c=projection.resolve_utility(registry,table,Target(13,6,True))
    assert c.fermi_momentum==.23 and c.binding_energy==0.
    assert c.removal_source=='RFG-NucRemovalE@Pdg=1000060120'
    he=projection.resolve_utility({},table,Target(4,2,False),use_parametrization=True)
    assert he.fermi_momentum==.18
    carbon=projection.resolve_utility(registry,{},Target(12,6,False),use_parametrization=True)
    assert carbon.fermi_momentum>0 and carbon.binding_energy>0


def test_grouped_form_factor_cut_has_one_sided_slopes_in_an_occupied_density():
    from genie_diff_scanner.core import Current, Interaction, Target as InteractionTarget, compile_model

    folder = ROOT / 'audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves'
    manifest = json.loads((folder / 'smith-moniz-heavy-grouped-public-v2/BBA03/manifest.json').read_text())
    del manifest['medium']['residual_mass']
    parameters = manifest['parameters']
    parameters['BBA03-Q2Max'] = .35
    interaction = Interaction(14, Current.CC, InteractionTarget(1000060120, 12, 6), 'QEL', 2112)
    transfers = [.33, .35, .37]
    for observable in ('d3Sigma_dQ2_dnu_dp', 'native96_d2Sigma_dQ2_dnu'):
        bound = compile_model(manifest, interaction=interaction, observable=observable,
                              free_parameters=['BBA03-Q2Max'])
        rows = [[.8, q2, .16] for q2 in transfers]
        if observable == 'd3Sigma_dQ2_dnu_dp':
            rows = [row + [.13] for row in rows]
        result = bound.evaluate(parameters, rows)
        assert np.all(np.asarray(result.total) > 0.)
        np.testing.assert_array_equal(np.ravel(result.value_status), [Status.OK] * 3)
        np.testing.assert_array_equal(np.ravel(result.gradient_status),
                                      [Status.OK, Status.UNDEFINED_DERIVATIVE, Status.OK])
