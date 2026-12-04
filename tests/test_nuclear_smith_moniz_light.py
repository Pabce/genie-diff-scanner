from pathlib import Path
import json

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np

from genie_diff_scanner.core.contracts import Status, Target
from genie_diff_scanner.models import nuclear_smith_moniz_light as light
from test_nuclear_smith_moniz import fixture


def test_light_species_pauli_and_free_radiative_routes():
    parameters, _, _ = fixture()
    free = light.Spec(Target(2112,1,0,'nucleon'),12)
    d = light.Spec(Target(1000010020,2,1),12)
    h3 = light.Spec(Target(1000010030,3,1),12)
    q = .04
    values = [light.differential(parameters,spec,.5,q).values[0] for spec in (free,d,h3)]
    np.testing.assert_allclose(values[2], 2*values[1], rtol=2e-15)
    assert values[0] > values[1] > 0


def test_native_log_and_dipole_phase_factors_and_early_zero():
    parameters, _, _ = fixture()
    state = light.Spec(Target(1000010020, 2, 1), 14)
    q2 = .2
    baseline = light.differential(parameters, state, .8, q2).total
    for chart, factor in [('native_hit_logQ2_response', 1/q2),
                          ('native_hit_dSigma_dQD2', .7*(1+q2/.7)**2)]:
        selected = light.differential(parameters, state, .8, q2, observable=chart)
        np.testing.assert_allclose(selected.total, baseline*factor, rtol=2e-14, atol=0.)
        outside = light.differential(parameters, state, .8, 0., observable=chart)
        assert outside.value_status[0] == Status.PHYSICAL_ZERO and outside.total == 0.


def test_open_zero_invalid_and_moving_finite_bin_are_distinct():
    parameters, _, _ = fixture()
    state = light.Spec(Target(1000020030,3,2),-16)
    assert light.integral(parameters,state,2.4).value_status[0] == Status.PHYSICAL_ZERO
    assert light.integral(parameters,state,2.4,q2_lower=.4,q2_upper=.3).value_status[0] == Status.INVALID_INPUT
    def integ(q):
        return light.integral(parameters,state,6.,q2_lower=1.,q2_upper=q,order=96).values[0]
    x = 3.0
    point = light.differential(parameters,state,6.,x).values[0]
    np.testing.assert_allclose(jax.grad(integ)(x),point,rtol=2e-12,atol=1e-24)


def test_compiled_light_observables_match_native_points_and_matched_integral():
    from genie_diff_scanner.core.compiled import compile_model
    from genie_diff_scanner.core.contracts import Current, Interaction
    root = Path(__file__).resolve().parents[1]
    base = root/'audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/smith-moniz-light-v3/Dipole/native.jsonl'
    if not base.exists():
        import pytest
        pytest.skip('Native light fixture not staged')
    meta,*rows = [json.loads(s) for s in base.read_text().splitlines()]
    row = next(r for r in rows if r['probe']==14 and r['target_pdg']==1000020030 and r['energy']==8.)
    p,_,_ = fixture()
    p = {key: meta[group][key]['value'] for key in p for group in ('model_registry','elastic_registry','axial_registry')
         if key in meta[group]}
    manifest = dict(schema_version=1, algorithm='genie::SmithMonizQELCCPXSec',
        configuration='Dipole', reference_profile='linked-light-native-density',
        assets=[], parameters=p, selectors=dict( FormFactorsAlg='genie::LwlynSmithFFCC/Dipole',
            ElasticFormFactorsModel=meta['elastic'], AxialFormFactorModel=meta['axial']),
        constants={k:meta[k] for k in ('gf','w_mass','pion_mass','q2_min')},
        masses={k:row[k] for k in ('initial_mass','final_mass','lepton_mass')})
    interaction=Interaction(14,Current.CC,Target(row['target_pdg'],3,2),'QEL',2112)
    for obs, point, expected in [('light_dSigma_dQ2',[row['energy'],row['q2']],row['value']),
                                 ('light_owning_total',[row['energy']],row['matched_fine'])]:
        scale='QEL-CC-XSecScale'
        bound=compile_model(manifest,interaction=interaction,observable=obs,free_parameters=(scale,))
        points=jnp.asarray([point])
        result=bound.evaluate(p,points)
        np.testing.assert_allclose(result.values[0],[expected],rtol=2e-12)
        np.testing.assert_allclose(bound.jacobian(p,points),[[expected/p[scale]]],rtol=2e-12)
        _,direct=bound.jvp(p,points,jnp.asarray([2.]))
        _,transpose=bound.vjp(p,points,jnp.asarray([-.5]))
        np.testing.assert_allclose(direct,[2*expected/p[scale]],rtol=2e-12)
        np.testing.assert_allclose(transpose,[-.5*expected/p[scale]],rtol=2e-12)


def test_outgoing_cosine_surface_rejects_the_wrong_unsquared_root():
    from genie_diff_scanner.models.nuclear_smith_moniz_total import _cosine_crossings, _lab_cosine
    energy, lepton, outgoing, cosine = .8, .1056583745, .35, .72
    q2 = 2*energy*(outgoing-cosine*np.sqrt(outgoing**2-lepton**2))-lepton**2
    roots = np.asarray(_cosine_crossings(q2,energy,lepton,cosine,.9,0.,energy-lepton))
    passing = roots[roots>0]
    assert np.any(np.isclose(passing,energy-outgoing,rtol=2e-14,atol=1e-16))
    for x in passing:
        c = float(_lab_cosine(q2,energy,lepton,x))
        assert min(abs(c-cosine),abs(c-.9)) < 2e-13



def test_resolved_provider_keeps_elastic_and_axial_z_coordinates_distinct():
    from genie_diff_scanner.core.contracts import Target
    from genie_diff_scanner.core.smith_moniz import _form_factors
    selectors={
        'FormFactorsAlg':'genie::LwlynSmithFFCC/Default',
        'ElasticFormFactorsModel':'genie::ZExpELFormFactorModel/Default',
        'AxialFormFactorModel':'genie::ZExpAxialFormFactorModel/Default',
        'ElasticKmax':2,'ElasticQ4limit':False,'QEL-Kmax':3,'QEL-Q4limit':False,
    }
    ff,owners=_form_factors(selectors,Target(1000020030,3,2))
    assert ff.coordinates['elastic']['QEL-Tcut']=='elastic::QEL-Tcut'
    assert ff.coordinates['axial']['QEL-Tcut']=='axial::QEL-Tcut'
    assert owners['elastic::QEL-Tcut']!=owners['axial::QEL-Tcut']
    parameters={k:1. for k in ff.parameter_keys}
    parameters.update({'elastic::QEL-T0':.02,'axial::QEL-T0':.01,
                       'elastic::QEL-Tcut':.08,'axial::QEL-Tcut':.12})
    factors=lambda p:ff.evaluate(p,.2,.939,energy=.8,target_a=3,pion_mass=.139)
    expected=factors(parameters)
    changed=factors(dict(parameters,**{'axial::QEL-Tcut':.14}))
    np.testing.assert_array_equal(expected[:2],changed[:2])
    assert abs(expected[2]-changed[2])>1e-6


def test_stationary_energy_density_and_complementary_massive_angle_bins():
    from genie_diff_scanner.models import free_weak_projection as stationary
    from genie_diff_scanner.models import nuclear_smith_moniz_light_projection as projection

    p, _, _ = fixture()
    state = light.Spec(Target(1000010020, 2, 1), 16)
    e = 3.56
    options = dict(initial_mass=.939565413, final_mass=.938272081, lepton_mass=1.77686,
                   q2_min=1e-4, constants=light.sm.Constants())
    mi, mf, ml, lo, hi, _, _, _ = light._kinematics(
        e, state, options['initial_mass'], options['final_mass'], options['lepton_mass'], options['q2_min'])
    q = (lo+hi)/2
    ep = stationary.energy_from_q2(e, q, mi, mf)
    density = projection.energy_density(p, state, e, ep, **options)
    expected = light.differential(p, state, e, q, **options)
    np.testing.assert_allclose(density.values, 2*mi*expected.values, rtol=3e-14)
    total = light.integral(p, state, e, order=32, **options).values
    def rectangle(low, high):
        return projection.energy_angle_bin(p, state, e, 0., e+1., low, high, order=32, **options)
    # Both massive-lepton branches can fall inside a forward cone near threshold.
    ca, cb = .997, .9993
    parts = [rectangle(a,b) for a,b in ((-1.,ca),(ca,cb),(cb,1.))]
    assert all(float(piece.values[0])>0. for piece in parts)
    np.testing.assert_allclose(sum(piece.values for piece in parts), total, rtol=2e-12)
    assert rectangle(.9,.8).value_status[0]==Status.INVALID_INPUT
    assert rectangle(.9,.9).value_status[0]==Status.PHYSICAL_ZERO
    assert projection.energy_density(p,state,e,-.1,**options).value_status[0]==Status.INVALID_INPUT
    assert projection.energy_density(p,state,e,ml/2,**options).value_status[0]==Status.PHYSICAL_ZERO


def test_light_moving_owner_uses_invariant_mass_for_tau_threshold_and_q2_bounds():
    p, _, _ = fixture()
    state = light.Spec(Target(1000010030, 3, 1), 16)
    energy = 3.6
    # This energy is above threshold on shell and below it for the lighter hit.
    assert light.integral(p, state, energy, order=24).value_status[0] == Status.OK
    closed = light.integral(p, state, energy, hit_invariant_mass=.86, order=24)
    assert closed.value_status[0] == Status.PHYSICAL_ZERO and closed.total == 0.
    # Bring the hit above its own threshold. The Q² subinterval must integrate
    # exactly the same moving-hit density measured at its upper limit.
    def partial(upper):
        return light.integral(p, state, 5.4, q2_lower=1.1, q2_upper=upper,
                              hit_invariant_mass=.86, lab_energy=4.3, order=24).total
    q=1.55
    point=light.differential(p,state,5.4,q,hit_invariant_mass=.86,lab_energy=4.3).total
    assert point>0
    np.testing.assert_allclose(jax.grad(partial)(q), point, rtol=3e-13, atol=1e-27)
