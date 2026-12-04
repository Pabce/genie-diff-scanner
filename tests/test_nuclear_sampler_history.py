from decimal import Decimal, localcontext

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.models.nuclear_sampler_history import sf1d_state_mixture
from genie_diff_scanner.models import nuclear_spectral1d as sf1d, nuclear_spectral1d_sampler as sampler
from genie_diff_scanner.numerics import cubic
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
from test_nuclear_spectral1d import synthetic


def test_sf1d_state_history_matches_native_stale_transition_weights():
    for acceptance in (1e-20, 1e-6, .001, .18, 1.):
        for throws in (1, 32, 5000):
            with localcontext() as context:
                context.prec = 70
                failure = (1-Decimal(str(acceptance)))**1001
                stale = sum(failure**i for i in range(1,throws+1))/throws
                expected = np.asarray([float(failure),float(stale),float(1-stale)])
            result = sf1d_state_mixture(acceptance,throws)
            assert result.valid
            np.testing.assert_allclose(result[:3],expected,rtol=5e-13,atol=0.)
        one = sf1d_state_mixture(acceptance,5000,above_cutoff=True)
        assert float(one.stale)==float(one.exhaustion)


def test_sf1d_mixture_derivatives_and_exhaustion_endpoints():
    def stale(a):
        return sf1d_state_mixture(a,32).stale

    a = .001
    failure = (1-a)**1001
    expected = sum(i*failure**(i-1) for i in range(1,33))/32
    expected *= -1001*(1-a)**1000
    np.testing.assert_allclose(jax.grad(stale)(a),expected,rtol=2e-14)
    np.testing.assert_allclose(jax.jvp(stale,(a,),(1.,))[1],expected,rtol=2e-14)
    np.testing.assert_array_equal(sf1d_state_mixture(0.,32)[:3],[1.,1.,0.])
    np.testing.assert_array_equal(sf1d_state_mixture(1.,32)[:3],[0.,0.,1.])
    def accepted(a):
        return sf1d_state_mixture(a,32).accepted
    assert jax.jvp(accepted,(0.,),(1.,))[1]==1001*33/2
    assert jax.jvp(accepted,(1.,),(1.,))[1]==0.
    assert not sf1d_state_mixture(-1.,32).valid
    assert not sf1d_state_mixture(np.inf,32).valid
    with pytest.raises(ValueError):
        sf1d_state_mixture(.1,0)


def test_sf1d_proposal_probability_retains_valid_empty_support():
    assets = sampler.prepare(synthetic())
    spec = sf1d.Spec(True,True)
    parameters = sf1d.Parameters(.001,.03)
    empty = sampler.proposal_acceptance(assets,parameters,spec)
    assert empty.valid and empty.probability==0.
    assert sf1d_state_mixture(empty.probability,32).stale==1.
    accepted = lambda p: sampler.accepted_rule(assets,p,spec,gauss_legendre(8),
                                                measure_profile='native_accepted_sampler')
    assert not accepted(parameters).valid
    assert not sampler.proposal_acceptance(assets,parameters._replace(cutoff=-.1),spec).valid
    active = parameters._replace(cutoff=.046)
    proposal = jax.jit(lambda p: sampler.proposal_acceptance(assets,p,spec))(active)
    assert proposal.valid and accepted(active).valid
    np.testing.assert_allclose(proposal.probability,accepted(active).proposal_acceptance,rtol=2e-14)


def test_cutoff_removal_only_jump_respects_consumed_binding_coordinate():
    x = jnp.asarray([.01,.03,.05,.07])
    p = jnp.asarray([.4,.4,.4,.4])
    w = jnp.asarray([.01,.02,.03,0.])
    prepared = sampler.prepare(sf1d.Assets(sf1d.NativeSpline(cubic.not_a_knot(x,p),p),
                                           sf1d.NativeSpline(cubic.not_a_knot(x,w),w)))
    spec = sf1d.Spec(True,False)
    removal_knot = sf1d.Parameters(.05,.02)
    assert sampler.cutoff_boundary(prepared,removal_knot,spec)
    assert not sampler.cutoff_boundary(prepared,removal_knot,spec,include_removal=False)
    with pytest.raises(ValueError,match='jump'):
        sampler.derivative_domain(prepared,removal_knot,spec,('cutoff',))
    sampler.derivative_domain(prepared,removal_knot,spec,('cutoff',),include_removal=False)
    first = removal_knot._replace(cutoff=.01)
    assert sampler.cutoff_boundary(prepared,first,spec,include_removal=False)


def test_optional_sf1d_momentum_breaks_keep_joint_law_and_endpoint_ad():
    from genie_diff_scanner.models import nuclear_general, nuclear_map, nuclear_measure

    original = synthetic()
    knots = original.removal.spline.knots
    w = jnp.asarray([.020,.025,.04,0.])
    assets = sampler.prepare(sf1d.Assets(original.momentum,
        sf1d.NativeSpline(cubic.not_a_knot(knots,w),w)))
    spec=sf1d.Spec(True,False)
    base=sf1d.Parameters(.061,.03)
    rule=gauss_legendre(8)

    def moments(cutoff,breaks=None):
        p=base._replace(cutoff=cutoff)
        state=sampler.accepted_rule(assets,p,spec,rule,measure_profile='native_accepted_sampler',
                                    boundaries=breaks)
        return jnp.stack((jnp.sum(state.weights),state.normalization,state.proposal_acceptance,
            jnp.dot(state.weights,state.momentum),jnp.dot(state.weights,state.removal),
            jnp.dot(state.weights,state.momentum*state.removal)))

    for coords in ((.061,.037,.056),(.061,.05,.056),(.061,.05,.05)):
        x=jnp.asarray(coords)
        split=lambda v: moments(v[0],v[1:])
        np.testing.assert_allclose(jax.jit(split)(x),moments(x[0]),rtol=4e-14)
        expected=jnp.stack((jax.jacfwd(moments)(x[0]),jnp.zeros(6),jnp.zeros(6)),axis=1)
        np.testing.assert_allclose(jax.jacfwd(split)(x),expected,rtol=2e-12,atol=5e-13)
        np.testing.assert_allclose(jax.jacrev(split)(x),expected,rtol=2e-12,atol=5e-13)
        difference = split(x+jnp.array([0.,2e-7,-2e-7]))-split(x-jnp.array([0.,2e-7,-2e-7]))
        # Check the unit normalization before dividing subtraction roundoff
        # by the tiny stencil step. The moment derivatives keep their gate.
        np.testing.assert_allclose(difference[0],0.,atol=2*np.finfo(float).eps)
        np.testing.assert_allclose(difference[1:]/(4e-7),0.,atol=2e-10)

    target=nuclear_general.Target(12,6,True)
    selected=nuclear_map.Selection(nuclear_map.Algorithm('genie::SpectralFunc1d','Default'),'NuclearModel')
    child=nuclear_map.resolve_child(selected,{'FermiMomentumTable':'Default','UseRFGRemovalE':False,
        'UseRFGMomentumCutoff':True,'RFG-MomentumCutOff':.061},target)
    state=nuclear_measure.conditional_rule(child,.4,mass=.9395,assets=assets,order=8,
                                           momentum_boundaries=jnp.array([.05,.05]))
    assert state.valid
    np.testing.assert_allclose(jnp.dot(state.weights,state.removal),moments(base.cutoff)[4],rtol=3e-14)
    assert not sampler.accepted_rule(assets,base,spec,rule,measure_profile='native_accepted_sampler',
                                    boundaries=jnp.array([jnp.nan])).valid


def test_sf2d_proposal_mass_and_failure_match_the_linked_spectral_assets():
    import hashlib
    import json
    from pathlib import Path
    from genie_diff_scanner.models import nuclear_general, nuclear_spectral
    from genie_diff_scanner.models.nuclear_sampler_history import sf2d_proposal_acceptance,sf2d_state_mixture

    root=Path(__file__).resolve().parents[1]
    campaign=root/'audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves'
    proof=json.loads((campaign/'nieves-sf2d-exhaustion-mass-v1.json').read_text())
    tri=root/'audit/full-port-execution-2026-10-31/nuclear-spectral/qualification-v1'
    assets=root.parent/'genie-dev/data/evgen/nucl/spectral_functions'
    assert proof['passed'] and proof['attempts']==1001
    for isotope,a,z in (('12c',12,6),('56fe',56,26)):
        grid_input=assets/f'benhar-sf-{isotope}.data'
        mesh=tri/f'topology-{a}.json'
        row=proof['model'][isotope]
        assert hashlib.sha256(grid_input.read_bytes()).hexdigest()==row['asset_sha256']
        assert hashlib.sha256(mesh.read_bytes()).hexdigest()==row['mesh_sha256']
        grid=nuclear_spectral.load(grid_input,mesh,nuclear_general.Target(a,z,True))
        proposal=jax.jit(sf2d_proposal_acceptance)(grid)
        assert proposal.valid
        np.testing.assert_allclose(proposal.probability,float(row['accepted_probability']),rtol=2e-14)
        np.testing.assert_allclose(proposal.normalization,float(row['normalization']),rtol=2e-14)
        mixture=jax.jit(lambda a:sf2d_state_mixture(a,5000,above_cutoff=True))(proposal.probability)
        assert mixture.valid
        np.testing.assert_allclose(mixture.exhaustion,float(row['literal_failure_probability']),rtol=2e-13)
        np.testing.assert_array_equal(mixture.stale,mixture.exhaustion)
