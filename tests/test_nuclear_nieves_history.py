from types import SimpleNamespace

import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np

from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import nuclear_nieves_history as history
from genie_diff_scanner.models import nuclear_nieves_total as total, nuclear_qel_com as com
from genie_diff_scanner.models import nuclear_general, nuclear_measure
from genie_diff_scanner.models import nuclear_spectral1d as sf1d, nuclear_spectral1d_sampler as sampler
from test_nuclear_spectral1d import synthetic


def test_finite_owner_uses_stale_state_at_new_vertices_and_resets_only_momentum(monkeypatch):
    assets = sampler.prepare(synthetic())
    target = nuclear_general.Target(12,6,True)
    template = com.State(jnp.zeros(3),0.,11.17,10.24,11.19,0.,0.,0.)
    spec = com.Spec(target,14,'UseNuclearModel',False)
    selected = SimpleNamespace(algorithm=SimpleNamespace(name='genie::SpectralFunc1d'))
    controls = total.Controls(influence_cutoff=2.)
    config = total.NativeConfig(do_rpa=False,do_coulomb=False)

    def owner(_,incoming,__,energy,*,config,fixed_radius=None,child,**kwargs):
        if config.average_over_nucleons:
            supported = child.parameters.cutoff>.01
            return total._status(jnp.asarray(.6),supported)
        value = incoming.momentum@incoming.momentum + incoming.removal + fixed_radius
        return total._status(value,jnp.asarray(True))

    def vertices(*args):
        return nuclear_measure.VertexRule(jnp.asarray([.2,.8]),jnp.asarray([.25,.75]),
            jnp.asarray(1.),jnp.asarray(True),jnp.asarray(False))

    monkeypatch.setattr(total,'integral',owner)
    monkeypatch.setattr(total,'generated_vertex_rule',vertices)

    def predict(cutoff,energy,removal=.04):
        child = SimpleNamespace(selection=selected,spec=sf1d.Spec(True,True),
                                parameters=sf1d.Parameters(cutoff,.03))
        return history.sf1d_finite_expectation({},template,spec,energy,
            prior_momentum=[.2,0.,0.],prior_removal=removal,num_throws=8,
            child=child,assets=assets,controls=controls,config=config)

    empty = jax.jit(predict)(.001,1.5)
    np.testing.assert_allclose(empty.prediction.values,[.2**2+.04+.65],rtol=2e-15)
    assert empty.prediction.value_status[0]==Status.OK
    assert empty.mixture.stale==1.
    np.testing.assert_allclose(predict(.001,2.1).prediction.values,[.04],rtol=2e-15)
    assert predict(.001,2.).prediction.gradient_status[0]==Status.UNDEFINED_DERIVATIVE

    mixed = predict(.01005,1.5)
    assert 0. < mixed.mixture.stale < 1.
    np.testing.assert_allclose(mixed.prediction.values,
        [mixed.mixture.stale*(.2**2+.04+.65)+mixed.mixture.accepted*.6],rtol=2e-15)
    derivative = jax.grad(lambda removal:predict(.01005,1.5,removal).prediction.values[0])(.04)
    np.testing.assert_allclose(derivative,mixed.mixture.stale,rtol=2e-15)


def test_sf2d_history_distinguishes_rejection_exhaustion_from_native_target_reset(monkeypatch):
    from genie_diff_scanner.models import nuclear_spectral
    from genie_diff_scanner.models import nuclear_sampler_history as stages

    target=nuclear_general.Target(12,6,True)
    initial=com.State(jnp.zeros(3),.03,11.17,10.24,11.19,0.,0.,0.)
    spec=com.Spec(target,14,'UseNuclearModel',False)
    selection=SimpleNamespace(algorithm=SimpleNamespace(name='genie::SpectralFunc'))
    assets=nuclear_spectral.Grid(jnp.asarray([.01,.04]),jnp.asarray([.02,.05]),
        jnp.asarray([[1.,.03],[.1,.8]]),jnp.ones((1,1),dtype=bool))
    # A sparse real triangular law leaves a visible recurrence term.
    monkeypatch.setattr(stages,'sf2d_proposal_acceptance',
        lambda _:stages.ProposalAcceptance(jnp.asarray(.005),jnp.asarray(True),jnp.asarray(1.)))

    def owner(_,incoming,__,energy,*,config,child,fixed_radius=None,**kwargs):
        if config.average_over_nucleons:
            value=.2 if child.flags['native_missing_target_reset'] else .4
            return total._status(jnp.asarray(value),True)
        return total._status(incoming.removal+incoming.momentum[0]+fixed_radius,True)

    def vertices(*_):
        return nuclear_measure.VertexRule(jnp.asarray([.25,.75]),jnp.asarray([.5,.5]),
            jnp.asarray(1.),jnp.asarray(True),jnp.asarray(False))

    monkeypatch.setattr(total,'integral',owner)
    monkeypatch.setattr(total,'generated_vertex_rule',vertices)

    def project(energy,removal,missing):
        child=SimpleNamespace(selection=selection,flags={'native_missing_target_reset':missing})
        return history.spectral_finite_expectation({},initial,spec,energy,
            prior_momentum=[.12,0.,.1],prior_removal=removal,num_throws=8,child=child,
            assets=None if missing else assets,controls=total.Controls(influence_cutoff=2.),
            config=total.NativeConfig(do_rpa=False,do_coulomb=False))

    for e,prior_value in ((1.5,.12+.041+.5),(2.5,.041)):
        result=jax.jit(lambda v:project(e,v,False))(.041)
        f=result.mixture.stale
        assert 0.<f<.01
        np.testing.assert_allclose(result.prediction.values,[f*prior_value+(1-f)*.4],rtol=2e-15)
        derivative=jax.grad(lambda w:project(e,w,False).prediction.values[0])(.041)
        np.testing.assert_allclose(derivative,f,rtol=2e-15)
        reset=project(e,.041,True)
        np.testing.assert_array_equal(reset.mixture[:3],[0.,0.,1.])
        np.testing.assert_allclose(reset.prediction.values,[.2],rtol=2e-15)


def test_nieves_missing_spectral_target_rebuilds_only_the_zero_reset_state(monkeypatch):
    from genie_diff_scanner.models import nuclear_map

    target=nuclear_general.Target(40,18,True)
    spec=com.Spec(target,14,'UseNuclearModel',False)
    template=com.State(jnp.asarray([.13,-.02,.19]),.042,37.2,36.3,37.2,0.,0.,0.)
    config=total.NativeConfig(do_rpa=False,do_coulomb=False,lindhard_local=False,pauli_local=False)
    controls=total.Controls(influence_cutoff=.5)

    def point(_,state,__,e,*,radius,**options):
        # Keep this positive and sensitive to both held fields. Table-only
        # medium means that ordinary vertex integration has unit mass.
        value=e+state.removal+jnp.dot(state.momentum,state.momentum)
        return total._status(value,True)

    monkeypatch.setattr(total,'angular_integral',point)
    for family in ('SpectralFunc','SpectralFunc1d'):
        selection=nuclear_map.Selection(nuclear_map.Algorithm('genie::'+family,'Default'),
                                       'IntegralNuclearModel')
        register={'FermiMomentumTable':'Default','RFG-MomentumCutOff':.6537,
                  'UseRFGMomentumCutoff':True,'UseRFGRemovalE':False}
        child=nuclear_map.resolve_child(selection,register,target)
        assert child.flags['native_missing_target_reset']

        def evaluate(e):
            plain=total.integral({},template,spec,e,child=child,assets=None,
                                 controls=controls,config=config)
            finite=history.spectral_finite_expectation({},template,spec,e,prior_momentum=template.momentum,
                prior_removal=template.removal,num_throws=2,child=child,assets=None,
                controls=controls,config=config)
            return plain.values,finite.prediction.values,finite.mixture.stale

        plain,finite,stale=jax.jit(jax.vmap(evaluate))(jnp.asarray([.4,.8]))
        np.testing.assert_allclose(plain,[[.4],[.8]],rtol=2e-15)
        np.testing.assert_array_equal(plain,finite)
        np.testing.assert_array_equal(stale,[0.,0.])
