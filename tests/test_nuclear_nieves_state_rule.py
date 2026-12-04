"""The recoil partition preserves conditional LocalFGM moments and atoms."""
from types import SimpleNamespace

import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np

from genie_diff_scanner.models import nuclear_general, nuclear_measure, nuclear_qel_com as com
from genie_diff_scanner.models.nuclear_nieves_state_rule import local_response_rule


def test_response_split_preserves_live_force_positive_histogram_moments():
    target = nuclear_general.Target(12,6,True)
    channel = com.Spec(target,14,'UseNuclearModel',True)
    state = com.State(jnp.zeros(3),.02,11.1748631,10.2540193,11.1916902,.2,.2,.245)
    mi,mf,ml,hbarc = .939565413,.938272081,.1056583745,.1973269804
    algorithm = SimpleNamespace(name='genie::LocalFGM')
    flags = dict(momentum_dependent=True,force_positive=True,use_mb=True)

    def child(removal,src):
        return SimpleNamespace(selection=SimpleNamespace(algorithm=algorithm),
            target=target,model_type=1,flags=flags,spec=nuclear_general.HistogramSpec.at(1.),
            parameters=SimpleNamespace(momentum=nuclear_general.LocalParameters(1.,.6537,src),
                                       removal=removal,src_removal_sigma=.100))

    def moments(offset,split):
        local = child(offset,.2)
        if split:
            result,_ = local_response_rule(local,state,channel,1.3,.8,order=2,
                initial_mass=mi,final_mass=mf,lepton_mass=ml,hbarc=hbarc)
        else:
            result = nuclear_measure.conditional_rule(local,1.3,mass=mi,order=2,hbarc=hbarc)
        values = jnp.stack([jnp.sum(result.weights*result.momentum**n) for n in range(4)])
        return values,result.normalization,result.valid

    evaluate = jax.jit(moments,static_argnums=1)
    global_moments,probability,valid = evaluate(.02,False)
    partitioned,retained,split_valid = evaluate(.02,True)
    assert valid and split_valid
    np.testing.assert_allclose(partitioned,global_moments,rtol=2e-13)
    np.testing.assert_allclose(retained,probability,rtol=2e-13)
    expected = jax.jacfwd(lambda e:evaluate(e,False)[0])(.02)
    actual = jax.jacfwd(lambda e:evaluate(e,True)[0])(.02)
    np.testing.assert_allclose(actual,expected,rtol=1e-11,atol=1e-14)

    atom,tie = local_response_rule(child(.02,0.),state,channel,9.,.8,order=2,
        initial_mass=mi,final_mass=mf,lepton_mass=ml,hbarc=hbarc)
    assert atom.valid and not tie
    assert atom.weights[0]==1. and atom.momentum[0]==0. and atom.removal[0]>=.02


def test_initial_threshold_contacts_match_held_bound_state_brackets():
    from scipy.optimize import brentq
    from genie_diff_scanner.models.nuclear_nieves_state_rule import initial_threshold_contacts

    target=nuclear_general.Target(12,6,False)
    state=com.State(jnp.zeros(3),.025,11.1748631,10.252,11.20,.19,.23,0.)
    mi,mf,ml=.938272081,.939565413,1.77686
    upper=.8
    for binding in ('OnShell','UseGroundStateRemnant','UseNuclearModel','ValenciaStyleQValue'):
        spec=com.Spec(target,-16,binding,False)
        def residual(momentum, direction, beam):
            initial=state._replace(momentum=jnp.array([0.,0.,direction*momentum]))
            eb=float(com.bind(initial,spec,mi).energy)
            return (eb+beam)**2-(direction*momentum+beam)**2-(mf+ml)**2

        beam=4.
        expected=[]
        for direction in (-1.,1.):
            if residual(0.,direction,beam)*residual(upper,direction,beam)<0.:
                expected.append(brentq(lambda p:residual(p,direction,beam),0.,upper))
        assert expected
        func=jax.jit(lambda e:initial_threshold_contacts(state,spec,e,upper,
            initial_mass=mi,final_mass=mf,lepton_mass=ml,q2_min=0.))
        result=func(beam)
        assert not result.derivative_boundary
        positions=np.sort(np.asarray(result.edges[result.edges>0.]))
        np.testing.assert_allclose(positions,sorted(expected),rtol=6e-12,atol=3e-14)
        def measured(e):
            return jnp.sum(func(e).edges)
        forward=jax.jacfwd(measured)(beam)
        reverse=jax.grad(measured)(beam)
        np.testing.assert_allclose(reverse,forward,rtol=2e-14)
        for step in (1e-5,3e-6):
            finite=(measured(beam+step)-measured(beam-step))/(2*step)
            np.testing.assert_allclose(forward,finite,rtol=3e-8,atol=1e-10)


def test_on_shell_phase_floor_contact_includes_the_exact_q2_ceiling():
    from genie_diff_scanner.models.nuclear_nieves_state_rule import initial_threshold_contacts

    target=nuclear_general.Target(12,6,True)
    channel=com.Spec(target,14,'OnShell',False)
    state=com.State(jnp.zeros(3),.02,11.17486,10.254,11.19,0.,0.,0.)
    mi,mf,ml=.939565413,.938272081,.1056583745
    beam=.8
    q2=1.
    result=initial_threshold_contacts(state,channel,beam,.8,
        initial_mass=mi,final_mass=mf,lepton_mass=ml,q2_min=q2)
    p=float(result.edges[1])
    assert p>0.
    found=[]
    for direction in (-1.,1.):
        motion=state._replace(momentum=jnp.array([0.,0.,direction*p]))
        point=com.kinematics(motion,channel,beam,0.,0.,initial_mass=mi,
                             final_mass=mf,lepton_mass=ml,q2_min=0.)
        found.extend((abs(float(point.q2_low)-q2),abs(float(point.q2_high)-q2)))
    assert min(found)<2e-14
