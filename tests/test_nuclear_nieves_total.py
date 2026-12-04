import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np

from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import nuclear_nieves_total as total,nuclear_qel_com as com
from genie_diff_scanner.models import nuclear_nieves_provider as provider
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
from test_nuclear_nieves_coulomb import fixture


def test_free_stationary_limit_and_no_physical_influence_controls():
    _, _, p, _, _ = fixture()
    spec = com.Spec(total.FreeTarget(False), -14, 'OnShell', False)
    state = com.State(jnp.zeros(3), 0., 0., 0., 0., 0., 0., 0.)
    config = total.NativeConfig(do_rpa=True, do_coulomb=True)
    prediction = total.integral(p, state, spec, 2., config=config,
                               rule=total.Rule(2, 2, 2, 96, 2, 2))
    q = gauss_legendre(96)
    backward = com.kinematics(state,spec,2.,-1.,0.)
    forward = com.kinematics(state,spec,2.,1.,0.)
    high = 2*(backward.q2-backward.q2_low)/(backward.q2-forward.q2)-1
    values = jax.vmap(lambda c: provider.differential_at_potential(
        p, state, spec, 2., c, .7, radius=0., potential=0.))((high+1)*q.nodes-1)
    expected = jnp.sum(2*jnp.pi*(high+1)*q.weights*values.values[:,0])
    np.testing.assert_allclose(prediction.values[0], expected, rtol=1e-12)
    assert prediction.value_status[0] == Status.OK
    assert prediction.gradient_status[0] == Status.UNQUALIFIED


def test_azimuth_window_preserves_ordered_lindhard_support():
    _, row, p, state, spec = fixture()
    prediction = total.integral(p, state, spec, row['energy'],
        config=total.NativeConfig(average_over_nucleons=False, do_rpa=False, do_coulomb=False),
        fixed_radius=row['radius'], rule=total.Rule(2, 2, 2, 12, 8, 2))
    assert prediction.value_status[0] in (Status.OK, Status.PHYSICAL_ZERO)
    assert np.isfinite(prediction.values[0])


def test_unbounded_lepton_endpoint_has_finite_moving_state_transpose():
    _, row, parameters, state, spec = fixture()
    state = state._replace(momentum=jnp.asarray([.12, -.03, .06]))
    config = total.NativeConfig(average_over_nucleons=False, do_rpa=False,
                                do_coulomb=False)
    rule = total.Rule(2, 2, 2, 24, 8, 2, 32)

    def response(scale):
        moving = state._replace(momentum=state.momentum*scale)
        return total.integral(parameters, moving, spec, row['energy'],
                              config=config, fixed_radius=row['radius'],
                              rule=rule).values[0]

    response = jax.jit(response)
    primal, tangent = jax.jvp(response, (1.,), (1.,))
    reverse = jax.grad(response)(1.)
    assert primal > 0.
    assert np.isfinite(reverse)
    assert abs(reverse-tangent)/primal < 3e-6
    for step in (2e-5,7e-6):
        finite_difference = (response(1.+step)-response(1.-step))/(2*step)
        assert abs(reverse-finite_difference)/primal < 3e-6


def test_isotropic_endpoint_padding_has_finite_longitudinal_transpose():
    from genie_diff_scanner.models import nuclear_measure

    def moment(momentum, edge):
        rule = nuclear_measure.isotropic_rule(momentum,cosine_order=4,azimuth_order=2,
                                            cosine_edges=jnp.asarray([edge]))
        return rule.weights @ (rule.vectors[:,2]**2)

    for edge in (-1.2,1.2):
        args = (.3,edge)
        value, tangent = jax.jvp(moment,args,(1.,1.))
        transpose = jax.grad(moment,argnums=(0,1))(*args)
        np.testing.assert_allclose(value,.3**2/3,rtol=2e-14)
        np.testing.assert_allclose(tangent,.2,rtol=2e-14)
        np.testing.assert_allclose(transpose,[.2,0.],atol=2e-14)


def test_axial_transfer_has_exact_zero_azimuth_width_and_tangent():
    _, row, _, state, spec = fixture()
    state = state._replace(momentum=jnp.asarray([0.,0.,.14]))

    def edges(w):
        current = state._replace(removal=w)
        def kinematics(c, phi):
            return com.kinematics(current,spec,row['energy'],c,phi)
        zero, center, width, phase, *_ = total._transfer_extrema(
            kinematics,.17,row['energy'],0.,.1056583745,0.,.95,False,1)
        return jnp.asarray([center-zero.q2,width,phase])

    np.testing.assert_array_equal(edges(state.removal),np.zeros(3))
    np.testing.assert_array_equal(jax.jacfwd(edges)(state.removal),np.zeros(3))
    np.testing.assert_array_equal(jax.jacrev(edges)(state.removal),np.zeros(3))

    moving = state._replace(momentum=jnp.asarray([.13,-.08,.2]))
    def kinematics(c,phi):
        return com.kinematics(moving,spec,row['energy'],c,phi)
    for cosine in (-.8,.2,.9):
        _, center, width, phase, *_ = total._transfer_extrema(
            kinematics,cosine,row['energy'],0.,.1056583745,0.,.95,False,1)
        phi = jnp.linspace(-jnp.pi,jnp.pi,11)
        actual = jax.vmap(lambda angle:kinematics(cosine,angle).q2)(phi)
        np.testing.assert_allclose(actual,center+width*jnp.cos(phi-phase),
                                   rtol=4e-14,atol=1e-13)


def test_owning_state_routes_apply_radius_and_keep_removal_after_cutoff(monkeypatch):
    from types import SimpleNamespace
    from genie_diff_scanner.models.nuclear_general import Target
    from genie_diff_scanner.models import nuclear_measure

    target = Target(12,6,True)
    spec = com.Spec(target,14,do_pauli=False)
    child = SimpleNamespace(target=target,model_type=0,parameters=None,flags={},
        spec=SimpleNamespace(use_rfg_removal=False),
        selection=SimpleNamespace(algorithm=SimpleNamespace(name='genie::SpectralFunc1d')))
    state = com.State(jnp.array([.2,0.,0.]),.03,11.17,10.2,11.18,0.,0.,0.)
    config = total.NativeConfig(do_rpa=False,do_coulomb=False)
    controls = total.Controls(influence_cutoff=2.)
    rule = total.Rule(2,2,2,2,2,2)
    def conditional(*_,**__):
        return nuclear_measure.StateRule(jnp.array([.1,.2]),jnp.array([.03,.04]),
                     jnp.array([.25,.75]),jnp.asarray(1.),jnp.asarray(True))
    def vertex(*_,**__):
        return nuclear_measure.VertexRule(jnp.array([.2,.8]),jnp.array([.4,.6]),
            jnp.asarray(1.),jnp.asarray(True),jnp.asarray(False))
    def angles(_,state,spec,energy,*,radius,**kwargs):
        return total._status(jnp.dot(state.momentum,state.momentum)+state.removal+radius,
                             jnp.asarray(True))
    monkeypatch.setattr(total.measure,'conditional_rule',conditional)
    monkeypatch.setattr(total.measure,'vertex_rule',vertex)
    support=jnp.asarray(False)
    def domain(*_):
        return SimpleNamespace(valid=jnp.asarray(True),certified=jnp.asarray(True),
            has_spacelike_support=support,touches_lightcone=jnp.asarray(False))
    monkeypatch.setattr(total,'angular_integral',angles)
    monkeypatch.setattr(total.sf1d_sampler,'remnant_binding_domain',domain)
    f = lambda e,part=None: total.integral({},state,spec,e,config=config,controls=controls,
                                  rule=rule,child=child,assets=object(),_radial_part=part)
    x = f(2.)
    expected = .25*.1**2+.75*.2**2+.25*.03+.75*.04+.4*.2+.6*.8
    np.testing.assert_allclose(x.values,[expected],rtol=2e-15)
    assert x.gradient_status[0] == Status.UNDEFINED_DERIVATIVE
    np.testing.assert_allclose(f(1.5,(0,1)).values+f(1.5,(1,1)).values,f(1.5).values,rtol=2e-15)
    assert f(2.01,(0,1)).value_status[0]==Status.INVALID_INPUT
    np.testing.assert_allclose(f(2.01).values,[.25*.03+.75*.04],rtol=2e-15)
    support=jnp.asarray(True)
    assert f(1.).value_status[0]==Status.INVALID_INPUT
    np.testing.assert_allclose(f(2.01).values,[.25*.03+.75*.04],rtol=2e-15)


def test_outgoing_lab_bins_are_physical_integrals():
    _,_, p,_,_ = fixture()
    target=total.FreeTarget(True)
    spec=com.Spec(target,14,'OnShell',False)
    state=com.State(jnp.zeros(3),0.,0.,0.,0.,0.,0.,0.)
    rule=total.Rule(2,2,2,40,2,2,16)
    opts=dict(config=total.NativeConfig(do_rpa=False,do_coulomb=False),rule=rule)
    energy=.35
    def value(**kwargs):
        return total.integral(p,state,spec,energy,**opts,**kwargs)
    all_angles=value()
    low=value(cosine_bin=(-1.,.3))
    high=value(cosine_bin=(.3,1.))
    np.testing.assert_allclose(low.values+high.values,all_angles.values,rtol=2e-12)
    assert value(cosine_bin=(.3,.3)).value_status[0] == Status.PHYSICAL_ZERO
    assert value(energy_bin=(.3,.2)).value_status[0] == Status.INVALID_INPUT


def test_gaussian_measure_live_exact_moments_and_atom():
    from genie_diff_scanner.models.nuclear_measure import gaussian_rule_from_measure
    gauss=gauss_legendre(4)
    powers=jnp.arange(8)

    def compressed(t):
        points=jnp.concatenate((t*gauss.nodes,t+(1-t)*gauss.nodes))
        weight=jnp.concatenate((.3*gauss.weights,.7*gauss.weights))
        rule=gaussian_rule_from_measure(points,weight,0.,1.,4)
        return rule.weights@rule.nodes[:,None]**powers,rule.valid

    def exact(t):
        degree=powers+1
        return (.3*t**powers+.7*(1-t**degree)/(1-t))/degree

    t=.41
    moment,valid=jax.jit(compressed)(t)
    assert valid
    np.testing.assert_allclose(moment,exact(t),rtol=1e-13,atol=1e-15)
    tangent=jax.jit(jax.jacfwd(lambda x:compressed(x)[0]))(t)
    for h in (1e-5,3e-6):
        np.testing.assert_allclose(tangent,(exact(t+h)-exact(t-h))/(2*h),rtol=2e-8,atol=3e-12)

    def point(r):
        item=gaussian_rule_from_measure(jnp.array([jnp.nan,r,r]),jnp.array([0.,.4,.6]),r,r,4)
        return jnp.dot(item.nodes,item.weights),item.valid

    y,valid=jax.jit(point)(.037)
    assert valid and y==.037
    assert jax.jit(jax.grad(lambda r:point(r)[0]))(.037)==1.


def test_split_orientation_preserves_unconditional_mass_and_moments():
    from genie_diff_scanner.models.nuclear_general import Target

    spec = com.Spec(Target(12,6,True),14,'UseNuclearModel',True)
    state = com.State(jnp.array([0.,0.,.7]),.025,11.17486,10.25,11.19,.22,.22,.22)
    rule = jax.jit(lambda e: total._split_orientation_rule(state,.7,spec,e,order=12))
    low = rule(.4)
    assert low.valid and 0. < low.threshold_fraction < 1.
    maximum = 2*low.threshold_fraction - 1
    for power in (0,1,2,3,4):
        analytic = (maximum**(power+1)-(-1.)**(power+1))/(2*(power+1))
        np.testing.assert_allclose(np.dot(low.weights,low.cosine**power),
                                   analytic,rtol=2e-10,atol=2e-12)
    tiny = total._split_orientation_rule(state,.7,spec,.4,order=2)
    np.testing.assert_allclose(tiny.weights.sum(),low.threshold_fraction,rtol=2e-15)


def test_valencia_uses_virtual_parameterized_br_fermi_momenta(monkeypatch):
    from genie_diff_scanner.models import nuclear_general as nuclear, nuclear_map

    ion = nuclear.Target(40,18,True)
    model = nuclear_map.Algorithm('genie::FGMBodekRitchie','Default')
    registry = {'RFG-UseParametrization': True, 'RFG-MomentumCutOff': .65,
                'FermiMomentumTable': 'Default'}
    child = nuclear_map.resolve_child(
        nuclear_map.Selection(model,'IntegralNuclearModel'),registry,ion,
    )
    state = com.State(jnp.zeros(3),.02,37.21,36.28,37.22,0.,0.,0.)
    spec = com.Spec(ion,14,'ValenciaStyleQValue',False)
    config = total.NativeConfig(average_over_nucleons=False,do_rpa=False,do_coulomb=False)

    def read_fermi(_, initial, __, ___, **kwargs):
        return total._status(initial.kf_initial+2*initial.kf_final,True)

    monkeypatch.setattr(total,'angular_integral',read_fermi)
    value = total.integral({},state,spec,1.,child=child,config=config,
                           state_table={ion.pdg:(.04,.05)},fixed_radius=2.)
    expected = (nuclear.parameterized_fermi_momentum(ion) +
                2*nuclear.parameterized_fermi_momentum(nuclear.Target(40,18,False)))
    np.testing.assert_allclose(value.values,[expected],rtol=2e-15)


def test_continuous_vertex_endpoint_keeps_separate_and_tied_coulomb_tangents(monkeypatch):
    from types import SimpleNamespace

    from genie_diff_scanner.models import nuclear_general as nuclear, nuclear_measure

    target = nuclear.Target(12,6,True)
    spec = com.Spec(target,14,'OnShell',False)
    child = SimpleNamespace(target=target,model_type=1,parameters=None,
        flags={'momentum_dependent':False,'use_mb':False},
        selection=SimpleNamespace(algorithm=SimpleNamespace(name='genie::LocalFGM')))
    state = com.State(jnp.zeros(3),0.,11.17,10.2,11.18,0.,0.,0.)
    config = total.NativeConfig(do_rpa=False,do_coulomb=True,vertex_method='uniform_volume')

    def vertices(_, controls, cfg, rule, __):
        return nuclear_measure.vertex_rule(controls.vertex_r0,target,
                                          method=cfg.vertex_method,order=rule.radius)
    def atom(*_,**__):
        return nuclear_measure.StateRule(jnp.zeros(1),jnp.zeros(1),jnp.ones(1),1.,True)
    def potential(parameters, *_args, **_kwargs):
        return total._status(.2*parameters.r0,True)
    def angles(_p, _state, _spec, _energy, *, radius, potential, **kwargs):
        return total._status(radius+potential,True)

    monkeypatch.setattr(total,'generated_vertex_rule',vertices)
    monkeypatch.setattr(total.measure,'conditional_rule',atom)
    monkeypatch.setattr(total.coulomb,'potential',potential)
    monkeypatch.setattr(total,'angular_integral',angles)

    def response(x, part=None):
        controls = total.Controls(x[0],10.,total.coulomb.Parameters(r0=x[1]))
        return total.integral({},state,spec,2.,config=config,controls=controls,child=child,
            rule=total.Rule(radius=2),_radial_part=part,endpoint_vertex_derivative=True).values[0]

    parameters = jnp.asarray([1.4,1.6])
    expected = jnp.asarray([.75*target.a**(1/3),.2])
    np.testing.assert_allclose(jax.jit(jax.jacfwd(response))(parameters),expected,rtol=2e-14)
    np.testing.assert_allclose(jax.jit(jax.jacrev(response))(parameters),expected,rtol=2e-14)
    tied = lambda r: response(jnp.array([r,r]))
    np.testing.assert_allclose(jax.grad(tied)(1.4),expected.sum(),rtol=2e-14)
    first = jax.grad(lambda x:response(x,(0,1)))(parameters)
    second = jax.grad(lambda x:response(x,(1,1)))(parameters)
    np.testing.assert_allclose(first+second,expected,rtol=2e-14)


def test_local_whole_radial_guard_excludes_spacelike_tail_before_rule_nodes(monkeypatch):
    from types import SimpleNamespace
    from genie_diff_scanner.models import nuclear_general, nuclear_measure

    target = nuclear_general.Target(12,6,True)
    spec = com.Spec(target,14,'UseNuclearModel',False)
    algorithm = SimpleNamespace(name='genie::LocalFGM')
    histogram = nuclear_general.HistogramSpec.at(1.101)
    state = com.State(jnp.zeros(3),.02,11.17486,10.25,11.19,0.,0.,0.)
    config = total.NativeConfig(do_rpa=False,do_coulomb=False,lindhard_local=False)
    controls = total.Controls(influence_cutoff=10.)
    rule = total.Rule(2,2,2,2,2,2)
    child = SimpleNamespace(target=target,model_type=1,spec=histogram,
        selection=SimpleNamespace(algorithm=algorithm))

    def states(*_,**__):
        return nuclear_measure.StateRule(jnp.asarray([.25]),jnp.asarray([.02]),
            jnp.asarray([1.]),jnp.asarray(1.),jnp.asarray(True))

    def vertex(*_,**__):
        return nuclear_measure.VertexRule(jnp.asarray([1.3]),jnp.asarray([1.]),
            jnp.asarray(1.),jnp.asarray(True),jnp.asarray(False))

    def response(_parameters,current,*_args,**_kwargs):
        return total._status(2.+jnp.dot(current.momentum,current.momentum),True)

    monkeypatch.setattr(total.measure,'conditional_rule',states)
    monkeypatch.setattr(total,'generated_vertex_rule',vertex)
    monkeypatch.setattr(total,'angular_integral',response)

    def predict(cutoff, energy, correlated):
        local = SimpleNamespace(**vars(child),
            parameters=SimpleNamespace(momentum=nuclear_general.LocalParameters(1.101,cutoff,.2),
                                       removal=.4 if correlated else .02),
            flags=dict(momentum_dependent=correlated,force_positive=False,use_mb=False))
        return total.integral({},state,spec,energy,child=local,config=config,
                             controls=controls,rule=rule)

    compiled = jax.jit(predict,static_argnums=2)
    for correlated in (False, True):
        assert compiled(.65,8.,correlated).value_status[0] == Status.OK
        assert compiled(1.001,8.,correlated).value_status[0] == Status.INVALID_INPUT
        assert compiled(1.001,12.,correlated).value_status[0] == Status.OK

    def unresolved(*_args, **_kwargs):
        return total.binding_domain.BindingDomain(False,False,False,jnp.asarray(.3),jnp.asarray(jnp.nan))

    monkeypatch.setattr(total.binding_domain,'local_correlated_remnant_domain',unresolved)
    assert predict(.65,8.,True).value_status[0] == Status.UNSUPPORTED


def _stubbed_local_mb_owner(monkeypatch,pmax,initial_cutoff,binding):
    from genie_diff_scanner.models import nuclear_general as nuclear, nuclear_map, nuclear_measure

    target = nuclear.Target(12,6,True)
    choice = nuclear_map.Selection(nuclear_map.Algorithm('genie::LocalFGM','Default'),
                                  'IntegralNuclearModel')
    child = nuclear_map.resolve_child(choice,{
        'LFG-MomentumMax':pmax, 'LFG-MomentumCutOff':initial_cutoff, 'SRC-Fraction':.2,
        'LFG-MomentumDependentErmv':True, 'LFG-ForcePositiveErmv':False,
        'LFG-UseMBDistForNegativeErmv':True,'RFG-NucRemovalE@Pdg=1000060120':.02,
        'FermiMomentumTable':'Default',
    },target)
    state = com.State(jnp.zeros(3),0.,11.1748631,10.2540193,11.1916902,0.,0.,0.)
    spec = com.Spec(target,14,binding,False)
    config = total.NativeConfig(do_rpa=False,do_coulomb=False,lindhard_local=False)
    controls = total.Controls(influence_cutoff=2.)
    rule = total.Rule(2,2,2,2,2,2,8)
    table = {target.pdg:(.22,.22)}

    # The source law still has its complete support, even if every finite
    # quadrature abscissa of a candidate estimator falls in the safe core.
    monkeypatch.setattr(nuclear_measure,'conditional_rule',lambda *args,**kwargs:
        nuclear_measure.StateRule(jnp.array([.2]),jnp.array([.02]),jnp.ones(1),1.,True))
    monkeypatch.setattr(total,'angular_integral',lambda *args,**kwargs:
        total._status(jnp.asarray(1.),True))
    def calculate(energy,cutoff):
        live = nuclear_map.with_xml(child,{'LFG-MomentumCutOff':cutoff})
        return total.integral({},state,spec,energy,child=live,config=config,controls=controls,
                              rule=rule,state_table=table,lindhard_table=table)

    return jax.jit(calculate)


def test_local_mb_ordinary_owner_refuses_unsampled_reversed_tail(monkeypatch):
    fold = _stubbed_local_mb_owner(monkeypatch,1.101,1.001,'UseNuclearModel')
    wide = fold(1.,1.001)
    assert wide.value_status[0]==Status.INVALID_INPUT and jnp.isnan(wide.total)
    narrow = fold(1.,.65)
    reset = fold(3.,1.001)
    assert narrow.value_status[0]==reset.value_status[0]==Status.OK
    np.testing.assert_allclose([narrow.total,reset.total],1.,rtol=1e-14)


def test_local_mb_imaginary_proposal_is_rejected_even_before_reset_or_onshell(monkeypatch):
    fold = _stubbed_local_mb_owner(monkeypatch,6.101,5.8,'OnShell')
    for energy in (1.,3.):
        invalid = fold(energy,5.8)
        assert invalid.value_status[0]==Status.INVALID_INPUT and jnp.isnan(invalid.total)
        finite_reversed = fold(energy,1.001)
        assert finite_reversed.value_status[0]==Status.OK
        np.testing.assert_allclose(finite_reversed.total,1.,rtol=1e-14)
