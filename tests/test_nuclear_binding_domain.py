from types import SimpleNamespace

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np

from genie_diff_scanner.models import nuclear_binding_domain as domain
from genie_diff_scanner.models import nuclear_general as nuclear, nuclear_measure
from genie_diff_scanner.models import nuclear_qel_com as com, nuclear_spectral


def test_positive_histogram_tail_can_be_invalid_outside_all_gauss_nodes():
    hist = nuclear.Histogram(jnp.array([0.,.92,1.3]),jnp.array([1.,0.]),True,1.)
    support = domain.histogram_support(hist)
    assert support.valid and support.upper == .92
    rule = nuclear_measure.partitioned_histogram_rule(hist,order=2)
    spec = com.Spec(nuclear.Target(12,6,True),14,'UseGroundStateRemnant')
    state = com.State(jnp.zeros(3),.02,10.,9.1,10.,0.,0.,0.)
    assert all(com.bind(state._replace(momentum=jnp.array([0.,0.,p])),spec,.94).valid
               for p in rule.nodes)
    result = jax.jit(lambda pair: domain.independent_binding(pair,state,spec,.94))(support)
    assert result.valid and result.has_invalid_support and not result.touches_lightcone
    assert not com.bind(state._replace(momentum=jnp.array([0.,0.,.91])),spec,.94).valid


def test_exact_lightcone_endpoint_has_no_open_invalid_interval():
    spec = com.Spec(nuclear.Target(2,1,True),14,'UseGroundStateRemnant')
    state = com.State(jnp.zeros(3),.02,2.,1.,2.,0.,0.,0.)
    def check(upper):
        return domain.independent_binding(domain.MomentumSupport(upper,True),state,spec,1.)
    tied = jax.jit(check)(.75)
    assert tied.valid and tied.touches_lightcone and not tied.has_invalid_support
    assert not check(.749).has_invalid_support
    assert check(.751).has_invalid_support
    np.testing.assert_allclose(jax.grad(lambda p:check(p).lightcone_violation)(.75),1.6)


def test_valencia_bound_uses_exact_remnant_clamp_and_live_fermi_energies():
    spec = com.Spec(nuclear.Target(2,1,True),14,'ValenciaStyleQValue')
    state = com.State(jnp.zeros(3),0.,2.,1.,2.07,.12,.25,0.)
    p = jnp.linspace(0.,1.4,64)
    def check(momentum, kf):
        return domain.independent_binding(domain.MomentumSupport(momentum,True),
            state._replace(kf_final=kf),spec,.94)
    result = jax.jit(jax.vmap(check,in_axes=(0,None)))(p,.25)
    truth = jax.vmap(lambda x: com.bind(
        state._replace(momentum=jnp.array([0.,0.,x])),spec,.94).valid)(p)
    np.testing.assert_array_equal(~result.has_invalid_support,truth)
    assert np.all(np.diff(result.lightcone_violation)>0)
    assert abs(jax.grad(lambda kf:check(.02,kf).lightcone_violation)(.25))>0.1


def test_spectral_momentum_support_uses_active_cells_even_if_right_density_zero():
    child = SimpleNamespace(selection=SimpleNamespace(
        algorithm=SimpleNamespace(name='genie::SpectralFunc')))
    grid = nuclear_spectral.Grid(jnp.array([.1,.5,.8]),
        jnp.array([.01,.2]),jnp.array([[1.,0.],[0.,0.],[0.,0.]]),jnp.array([[False],[True]]))
    support = domain.momentum_support(child,assets=grid)
    assert support.valid and support.upper == .5


def test_local_constant_radial_support_detects_positive_widened_src_tail():
    target = nuclear.Target(12,6,True)
    spec = com.Spec(target,14,'UseNuclearModel')
    state = com.State(jnp.zeros(3),.02,11.17486,10.25,11.19,0.,0.,0.)
    policy = SimpleNamespace(algorithm=SimpleNamespace(name='genie::LocalFGM'))
    flags = dict(momentum_dependent=False,force_positive=False,use_mb=False)
    histogram = nuclear.HistogramSpec.at(1.101)
    params = nuclear.LocalParameters(1.101,1.001,.2)

    def all_support(parameters):
        child = SimpleNamespace(target=target,selection=policy,flags=flags,spec=histogram,
                                parameters=SimpleNamespace(momentum=parameters,removal=.02))
        support = domain.local_constant_momentum_support(child,9.)
        return domain.independent_binding(support,state,spec,.939565413)

    fn=jax.jit(all_support)
    broad=fn(params)
    assert broad.valid and broad.has_invalid_support and broad.upper_momentum>.99
    core=fn(params._replace(src_fraction=0.))
    assert core.valid and not core.has_invalid_support and core.upper_momentum<.3


def test_local_constant_fixed_support_retains_empty_atom_and_positive_policy():
    target=nuclear.Target(12,6,True)
    algorithm=SimpleNamespace(name='genie::LocalFGM')
    def query(radius,removal,force_positive):
        child=SimpleNamespace(target=target,selection=SimpleNamespace(algorithm=algorithm),
            flags=dict(momentum_dependent=False,force_positive=force_positive,use_mb=False),
            spec=nuclear.HistogramSpec.at(1.),
            parameters=SimpleNamespace(momentum=nuclear.LocalParameters(),removal=removal))
        return domain.momentum_support(child,radius=radius)
    assert query(0.,.02,False).upper>0.
    atom=jax.jit(query,static_argnums=2)(9.,.02,True)
    assert atom.valid and atom.upper==0.
    assert not query(9.,-.02,True).valid
    assert query(9.,-.02,False).valid
    assert not query(-1.,.02,False).valid


def test_local_correlated_radial_domain_tracks_force_positive_and_empty_radii():
    target = nuclear.Target(12,6,True)
    algorithm = SimpleNamespace(name='genie::LocalFGM')
    histogram = nuclear.HistogramSpec.at(1.101)
    momentum = nuclear.LocalParameters(1.101,1.001,.2)
    ma, mi = 11.17486, .939565413

    def query(removal, force_positive):
        child = SimpleNamespace(target=target, selection=SimpleNamespace(algorithm=algorithm),
            flags=dict(momentum_dependent=True,force_positive=force_positive,use_mb=force_positive),
            spec=histogram,parameters=SimpleNamespace(momentum=momentum,removal=removal))
        return domain.local_correlated_remnant_domain(child,9.,ma,mi)

    check = jax.jit(query,static_argnums=1)
    broad = check(.4,False)
    assert broad.valid and broad.has_invalid_support and broad.upper_momentum>.99
    direct_p = .96
    radius = 1.3
    kf = nuclear.local_fermi_momentum(radius,target)
    assert nuclear.bin_probability(nuclear.local_histogram(momentum,kf,histogram),direct_p)>0.
    removal = nuclear.local_removal_energy(direct_p,kf,mi,.4,momentum_dependent=True)
    state = com.State(jnp.array([0.,0.,direct_p]),removal,ma,10.25,11.19,0.,0.,0.)
    assert not com.bind(state,com.Spec(target,14,'UseNuclearModel'),mi).valid
    unrestricted = check(.02,False)
    assert unrestricted.valid and not unrestricted.has_invalid_support
    conditioned = check(.02,True)
    assert conditioned.valid and not conditioned.has_invalid_support
    assert 0.<conditioned.upper_momentum<.4
    assert not check(-.01,True).valid


def test_correlated_short_radial_range_uses_the_native_fixed_fermi_support():
    target = nuclear.Target(12,6,True)
    algorithm = SimpleNamespace(name='genie::LocalFGM')
    histogram = nuclear.HistogramSpec.at(1.)
    momentum = nuclear.LocalParameters(1.,-.001,.2)
    child = SimpleNamespace(target=target, selection=SimpleNamespace(algorithm=algorithm),
        flags=dict(momentum_dependent=True,force_positive=True,use_mb=False),
        spec=histogram,parameters=SimpleNamespace(momentum=momentum,removal=.02))
    kf = nuclear.local_fermi_momentum(0.,target)
    assert nuclear.local_fermi_momentum(1e-12,target)==kf
    maximum = domain.histogram_support(nuclear.local_histogram(momentum,kf,histogram)).upper
    result = jax.jit(lambda end:domain.local_correlated_remnant_domain(
        child,end,11.17486,.939565413))(1e-12)
    assert result.valid and not result.has_invalid_support
    np.testing.assert_allclose(result.upper_momentum,maximum,rtol=3e-15)


def test_native_local_zero_and_positive_overflow_are_not_finite_empty_atoms():
    from pathlib import Path
    import json

    root = Path(__file__).resolve().parents[1]
    evidence = root/'audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves'
    witness = evidence/'nieves-local-zero-fermi-native-v2/summary.json'
    rows = json.loads(witness.read_text())['observations']
    choices = [next(row for row in rows if row['probe']==14 and row['radius']==radius)
               for radius in (45.,45.4,46.8)]
    p = nuclear.LocalParameters(1.,.6537,0.)
    histogram = nuclear.HistogramSpec.at(1.)

    def observe(kf):
        shape = nuclear.local_histogram(p,kf,histogram)
        empty = nuclear.local_empty_histogram(p,kf,histogram)
        return shape.normalization,shape.valid,empty

    observed = jax.jit(jax.vmap(observe))(jnp.asarray([row['kf'] for row in choices]))
    norm,valid,empty = map(np.asarray,observed)
    np.testing.assert_array_equal(np.isfinite(norm),[row['hist_norm_finite'] for row in choices])
    np.testing.assert_array_equal(valid,[False,False,False])
    np.testing.assert_array_equal(empty,[row['state_zero'] for row in choices])


def test_local_first_bin_overflow_matches_the_linked_adjacent_floats():
    # The linked histogram returns NaN below this kF and a zero-momentum
    # atom at and above it for the stock SRC=0 profile.
    first = float.fromhex('0x1.250bfe1b082f6p-341')
    kf = jnp.array([np.nextafter(first, 0.), first, np.nextafter(first, np.inf)])
    params = nuclear.LocalParameters(1., .6537, 0.)
    spec = nuclear.HistogramSpec.at(1.)
    finite, empty = jax.jit(jax.vmap(lambda k: (
        nuclear.local_histogram_arithmetic_valid(k), nuclear.local_empty_histogram(params, k, spec))))(kf)
    np.testing.assert_array_equal(finite, [False, True, True])
    np.testing.assert_array_equal(empty, finite)


def test_local_mb_joint_domain_brackets_reversed_interval_and_original_branch():
    from genie_diff_scanner.models import nuclear_local_mb as mb

    target = nuclear.Target(12,6,True)
    algorithm = SimpleNamespace(name='genie::LocalFGM')
    histogram = nuclear.HistogramSpec.at(1.101)
    ma,mi = 11.17486,.939565413
    spec = com.Spec(target,14,'UseNuclearModel')

    def query(removal, cutoff, dependent):
        child = SimpleNamespace(target=target,selection=SimpleNamespace(algorithm=algorithm),
            flags=dict(momentum_dependent=dependent,force_positive=False,use_mb=True),
            spec=histogram,parameters=SimpleNamespace(
                momentum=nuclear.LocalParameters(1.101,cutoff,.2),removal=removal,
                src_removal_center=.04,src_removal_sigma=.06))
        return domain.local_mb_remnant_domain(child,9.,ma,mi)

    checked = jax.jit(query,static_argnums=2)
    for dependent in (False,True):
        narrow = checked(-.02,.65,dependent)
        assert narrow.valid and not narrow.has_invalid_support
        wide = checked(-.02,1.001,dependent)
        assert wide.valid and wide.has_invalid_support
        assert wide.upper_momentum>.99
        # A positive original-removal branch can be invalid independently
        # of the negative branch's replacement support.
        nonnegative = checked(.4,.78,dependent)
        assert nonnegative.valid and nonnegative.has_invalid_support

    for p,expected in ((.65,True),(.95,False)):
        interval_end = mb.upper_limit(ma,mi,p)
        state = com.State(jnp.array([0.,0.,p]),interval_end/2,ma,10.25,11.19,0.,0.,0.)
        assert (interval_end>0.)==expected
        assert com.bind(state,spec,mi).valid==expected


def test_local_mb_generation_rejects_nonreal_endpoint_but_retains_finite_reversal():
    target=nuclear.Target(12,6,True)
    algorithm=SimpleNamespace(name='genie::LocalFGM')
    ma,mi=11.1748631,.939565413

    def query(cutoff, dependent, held, nucleus_mass=ma):
        child=SimpleNamespace(target=target,selection=SimpleNamespace(algorithm=algorithm),
            flags=dict(momentum_dependent=dependent,force_positive=False,use_mb=True),
            spec=nuclear.HistogramSpec.at(6.101),parameters=SimpleNamespace(
                momentum=nuclear.LocalParameters(6.101,cutoff,.2),removal=.02,
                src_removal_center=.120,src_removal_sigma=.100))
        region = {'radius': 1.3} if held else {'radius_end': 9.}
        return domain.local_mb_proposal_domain(child,nucleus_mass,mi,**region)

    checked=jax.jit(query,static_argnums=(1,2))
    for held in (False,True):
        reversed_interval=checked(1.001,True,held)
        assert reversed_interval.valid and not reversed_interval.has_nonreal_support
        assert reversed_interval.upper_negative_momentum>.9
        nonreal=checked(5.8,True,held)
        assert nonreal.valid and nonreal.has_nonreal_support
        assert nonreal.upper_negative_momentum>ma/2
        inactive=checked(5.8,False,held)
        assert inactive.valid and not inactive.has_nonreal_support
        assert inactive.upper_negative_momentum==0.
        contact=checked(1.001,True,held,2*reversed_interval.upper_negative_momentum)
        assert contact.valid and contact.touches_proposal_edge and not contact.has_nonreal_support


def test_local_ground_binding_sees_the_whole_generated_momentum_law():
    target=nuclear.Target(12,6,True)
    algorithm=SimpleNamespace(name='genie::LocalFGM')
    ma,mi=11.1748631,.939565413
    state=com.State(jnp.zeros(3),0.,ma,10.25,11.19,0.,0.,0.)
    spec=com.Spec(target,14,'UseGroundStateRemnant')

    def query(end,force,dependent,cutoff,held=False):
        child=SimpleNamespace(target=target,selection=SimpleNamespace(algorithm=algorithm),
            flags=dict(momentum_dependent=dependent,force_positive=force,use_mb=True),
            spec=nuclear.HistogramSpec.at(1.101),parameters=SimpleNamespace(
                momentum=nuclear.LocalParameters(1.101,cutoff,.2),removal=.02,
                src_removal_sigma=.100))
        support=(domain.local_generated_fixed_momentum_support(child,end,mi) if held
                 else domain.local_generated_momentum_support(child,end,mi))
        return domain.independent_binding(support,state,spec,mi)

    checked=jax.jit(query,static_argnames=('force','dependent','held'))
    wide=checked(9.,False,True,1.001)
    assert wide.valid and wide.has_invalid_support and wide.upper_momentum>.99
    narrow=checked(9.,False,True,.65)
    assert narrow.valid and not narrow.has_invalid_support
    capped=checked(9.,True,True,1.001)
    assert capped.valid and not capped.has_invalid_support
    _,peak=domain._local_fermi_range(target,9.,.19732698040000002)
    np.testing.assert_allclose(capped.upper_momentum,
        nuclear.positive_removal_cap(peak,mi,.02),rtol=3e-15)
    constant=checked(9.,True,False,1.001)
    assert constant.valid and constant.has_invalid_support
    np.testing.assert_allclose(constant.upper_momentum,wide.upper_momentum,rtol=3e-15)

    fixed=checked(1.3,True,True,1.001,held=True)
    assert fixed.valid and not fixed.has_invalid_support
    kf=nuclear.local_fermi_momentum(1.3,target)
    np.testing.assert_allclose(fixed.upper_momentum,nuclear.positive_removal_cap(kf,mi,.02),
                               rtol=3e-15)
    assert fixed.upper_momentum < capped.upper_momentum


def test_local_valencia_certificate_preserves_species_and_force_positive_coupling():
    algo=SimpleNamespace(name='genie::LocalFGM')
    mi=.938272081
    hbarc=.19732698040000002

    def query(target, force, isobar, ma, held=False):
        child=SimpleNamespace(target=target,selection=SimpleNamespace(algorithm=algo),
            flags=dict(momentum_dependent=True,force_positive=force,use_mb=False),
            spec=nuclear.HistogramSpec.at(1.101),parameters=SimpleNamespace(
                momentum=nuclear.LocalParameters(1.101,1.001,.2),removal=.02,
                src_removal_sigma=.100))
        if held:
            return domain.local_valencia_fixed_binding_domain(child,1.3,ma,isobar,mi)
        return domain.local_valencia_binding_domain(child,9.,ma,isobar,mi)

    inspect=jax.jit(query,static_argnames=('target','force','held'))
    symmetric=nuclear.Target(12,6,False)
    normal=inspect(symmetric,True,11.18,11.17486)
    assert normal.valid and not normal.has_invalid_support
    fake_state=com.State(jnp.zeros(3),0.,11.17486,0.,11.18,0.,0.,0.)
    analytic=domain.independent_binding(domain.MomentumSupport(normal.upper_momentum,jnp.asarray(True)),
        fake_state,com.Spec(symmetric,-14,'ValenciaStyleQValue'),mi)
    np.testing.assert_allclose(normal.lightcone_violation,analytic.lightcone_violation,atol=2e-15)

    isotope=nuclear.Target(56,26,False)
    regular=inspect(isotope,False,52.1,52.09)
    assert regular.valid and not regular.has_invalid_support
    wide=inspect(isotope,False,53.1,52.09)
    assert wide.valid and wide.has_invalid_support
    constrained=inspect(isotope,True,52.1,52.09)
    assert constrained.valid and not constrained.has_invalid_support
    assert constrained.upper_momentum < regular.upper_momentum
    kf=nuclear.local_fermi_momentum(1.3,isotope,hbarc=hbarc)
    kff=nuclear.local_fermi_momentum(1.3,isotope,hbarc=hbarc,neutron=True)
    assert kff > kf
    state=com.State(jnp.array([0.,0.,.98]),0.,52.09,0.,53.1,kf,kff,0.)
    assert not com.bind(state,com.Spec(isotope,-14,'ValenciaStyleQValue'),mi).valid

    fixed=inspect(isotope,True,52.1,52.09,held=True)
    assert fixed.valid and not fixed.has_invalid_support
    state=state._replace(isobar_mass=52.1)
    analytic=domain.independent_binding(domain.MomentumSupport(fixed.upper_momentum,jnp.asarray(True)),
        state,com.Spec(isotope,-14,'ValenciaStyleQValue'),mi)
    np.testing.assert_allclose(fixed.lightcone_violation,analytic.lightcone_violation,atol=1e-14)



def test_zero_momentum_atom_at_exact_lightcone_is_native_invalid_support():
    target=nuclear.Target(12,6,True)
    ma=11.17
    atom=domain.MomentumSupport(jnp.asarray(0.),jnp.asarray(True))
    state=com.State(jnp.zeros(3),0.,ma,ma,11.19,0.,0.,0.)
    spec=com.Spec(target,14,'UseGroundStateRemnant')
    checked=jax.jit(lambda q:domain.independent_binding(atom,q,spec,.939565413))(state)
    assert checked.valid and checked.has_invalid_support and not checked.touches_lightcone
    assert not com.bind(state,spec,.939565413).valid


def test_asymmetric_valencia_positive_cap_uses_attainable_bin_contacts():
    mi=.938272081;avg=(.938272081+.939565413)/2;ma=52.09
    for neutron in (False,True):
        target=nuclear.Target(56,26,neutron)
        ratio=((target.a-target.count)/target.count)**(1/3)
        for removal in (.02,.1):
            child=SimpleNamespace(target=target,
                selection=SimpleNamespace(algorithm=SimpleNamespace(name='genie::LocalFGM')),
                flags=dict(momentum_dependent=True,force_positive=True,use_mb=False),
                spec=nuclear.HistogramSpec.at(1.101),parameters=SimpleNamespace(
                    momentum=nuclear.LocalParameters(1.101,1.001,.2),removal=removal,src_removal_sigma=.1))
            lo,hi=domain._local_fermi_range(target,9.,.19732698040000002)
            pmax=nuclear.positive_removal_cap(hi,mi,removal)
            gap=lambda k:(ratio*ratio-1)*k*k/(jnp.hypot(avg,ratio*k)+jnp.hypot(avg,k))
            isobar=ma+jnp.hypot(mi,pmax)-pmax+gap(hi)-1e-5
            query=jax.jit(lambda iso:domain.local_valencia_binding_domain(child,9.,ma,iso,mi))
            safe=query(isobar);bad=query(isobar+2e-5)
            assert safe.valid and not safe.has_invalid_support
            assert bad.valid and bad.has_invalid_support
            # Independent direct native binding formula on the actual cap;
            # the old low-k/high-p enclosing corner was not attainable.
            ks=jnp.linspace(lo,hi,10001)
            ps=nuclear.positive_removal_cap(ks,mi,removal)
            residual=ps+jnp.maximum(jnp.abs(isobar-gap(ks)-jnp.hypot(mi,ps)),ps)-ma
            np.testing.assert_allclose(safe.lightcone_violation,jnp.max(residual),rtol=0,atol=3e-14)
            np.testing.assert_allclose(safe.lightcone_violation,-1e-5,rtol=0,atol=3e-14)


def test_local_valencia_finite_empty_atom_at_lightcone_is_invalid():
    child=SimpleNamespace(target=nuclear.Target(12,6,True),
        selection=SimpleNamespace(algorithm=SimpleNamespace(name='genie::LocalFGM')),
        flags=dict(momentum_dependent=False,force_positive=False,use_mb=False),
        spec=nuclear.HistogramSpec.at(1.),parameters=SimpleNamespace(
            momentum=nuclear.LocalParameters(1.,.65,0.),removal=.02,src_removal_sigma=.1))
    result=jax.jit(lambda:domain.local_valencia_fixed_binding_domain(child,9.,2.,3.,1.))()
    assert result.valid and result.upper_momentum==0.
    assert result.has_invalid_support and not result.touches_lightcone
