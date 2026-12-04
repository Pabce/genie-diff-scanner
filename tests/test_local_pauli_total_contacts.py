"""Exact source-face and live-contact AD checks for the total momentum split."""
import jax
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models.elastic_outgoing import ground_remnant_pauli_total_momentum_joins as contacts
jax.config.update('jax_enable_x64',True)


def test_source_faces_and_energy_zero_opening():
    beam,ma,mr,mass,floor=1.2,11.1748631,10.2540193,.93956542052,1e-4
    for kf in [.05,.15,.25,.4]:
        values=np.asarray(contacts(beam,ma,mr,mass,kf,floor))
        ef=np.hypot(mass,kf)
        assert values.shape==(5,) and np.all(np.isfinite(values))
        for index,p in enumerate(values[:4]):
            if p==0.:continue
            remnant=np.hypot(mr,p);hit=ma-remnant
            q=floor if index%2==0 else 4*beam*(beam+hit-ef)
            a=-q-mass*mass-ma*ma-mr*mr+2*ef*ma
            residual=(a+2*(ma-ef)*remnant)**2-4*kf*kf*p*p
            assert abs(residual)<2e-10,(kf,index,p,residual)
        endpoint=values[-1]
        np.testing.assert_allclose(ma-np.hypot(mr,endpoint)+beam,ef,rtol=2e-14)


def test_live_fermi_contact_forward_reverse_and_two_steps():
    fn=lambda k:contacts(1.2,11.1748631,10.2540193,.93956542052,k,1e-4)
    point=jnp.asarray(.2)
    forward=np.asarray(jax.jacfwd(fn)(point));reverse=np.asarray(jax.jacrev(fn)(point))
    np.testing.assert_allclose(forward,reverse,rtol=2e-12,atol=2e-12)
    for step in [1e-6,3e-7]:
        fd=np.asarray((fn(point+step)-fn(point-step))/(2*step))
        np.testing.assert_allclose(fd,forward,rtol=2e-5,atol=2e-7)


def test_on_shell_pauli_faces_and_linear_backward_limit():
    from scipy.optimize import brentq
    from genie_diff_scanner.models.elastic_outgoing import on_shell_pauli_total_momentum_joins

    mi=mf=.939565413
    kf=.21
    ef=np.hypot(mf,kf)
    for beam in [1.2,(ef-kf)/2,(ef-kf)/2+1e-9]:
        actual=np.asarray(on_shell_pauli_total_momentum_joins(beam,mi,mf,kf,1e-4))[:-1]
        grid=np.linspace(0.,.72,401)
        expected=[]
        for offset,floor in ((0.,1e-4),(2*beam,0.)):
            for sign in (-1,1):
                def surface(p):
                    return (np.hypot(mi,p)-ef+offset)**2+floor-(p+sign*kf)**2
                values=surface(grid)
                for i in np.flatnonzero(np.signbit(values[1:])!=np.signbit(values[:-1])):
                    expected.append(brentq(surface,grid[i],grid[i+1]))
        np.testing.assert_allclose(sorted(actual[(actual>0.) & (actual<.72)]),sorted(expected),
                                   rtol=3e-9,atol=2e-12)


def test_constant_removal_replacement_uses_the_resolved_target_source():
    from types import SimpleNamespace
    from genie_diff_scanner.models import nuclear_elastic_fold as fold, nuclear_general as nuclear
    from genie_diff_scanner.models import nuclear_map as mapping

    registry = {
        'FermiMomentumTable': 'SuSA',
        'LFG-MomentumCutOff': .65,
        'LFG-MomentumDependentErmv': False,
        'LFG-ForcePositiveErmv': False,
        'LFG-UseMBDistForNegativeErmv': True,
    }
    selected = mapping.Selection(mapping.Algorithm('genie::LocalFGM', 'Default'), 'NuclearModel')
    profile = SimpleNamespace(assume_free=True, elastic_model=None, lepton_mass=0.)

    def accepts(target, extra):
        child = mapping.resolve_child(selected, {**registry, **extra}, target, global_fermi_table='SuSA')
        return fold.local_massless_pauli_total(child, profile, 'density', True, False, True)

    carbon = nuclear.Target(12, 6, True)
    hydrogen4 = nuclear.Target(4, 1, True)
    assert nuclear.binding_energy_per_nucleon(carbon) > 0.
    assert nuclear.binding_energy_per_nucleon(hydrogen4) < 0.
    assert accepts(carbon, {})
    assert not accepts(hydrogen4, {})
    # Native same-charge XML lookup freezes the selected key and clamps its value at zero.
    assert accepts(hydrogen4, {'RFG-NucRemovalE@Pdg=1000010020': -.02})
    assert not accepts(carbon, {'LFG-MomentumDependentErmv': True})
    assert accepts(carbon, {'LFG-MomentumDependentErmv': True, 'LFG-ForcePositiveErmv': True})


def test_massless_local_pauli_totals_reach_each_binding_response():
    from genie_diff_scanner.models import nuclear_elastic, nuclear_elastic_fold as fold
    from genie_diff_scanner.models import nuclear_general as nuclear, nuclear_map as mapping

    target = nuclear.Target(12, 6, True)
    selected = mapping.Selection(mapping.Algorithm('genie::LocalFGM', 'Default'), 'NuclearModel')
    base = {'FermiMomentumTable': 'SuSA', 'LFG-MomentumMax': .2955,
            'LFG-MomentumCutOff': .29137, 'SRC-Fraction': .18,
            'LFG-UseMBDistForNegativeErmv': False, 'RFG-NucRemovalE@Pdg=1000060120': .02}
    profile = nuclear_elastic.Profile(target, 14, 'none', .939565413, 0., 1e-4, 1.16639e-5, assume_free=True)
    medium = fold.Medium(11.1748631, 10.2540193, .938272081, 1.8756)
    parameters = dict(WeinbergAngle=.50, **{'EL-Axial-Eta': .12, 'QEL-FA0': -1.267,
        'QEL-Ma': .99, 'QEL-Mv': .84, 'AnomMagnMoment-P': 2.793, 'AnomMagnMoment-N': -1.913})

    for on_shell, kinetic, correlated in [(False, False, False), (True, False, False),
                                           (False, True, False), (False, True, True)]:
        registry = {**base, 'LFG-MomentumDependentErmv': correlated, 'LFG-ForcePositiveErmv': correlated}
        child = mapping.resolve_child(selected, registry, target, global_fermi_table='SuSA')
        result = fold.expectation(parameters, .20, profile, child, medium,
            rule=fold.Rule(2, 2, 2, 6, 2), method='uniform_volume',
            keep_on_shell=on_shell, momentum_dependent=kinetic,
            pauli_momentum=lambda radius: nuclear.local_fermi_momentum(radius, target))
        assert np.isfinite(result.total) and result.total > 0.


def test_rounded_open_transfer_node_preserves_value_and_true_boundaries():
    from genie_diff_scanner.core.contracts import Status
    from genie_diff_scanner.models import elastic_outgoing, nuclear_elastic, nuclear_general
    from genie_diff_scanner.numerics.moving_boundary import gauss_legendre

    radius, kf = 2.494922277251332, .19445584163706642
    p, hit_energy, cosine = .21271143850950347, .933050832300821, -.8873371013511092
    mass, beam, floor = .939565413, .20, 1e-4
    target = nuclear_general.Target(12, 6, True)
    profile = nuclear_elastic.Profile(target, 14, 'none', mass, 0., floor, 1.16639e-5, assume_free=True)
    rates = dict(WeinbergAngle=.501716712132, **{'EL-Axial-Eta': .12, 'QEL-FA0': -1.267,
        'QEL-Ma': .99, 'QEL-Mv': .84, 'AnomMagnMoment-P': 2.793, 'AnomMagnMoment-N': -1.913042})
    hit = jnp.asarray([p*np.sqrt(1.-cosine**2), 0., p*cosine, hit_energy])
    state = nuclear_elastic.from_lab(beam, hit, radius, lepton_mass=0.)
    geometry = elastic_outgoing.geometry(beam, hit, 0., 0., mass)
    ceiling = beam + hit_energy - np.hypot(mass, kf)
    rule = gauss_legendre(36)
    qlo,qhi = geometry.q2_bounds
    joins = geometry.energy_bin_joins(0., ceiling)
    options = dict(lower=qlo, upper=qhi, projection=lambda q: geometry.energy_bin_fraction(q, 0., ceiling),
                   projection_joins=joins)

    ordinary = jax.jit(lambda: nuclear_elastic.integral(rates,state,profile,rule,**options))()
    opened = jax.jit(lambda: nuclear_elastic.integral(
        rates,state,profile,rule,open_kinematic_quadrature=True,**options))()
    assert ordinary.value_status == opened.value_status == Status.OK
    assert ordinary.gradient_status == Status.UNDEFINED_DERIVATIVE
    assert opened.gradient_status == Status.OK
    assert ordinary.value == opened.value
    upper = nuclear_elastic.limits(state,profile)[1]
    assert nuclear_elastic.differential(rates,state,upper,profile).gradient_status == Status.UNDEFINED_DERIVATIVE
    genuine_contact = nuclear_elastic.integral(rates,state,profile,rule,lower=upper,upper=upper,
                                              open_kinematic_quadrature=True)
    assert genuine_contact.gradient_status == Status.UNDEFINED_DERIVATIVE
