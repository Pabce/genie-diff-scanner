"""Contracts for live source-specific nuclear state integration."""
from dataclasses import replace
from pathlib import Path
from genie_diff_scanner.genie_paths import genie_data_root
import json

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.models import nuclear_general as n, nuclear_map as mapping
from genie_diff_scanner.models import nuclear_measure as measure
from genie_diff_scanner.models import nuclear_effective as effective
from genie_diff_scanner.models import nuclear_spectral1d as sf1d
from genie_diff_scanner.models import nuclear_spectral1d_sampler as sampler
from genie_diff_scanner.models import nuclear_spectral as spectral
from genie_diff_scanner.models import nuclear_radial as radial
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre

ROOT = Path(__file__).resolve().parents[1]
DATA = genie_data_root()/'evgen/nucl/spectral_functions'


@pytest.mark.parametrize('target',[n.Target(12,6),n.Target(56,26)])
@pytest.mark.parametrize('r0',[.08,1.4])
def test_gaussian_vertex_preserves_accepted_measure_and_live_moments(target,r0):
    reference=measure.vertex_rule(r0,target,order=192)
    compressed=measure.gaussian_vertex_rule(r0,target,order=8,moment_order=128)
    assert compressed.valid and reference.valid
    np.testing.assert_allclose(compressed.normalization,reference.normalization,rtol=3e-13)
    for degree in (0,1,2,4,8):
        np.testing.assert_allclose(compressed.weights@compressed.radius**degree,
                                  reference.weights@reference.radius**degree,rtol=3e-12,atol=1e-20)
    def first(value):
        rule=measure.gaussian_vertex_rule(value,target,order=8,moment_order=128)
        return rule.weights@rule.radius
    step=1e-5*max(r0,.1)
    np.testing.assert_allclose(jax.grad(first)(r0),(first(r0+step)-first(r0-step))/(2*step),rtol=2e-5,atol=2e-9)


@pytest.mark.parametrize('a,z,label,ma',[(12,6,'12c',11.1748631),(56,26,'56fe',52.0898)])
def test_sf1d_full_binding_support_distinguishes_correlated_invalid_tail(a,z,label,ma):
    prepared=sampler.prepare(sf1d.load(DATA/f'benhar-sf1dk-{label}.data',
                                      DATA/f'benhar-sf1dw-{label}.data',n.Target(a,z)))
    parameters=sf1d.Parameters(.6537,.0317)
    default=sampler.remnant_binding_domain(prepared,parameters,sf1d.Spec(True,False),ma,.939565413)
    assert default.valid and default.certified and not default.has_spacelike_support
    full=sampler.remnant_binding_domain(prepared,parameters,sf1d.Spec(False,False),ma,.939565413)
    assert full.valid and full.certified and full.has_spacelike_support
    assert full.upper_momentum==pytest.approx(.79)
    constant=sampler.remnant_binding_domain(prepared,parameters,sf1d.Spec(False,True),ma,.939565413)
    assert constant.valid and constant.certified and not constant.has_spacelike_support
    def residual(cutoff):
        return sampler.remnant_binding_domain(prepared,sf1d.Parameters(cutoff,.0317),
            sf1d.Spec(True,False),ma,.939565413).maximum_violation
    for step in (1e-5,3e-6):
        np.testing.assert_allclose(jax.grad(residual)(.6537),
            (residual(.6537+step)-residual(.6537-step))/(2*step),rtol=3e-8)


@pytest.mark.parametrize('a,z,label',[(12,6,'12c'),(56,26,'56fe')])
@pytest.mark.parametrize('coordinate,indices',[('momentum',(0,1,3)),('removal',(0,2,4))])
def test_spectral_marginal_preserves_native_joint_moments(a,z,label,coordinate,indices):
    directory=ROOT/'audit/full-port-execution-2026-10-31/nuclear-spectral/qualification-v1'
    grid=spectral.load(DATA/f'benhar-sf-{label}.data',directory/f'topology-{a}.json',n.Target(a,z))
    native=json.loads((directory/f'{a}.json').read_text())['raw_moments']
    for order in (3,8):
        rule=spectral.marginal_rule(grid,coordinate=coordinate,order=order)
        assert rule.valid
        np.testing.assert_allclose(rule.normalization,native[0],rtol=3e-13)
        observed=jnp.stack([rule.weights@rule.nodes**k for k in (0,1,2)])
        expected=np.asarray(native)[list(indices)]/native[0]
        np.testing.assert_allclose(observed,expected,rtol=3e-13)


def test_spectral_support_keeps_positive_mass_native_invalid_region_visible():
    directory=ROOT/'audit/full-port-execution-2026-10-31/nuclear-spectral/qualification-v1'
    grid=spectral.load(DATA/'benhar-sf-12c.data',directory/'topology-12.json',n.Target(12,6))
    support=spectral.remnant_binding_support(grid,11.1748631,.939565413)
    assert support.valid and support.has_spacelike_support
    assert .006853 < support.spacelike_probability_lower_bound < .03
    # An interior supported restriction checks the converse without assigning
    # that artificial restriction to any production nuclear configuration.
    interior=spectral.Grid(grid.momentum[:12],grid.removal[:12],grid.density[:12,:12],
                           grid.diagonals[:11,:11])
    safe=spectral.remnant_binding_support(interior,11.1748631,.939565413)
    assert safe.valid and not safe.has_spacelike_support
    assert safe.spacelike_probability_lower_bound == 0


def child(name, registry, target=n.Target(12, 6)):
    return mapping.resolve_child(mapping.Selection(mapping.Algorithm('genie::'+name, 'Default'),
        'NuclearModel'), dict(FermiMomentumTable='Default', **registry), target)


def local(**changes):
    reg = {'LFG-MomentumMax': 1.0005, 'LFG-MomentumCutOff': .65,
           'SRC-Fraction': .2, 'LFG-MomentumDependentErmv': True,
           'LFG-ForcePositiveErmv': True, 'RFG-NucRemovalE@Pdg=1000060120': .025}
    return child('LocalFGM', dict(reg, **changes))


def test_br_normalization_moment_and_live_binding():
    c = child('FGMBodekRitchie', {'MomentumMax': 4.0005, 'RFG-MomentumCutOff': .65,
              'RFG-UseParametrization': True, 'RFG-NucRemovalE@Pdg=1000060120': .03})
    r = measure.conditional_rule(c, 1., mass=.938, order=8)
    assert r.valid
    hist = n.br_histogram(c.parameters.momentum, n.parameterized_fermi_momentum(c.target), c.spec)
    np.testing.assert_allclose([r.weights.sum(), r.weights@r.momentum**2],
                              [1., n.momentum_moment(hist, 2)], rtol=2e-13)
    def observed(removal):
        rr = measure.conditional_rule(replace(c, parameters=c.parameters._replace(removal=removal)),
                                      1., mass=.938, order=8)
        return rr.weights@rr.removal
    assert jax.grad(observed)(.03) == pytest.approx(1., abs=2e-14)


def test_response_splits_preserve_native_histogram_mass_and_boundary_derivatives():
    p=n.BRParameters(4.0005,.65037)
    histogram=n.br_histogram(p,.221,n.HistogramSpec.at(float(p.pmax)))
    def moments(edge):
        rule=measure.partitioned_histogram_rule(histogram,boundaries=jnp.array([0.,edge,.4]),order=5)
        return jnp.array([rule.weights.sum(),rule.weights@rule.nodes**2])
    np.testing.assert_allclose(moments(.23),[1.,n.momentum_moment(histogram,2)],rtol=3e-13)
    np.testing.assert_allclose(jax.jacfwd(moments)(.23),0.,atol=3e-13)


def test_narrow_response_piece_keeps_inactive_bin_tangents_finite():
    p=n.BRParameters(4.0005,.65037)
    histogram=n.br_histogram(p,.221,n.HistogramSpec.at(float(p.pmax)))
    def second(edge):
        rule=measure.partitioned_histogram_rule(histogram,boundaries=jnp.array([edge,.1]),order=48)
        return rule.weights@rule.nodes**2
    value,derivative=jax.jit(jax.value_and_grad(second))(.0012)
    assert jnp.isfinite(value) and jnp.isfinite(derivative)
    np.testing.assert_allclose(value,n.momentum_moment(histogram,2),rtol=2e-12)
    np.testing.assert_allclose(derivative,0.,atol=3e-12)


def test_xml_rebind_rebuilds_measure_and_preserves_original_configuration():
    original=child('FGMBodekRitchie',{'MomentumMax':4.0005,'RFG-MomentumCutOff':.65037,
        'RFG-UseParametrization':True})
    def value(pmax):
        updated=mapping.with_xml(original,{'MomentumMax':pmax})
        rule=measure.conditional_rule(updated,1.,mass=.939,order=8)
        return rule.weights@rule.momentum**2
    nominal=float(original.parameters.momentum.pmax)
    ad=jax.grad(value)(nominal)
    for step in (2e-6,6e-7):
        np.testing.assert_allclose(ad,(value(nominal+step)-value(nominal-step))/(2*step),rtol=3e-6,atol=1e-9)
    assert abs(ad)>1e-7
    assert original.parameters.momentum.pmax==nominal
    with pytest.raises(ValueError,match='source-derived'):
        mapping.with_xml(original,{'NuclearUtils::BindEnergyPerNucleonParametrization':.02})


def test_local_positive_conditioning_is_at_fixed_radius():
    c = local()
    r = measure.conditional_rule(c, 1.3, mass=.938, order=8)
    ref = radial.conditional_rule(c.parameters.momentum, radial.RadialParameters(removal=.025),
        c.target, .938, 1.3, radial.RadialSpec(c.spec, momentum_dependent=True,
        force_positive=True), gauss_legendre(5))
    assert r.valid and 0 < r.normalization < 1
    np.testing.assert_allclose(r.weights.sum(), 1., atol=2e-14)
    np.testing.assert_allclose(r.weights@r.momentum**2, ref.weights@ref.momentum**2, rtol=2e-13)
    assert np.min(r.removal) >= 0


def test_empty_outer_local_histogram_cannot_become_zero_cross_section():
    c = local(**{'SRC-Fraction': 0.})
    r = measure.conditional_rule(c, 8., mass=.938, order=8,
                                 profile='native_public_probability')
    assert not r.valid and np.all(np.isnan(r.weights))


@pytest.mark.parametrize('correlated', [False, True])
def test_empty_local_accepted_sampler_matches_native_zero_atom(correlated):
    c = local(**{'SRC-Fraction': 0., 'LFG-MomentumDependentErmv': correlated})
    def moment(radius, offset):
        updated = replace(c, parameters=c.parameters._replace(removal=offset))
        rule = measure.conditional_rule(updated, radius, mass=.938, order=8)
        return jnp.array([rule.weights.sum(), rule.weights@rule.momentum,
                          rule.weights@rule.removal])
    value = jax.jit(moment)(8., .025)
    kf = n.local_fermi_momentum(8., c.target)
    expected = n.local_removal_energy(0., kf, .938, .025, momentum_dependent=correlated)
    np.testing.assert_allclose(value, [1., 0., expected], rtol=3e-13)
    derivative = jax.jit(jax.jacfwd(moment, argnums=1))(8., .025)
    np.testing.assert_allclose(derivative, [0., 0., 1.], atol=2e-14)
    for step in (1e-4, 3e-5):
        np.testing.assert_allclose(jax.jacfwd(moment)(8., .025),
            (moment(8.+step,.025)-moment(8.-step,.025))/(2*step), atol=2e-12)


def test_empty_local_sampler_respects_rejection_and_mb_precedence():
    c = local(**{'SRC-Fraction': 0., 'LFG-MomentumDependentErmv': False})
    c = replace(c, parameters=c.parameters._replace(removal=-.01))
    rejected = measure.conditional_rule(c, 8., mass=.938, order=5)
    assert not rejected.valid
    signed = replace(c, flags=dict(c.flags, force_positive=False, use_mb=False))
    raw = measure.conditional_rule(signed, 8., mass=.938, order=5)
    assert raw.valid and raw.weights@raw.removal == pytest.approx(-.01)
    replacement = replace(signed, flags=dict(signed.flags, use_mb=True))
    result = measure.conditional_rule(replacement, 8., mass=.938, nucleus_mass=11.1748631, order=8)
    assert result.valid and result.weights.sum() == pytest.approx(1.)
    assert result.weights@result.momentum == 0 and result.weights@result.removal > 0
    malformed = replace(signed, parameters=signed.parameters._replace(
        momentum=signed.parameters.momentum._replace(src_fraction=-1.)))
    assert not measure.conditional_rule(malformed,8.,mass=.938,order=5).valid


def test_local_radial_domain_distinguishes_public_and_accepted_state_laws():
    c=local(**{'SRC-Fraction':0.,'LFG-MomentumDependentErmv':False})
    rp=radial.RadialParameters(1.4,.025)
    rs=radial.RadialSpec(c.spec,force_positive=True)
    with pytest.raises(ValueError,match='Empty native histogram'):
        radial.derivative_domain(c.parameters.momentum,rp,c.target,.938,rs,{'pmax','r0'})
    radial.derivative_domain(c.parameters.momentum,rp,c.target,.938,rs,{'pmax','r0'},
                              measure_profile='native_accepted_state')
    with pytest.raises(ValueError,match='rejected indefinitely'):
        radial.derivative_domain(c.parameters.momentum,rp._replace(removal=-.01),c.target,.938,rs,{'r0'},
                                  measure_profile='native_accepted_state')
    with pytest.raises(ValueError,match='one-sided'):
        radial.derivative_domain(c.parameters.momentum,rp,c.target,.938,rs,{'src_fraction'},
                                  measure_profile='native_accepted_state')


def test_effective_newqel_removal_does_not_apply_fermi_mover_channel_twice():
    raw = json.loads((ROOT/'audit/full-port-execution-2026-10-31/nuclear-effective/qualification-v3/derivative-base.json').read_text())
    c = child('EffectiveSF', {k:v['value'] for k,v in raw['registry'].items() if k!='FermiMomentumTable'})
    r = measure.conditional_rule(c, 1., mass=.938, order=8)
    assert r.valid
    np.testing.assert_allclose(r.weights.sum(), 1., atol=2e-14)
    np.testing.assert_allclose(r.removal, raw['binding'], atol=1e-15)
    def observed(fraction):
        rr = measure.conditional_rule(replace(c, parameters=c.parameters._replace(fraction_1p1h=fraction)),
                                      1., mass=.938, order=8)
        return rr.weights@(rr.momentum**2 + rr.removal)
    assert jax.grad(observed)(.8) == 0
    # FermiMover's explicitly distinct channel binding remains active.
    assert jax.grad(lambda fraction: effective.channel_weights(
        c.parameters._replace(fraction_1p1h=fraction), c.spec)[0])(.8) != 0


@pytest.mark.parametrize('a,z,label', [(12,6,'12c'), (56,26,'56fe')])
def test_sf1d_accepted_normalization_matches_native_saturated_integral(a,z,label):
    assets = sf1d.load(DATA/f'benhar-sf1dk-{label}.data', DATA/f'benhar-sf1dw-{label}.data', n.Target(a,z))
    prepared = sampler.prepare(assets)
    raw = json.loads((ROOT/f'audit/full-port-execution-2026-10-31/nuclear-spectral1d/qualification-v1/{a}-c0-r0.json').read_text())
    p = sf1d.Parameters(.6537,.0317)
    r = sampler.accepted_rule(prepared,p,sf1d.Spec(False,False),gauss_legendre(5),
                              measure_profile='native_accepted_sampler')
    assert r.valid
    np.testing.assert_allclose(prepared.ceiling, raw['ceiling'], rtol=2e-14)
    np.testing.assert_allclose(r.normalization, raw['raw_moments'][6], rtol=3e-10)
    assert r.normalization < raw['raw_moments'][0]
    np.testing.assert_allclose(r.weights.sum(),1.,atol=2e-14)
    rr = sampler.accepted_rule(prepared,p,sf1d.Spec(False,False),gauss_legendre(8),
                               measure_profile='native_accepted_sampler')
    np.testing.assert_allclose([r.weights@r.momentum**2,r.weights@r.removal],
                              [rr.weights@rr.momentum**2,rr.weights@rr.removal],rtol=1e-12)


def test_sf1d_cutoff_boundary_term_and_xml_activity():
    assets = sf1d.load(DATA/'benhar-sf1dk-12c.data',DATA/'benhar-sf1dw-12c.data',n.Target(12,6))
    prepared = sampler.prepare(assets)
    def moment(cut):
        r = sampler.accepted_rule(prepared,sf1d.Parameters(cut,.03),sf1d.Spec(True,True),
                                  gauss_legendre(5),measure_profile='native_accepted_sampler')
        return r.weights@r.momentum**2
    cut=.1637
    ad=jax.jit(jax.grad(moment))(cut)
    for step in (1e-5,3e-6):
        np.testing.assert_allclose(ad,(moment(cut+step)-moment(cut-step))/(2*step),rtol=2e-7,atol=1e-10)
    assert abs(ad)>1e-3


def test_sf1d_accepted_cutoff_guard_rejects_native_joint_law_jumps():
    source=sf1d.load(DATA/'benhar-sf1dk-12c.data',DATA/'benhar-sf1dw-12c.data',n.Target(12,6))
    assets=sampler.prepare(source)
    spec=sf1d.Spec(True,True)
    end=float(source.momentum.spline.knots[-1])
    assert sampler.cutoff_boundary(assets,sf1d.Parameters(end,.03),spec)
    with pytest.raises(ValueError,match='joint-law jump'):
        sampler.derivative_domain(assets,sf1d.Parameters(end,.03),spec,['cutoff'])
    assert sampler.derivative_domain(assets,sf1d.Parameters(.1637,.03),spec,['cutoff','removal'])
    assert not sampler.cutoff_boundary(assets,sf1d.Parameters(end,.03),sf1d.Spec(False,True))


def test_isotropic_normalization_tensor_and_live_split():
    def moments(edge):
        r=measure.isotropic_rule(.3,cosine_order=5,azimuth_order=20,cosine_edges=jnp.array([edge]))
        return jnp.array([r.weights.sum(),*(r.weights@r.vectors),*(r.weights@(r.vectors**2))])
    np.testing.assert_allclose(moments(.2),[1.,0.,0.,0.,.03,.03,.03],atol=2e-14)
    np.testing.assert_allclose(jax.jacfwd(moments)(.2),0.,atol=2e-14)


def test_uniform_vertex_live_normalization_and_moving_outer_radius():
    target=n.Target(12,6)
    def moment(r0):
        r=measure.vertex_rule(r0,target,method='uniform_volume',order=5)
        return r.weights@r.radius**2
    r0=1.4
    expected=3/5*(r0*12**(1/3))**2
    np.testing.assert_allclose(moment(r0),expected,rtol=2e-14)
    np.testing.assert_allclose(jax.grad(moment)(r0),2*expected/r0,rtol=2e-14)
    assert not measure.vertex_rule(-1.,target).valid


def test_local_mb_native_profile_preserves_replacement_probability():
    c=local(**{'LFG-ForcePositiveErmv':False,'LFG-UseMBDistForNegativeErmv':True})
    r=measure.conditional_rule(c,1.3,mass=.938,nucleus_mass=11.17,order=5,replacement_order=5)
    assert r.valid
    np.testing.assert_allclose(r.weights.sum(),1.,atol=2e-13)
    assert np.all(r.removal[r.weights>0]>=0)
    with pytest.raises(ValueError,match='nucleus mass'):
        measure.conditional_rule(c,1.3,mass=.938)


def test_fresh_map_lifecycle_matches_native_fresh_objects_and_retains_old_snapshot():
    raw=json.loads((ROOT/'audit/heading-closure-6-7-8-2026-11-15/heading06-general-nuclear/map-lifecycle-v1.json').read_text())
    snapshots=[mapping.ModelMap.from_registry({k:v['value'] for k,v in reg.items()})
               for reg in raw['registries']]
    for phase,index in [('initial',0),('fresh_changed',1),('fresh_removed',2)]:
        for row in raw['rows']:
            if row['phase'] != phase:continue
            selected=snapshots[index].select(n.Target(row['a'],row['z']))
            assert selected.algorithm==mapping.Algorithm(row['algorithm'],row['configuration'])
    assert snapshots[0].select(n.Target(12,6)).algorithm.name=='genie::LocalFGM'
    assert snapshots[1].select(n.Target(12,6)).algorithm.name=='genie::SpectralFunc'
    assert snapshots[2].select(n.Target(12,6)).algorithm.name=='genie::EffectiveSF'
    assert snapshots[0].select_empty_target().algorithm.name=='genie::FGMBodekRitchie'
    assert snapshots[2].select_empty_target().algorithm.name=='genie::EffectiveSF'
    stale=[r for r in raw['rows'] if r['phase'].startswith('reconfigured') and r['z']==6]
    assert all(r['algorithm']=='genie::LocalFGM' for r in stale)


def test_fermi_mover_binding_against_all_retained_native_channels():
    directory=ROOT/'audit/full-port-execution-2026-10-31/nuclear-effective/binding-v3'
    source=json.loads((ROOT/'audit/full-port-execution-2026-10-31/nuclear-effective/qualification-v3/derivative-base.json').read_text())
    base=child('EffectiveSF',{k:v['value'] for k,v in source['registry'].items() if k!='FermiMomentumTable'})
    count=0
    for receipt in sorted(directory.glob('*.receipt.json')):
        raw=json.loads(receipt.read_text())
        import hashlib
        payload=(directory/receipt.name.replace('.receipt.json','.json')).read_bytes()
        assert hashlib.sha256(payload).hexdigest()==raw['sha256']
        data=json.loads(payload)
        neutron,two,force=map(int,raw['command'][1:4]);binding=float(raw['command'][4])
        c=replace(base,target=n.Target(12,6,bool(neutron)),
                  parameters=base.parameters._replace(binding=binding,
                    fraction_1p1h=0. if two else 1.,transverse_modifier=1.))
        samples=np.asarray(data['samples']);p=jnp.asarray(samples[:,0]);w=jnp.full_like(p,binding)
        rule=measure.StateRule(p,w,jnp.full_like(p,1/len(p)),jnp.asarray(1.),jnp.asarray(True))
        mass,other,nucleus,deuteron=data['masses']
        bound=measure.fermi_mover_rule(c,rule,mass=mass,other_mass=other,
              nucleus_mass=nucleus,deuteron_mass=deuteron,remnant_mass=nucleus-mass,
              momentum_dependent=bool(force),keep_on_shell=True)
        assert bound.valid
        active=np.asarray(bound.weights)>0
        np.testing.assert_allclose(np.asarray(bound.energy)[active],samples[:,1],rtol=0,atol=2e-15)
        count+=len(samples)
    assert count==288


def test_default_binding_uses_remnant_and_rest_frame_keeps_moving_mass():
    c=local()
    rule=measure.StateRule(jnp.array([.1,.2]),jnp.array([.02,.04]),jnp.array([.4,.6]),1.,True)
    opts=dict(mass=.938,nucleus_mass=11.17,remnant_mass=10.25,other_mass=.939,deuteron_mass=1.876)
    bound=measure.fermi_mover_rule(c,rule,**opts)
    np.testing.assert_allclose(bound.energy,11.17-np.sqrt(10.25**2+np.array([.1,.2])**2),rtol=2e-15)
    on=measure.fermi_mover_rule(c,rule,keep_on_shell=True,**opts)
    np.testing.assert_allclose(on.energy**2-on.momentum**2,.938**2,atol=2e-15)
    assert np.isnan(measure.hit_rest_energy(1.,.1,.2,0.))
    np.testing.assert_allclose(measure.hit_rest_energy(2.,on.energy,on.momentum,0.),2*on.energy/.938,rtol=2e-15)


def test_local_accepted_response_contacts_preserve_forcepositive_moments_and_ad():
    source=local()
    point=jnp.array([1.3,.025,.1374])
    def moments(x,split):
        radius,offset,contact=x
        live=replace(source,parameters=source.parameters._replace(removal=offset))
        breaks=jnp.array([contact,.2763]) if split else None
        rule=measure.conditional_rule(live,radius,mass=.938,order=8,momentum_boundaries=breaks)
        return jnp.stack((rule.normalization,rule.weights.sum(),rule.weights@rule.momentum**2))

    whole=lambda x:moments(x,False)
    partitioned=lambda x:moments(x,True)
    np.testing.assert_allclose(jax.jit(partitioned)(point),whole(point),rtol=5e-13)
    baseline=jax.jacfwd(whole)(point)
    np.testing.assert_allclose(jax.jacfwd(partitioned)(point),baseline,rtol=2e-10,atol=5e-12)
    np.testing.assert_allclose(jax.jacrev(partitioned)(point),baseline,rtol=2e-10,atol=5e-12)
    step=jnp.array([0.,0.,3e-6])
    np.testing.assert_allclose((partitioned(point+step)-partitioned(point-step))/(6e-6),0.,atol=1e-9)


def test_local_empty_atom_keeps_one_weight_across_opt_in_response_contacts():
    source=local(**{'SRC-Fraction':0.})
    rule=measure.conditional_rule(source,8.,mass=.938,order=6,
        momentum_boundaries=jnp.array([.1374,.2763]))
    assert rule.valid
    np.testing.assert_allclose(rule.weights.sum(),1.)
    assert jnp.dot(rule.weights,rule.momentum)==0.
