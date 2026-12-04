from types import SimpleNamespace

import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np

from genie_diff_scanner.models import nuclear_general as nuclear
from genie_diff_scanner.models import nuclear_measure as measure
from genie_diff_scanner.models import nuclear_nieves_local_vertex_cdf as cdf
from genie_diff_scanner.models import nuclear_nieves_tensor as tensor
from genie_diff_scanner.models import nuclear_radial as radial


HBARC=.19732698040000002


def stock():
    target=nuclear.Target(12,6,True)
    algo=SimpleNamespace(name='genie::LocalFGM')
    return SimpleNamespace(target=target,selection=SimpleNamespace(algorithm=algo),
        flags=dict(momentum_dependent=False,force_positive=False,use_mb=False),
        spec=nuclear.HistogramSpec.at(.041),parameters=SimpleNamespace(removal=.02,
            momentum=nuclear.LocalParameters(.041,.041,0.)))


def test_stock_weighted_cdf_matches_independent_radius_first_histogram():
    source=stock()
    ld,rd=.009,.027
    r0=1.4
    end=3*r0*source.target.a**(1/3)
    bins=jnp.arange(source.spec.nbins)
    law=cdf.prepare(source,r0,hbarc=HBARC)
    assert law.valid
    full=jax.vmap(lambda i:law.interval(i,0.,1.).value)(bins)
    np.testing.assert_allclose(jnp.sum(full),1.,rtol=2e-13)
    assert full[0]>0.
    selected=jax.vmap(lambda i:law.interval(i,ld,rd).value)(bins)
    roots=radial.fermi_crossings(jnp.concatenate((law.fills,jnp.array([ld,rd]))),
                                source.target,end,hbarc=HBARC)
    rule=measure.vertex_rule(r0,source.target,order=16,boundaries=roots.ravel())

    def conditioned(r):
        kf=nuclear.local_fermi_momentum(r,source.target,hbarc=HBARC)
        sample=nuclear.local_histogram(source.parameters.momentum,kf,source.spec)
        atom=jnp.zeros_like(sample.masses).at[0].set(1.)
        weights=jnp.where(sample.valid,sample.masses,atom)
        return jnp.where((kf>=ld)&(kf<=rd),weights,jnp.zeros_like(weights))

    reference=rule.weights@jax.vmap(conditioned)(rule.radius)
    np.testing.assert_allclose(selected,reference,rtol=3e-10,atol=2e-16)


def test_stock_weighted_cdf_endpoint_derivative_agrees_in_both_modes():
    source=stock()

    def value(r0):
        return cdf.prepare(source,r0,hbarc=HBARC).interval(5,.01,1.).value

    point=.8
    forward=jax.jit(lambda r:jax.jvp(value,(r,),(jnp.asarray(1.),))[1])(point)
    reverse=jax.jit(jax.grad(value))(point)
    assert abs(forward)>1e-11
    np.testing.assert_allclose(forward,reverse,rtol=4e-12)
    with jax.disable_jit():
        step=1e-4
        fd=(value(point+step)-value(point-step))/(2*step)
    np.testing.assert_allclose(forward,fd,rtol=3e-5,atol=2e-12)


def test_equal_species_lindhard_threshold_keeps_native_inequality():
    mass=.938918747
    tolerance=1e-6
    table=[(.05,.18),(.1,.4),(.24,.65),(.08,.5),(.024,.25)]
    for omega,transfer in table:
        lower=cdf.symmetric_lindhard_lower(omega,transfer,mass,tolerance)
        for kf in (.0001,.08,.15,.23,.32,.42):
            pol=tensor.imaginary_lindhard(omega,transfer,kf,kf,mass,is_neutrino=True)
            assert bool(pol.imaginary<=tolerance)==bool(kf>=lower)


def test_weighted_nieves_point_matches_radius_first_medium_at_the_same_state():
    from test_nuclear_nieves_coulomb import fixture
    from genie_diff_scanner.models import nuclear_nieves_provider as provider
    from genie_diff_scanner.models import nuclear_qel_com as com

    source=stock()
    target=source.target
    mass_i,mass_f=.939565413,.938272081
    mass=(mass_i+mass_f)/2.
    r0=1.4
    law=cdf.prepare(source,r0,hbarc=HBARC)
    end=3*r0*target.a**(1/3)
    bin_index=7
    momentum=(bin_index+.5)*.041/source.spec.nbins
    hit=jnp.asarray([.85*momentum,0.,jnp.sqrt(1-.85**2)*momentum])
    state=com.State(hit,.02,11.1748631,0.,0.,0.,0.,0.)
    nuclear_spec=com.Spec(target,14,'UseNuclearModel',True)
    folded_spec=com.Spec(target,14,'UseNuclearModel',False)
    _,_,p,_,_=fixture()
    point_options=dict(initial_mass=mass_i,final_mass=mass_f,lepton_mass=.1056583755,hbarc=HBARC)
    exposures=[]
    for cosine in (0.,.6,.97):
        geometry=com.kinematics(state,nuclear_spec,.8,cosine,.4,**{
            name:point_options[name] for name in ('initial_mass','final_mass','lepton_mass')})
        q0=geometry.q0_tilde
        transfer=jnp.linalg.norm(jnp.array([0.,0.,.8])-geometry.lepton[:3])
        lower=cdf.symmetric_lindhard_lower(q0,transfer,mass,provider.NATIVE_SMALL)
        recoil=jnp.linalg.norm(geometry.recoil[:3])
        if not bool(jnp.isfinite(lower)):
            continue
        levels=jnp.concatenate((law.fills,jnp.array([lower,recoil])))
        boundaries=radial.fermi_crossings(levels,target,end,hbarc=HBARC)
        vertex=measure.vertex_rule(r0,target,order=16,boundaries=boundaries.ravel())

        def at_radius(radius):
            kf=nuclear.local_fermi_momentum(radius,target,hbarc=HBARC)
            sample=nuclear.local_histogram(source.parameters.momentum,kf,source.spec)
            prob=jnp.where(sample.valid,sample.masses[bin_index],0.)
            result=provider.differential_at_potential(p,state._replace(pauli_kf=kf),nuclear_spec,
                .8,cosine,.4,radius=radius,potential=0.,do_rpa=False,do_coulomb=False,**point_options)
            return prob*result.values[0]

        def weighted(omega,q,momentum_mass,recoil_momentum):
            kf=cdf.symmetric_lindhard_lower(omega,q,momentum_mass,provider.NATIVE_SMALL)
            return law.interval(bin_index,kf,recoil_momentum)

        fixed=provider.differential_at_potential(p,state,folded_spec,.8,cosine,.4,
            radius=0.,potential=0.,do_rpa=False,do_coulomb=False,
            _local_vertex_weight=weighted,**point_options).values[0]
        reference=vertex.weights@jax.jit(jax.vmap(at_radius))(vertex.radius)
        np.testing.assert_allclose(fixed,reference,rtol=4e-10,atol=1e-24)
        exposures.append(float(fixed))
    assert exposures and max(exposures)>0.
