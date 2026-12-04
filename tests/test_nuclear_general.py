import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import nuclear_general as n


def test_target_validation_and_species():
    assert n.Target(40,18,True).count==22
    assert n.Target(40,18).pdg==1000180400
    for args in [(1,1),(12,0),(12,13),(2,2,True)]:
        with pytest.raises(ValueError):n.Target(*args)


@pytest.mark.parametrize('model,p',[(n.local_histogram,n.LocalParameters()),(n.local_histogram,n.LocalParameters(src_fraction=.2)),(n.br_histogram,n.BRParameters())])
def test_histogram_measure_is_normalized_and_bins_not_fill_grid(model,p):
    h=model(p,.221,n.HistogramSpec.at(p.pmax))
    assert h.valid
    assert abs(float(n.momentum_moment(h,0))-1)<1e-14
    assert float(n.interval_probability(h,0.,p.pmax))==pytest.approx(1.,abs=1e-14)
    assert h.masses[0]==0 and h.masses[-1]==0
    assert n.bin_probability(h,-.1)==0
    assert n.bin_probability(h,p.pmax)==0
    assert n.bin_probability(h,(h.edges[123]+h.edges[124])/2)==h.masses[123]


def test_invalid_measure_does_not_become_zero():
    h=n.local_histogram(n.LocalParameters(),0.,n.HistogramSpec(1000))
    assert not h.valid and np.isnan(h.masses).all()
    assert np.isnan(n.bin_probability(h,2.))
    assert np.isnan(n.bin_probability(h,jnp.nan))
    good=n.local_histogram(n.LocalParameters(),.22,n.HistogramSpec(1000))
    assert np.isnan(n.bin_probability(good,jnp.nan))
    h=n.local_histogram(n.LocalParameters(pmax=1.002),.22,n.HistogramSpec(1000))
    assert not h.valid and np.isnan(h.masses).all()


def test_native_topology_gradients_not_silently_accepted():
    with pytest.raises(ValueError,match='topology boundary'):
        n.derivative_domain(n.LocalParameters(),.22,n.HistogramSpec(1000),['pmax'])
    with pytest.raises(ValueError,match='fill crossing'):
        n.derivative_domain(n.LocalParameters(src_fraction=.2),200/999,n.HistogramSpec(1000),['kf'])
    with pytest.raises(NotImplementedError):
        n.derivative_domain(n.LocalParameters(),.22,n.HistogramSpec(1000),['SRC-Ermv-C'])
    assert n.derivative_domain(n.LocalParameters(pmax=1.0005),.2201,n.HistogramSpec(1000),['pmax','cutoff'])


@pytest.mark.parametrize('p,model',[(n.LocalParameters(1.0005,.70037,.2),n.local_histogram),(n.BRParameters(4.0005,.65037),n.br_histogram)])
def test_live_histogram_normalization_and_parameters(p,model):
    spec=n.HistogramSpec.at(p.pmax)
    f=lambda v:n.momentum_moment(model(type(p)(*v),.22123,spec),2)
    v=jnp.array(p);ad=jax.grad(f)(v)
    for i in range(len(v)):
        h=1e-6;d=jnp.zeros_like(v).at[i].set(h)
        fd=(f(v+d)-f(v-d))/(2*h)
        np.testing.assert_allclose(ad[i],fd,rtol=1e-7,atol=1e-10)
    # BR cutoff only changes membership; LocalFGM tail coefficient also changes.
    if len(v)==2:assert ad[1]==0
    else:assert ad[1]!=0
    assert ad[0]!=0
    if len(v)==3:assert ad[2]!=0


def test_interval_endpoint_derivative_is_density():
    h=n.local_histogram(n.LocalParameters(src_fraction=.2),.22,n.HistogramSpec(1000))
    p=.1534
    assert jax.grad(lambda hi:n.interval_probability(h,0.,hi))(p)==pytest.approx(float(n.bin_probability(h,p)/.001))


def test_removal_is_joint_and_positive_cut_is_inside_bins():
    h=n.local_histogram(n.LocalParameters(src_fraction=.2),.22,n.HistogramSpec(1000))
    lo,hi,w,norm=n.positive_removal_histogram(h,.22,.938,.01,momentum_dependent=True)
    assert .7<float(norm)<1 and abs(float(w.sum())-1)<1e-14
    assert np.count_nonzero((hi>lo)&(hi<h.edges[1:]))==1
    p=(lo+hi)/2
    er=n.local_removal_energy(p,.22,.938,.01,momentum_dependent=True)
    assert np.all(np.asarray(er)[np.asarray(w)>0]>=0)
    f=lambda eb:n.positive_removal_histogram(h,.22,.938,eb,momentum_dependent=True)[3]
    fd=(f(.0100001)-f(.0099999))/.0000002
    assert jax.grad(f)(.01)==pytest.approx(float(fd),rel=1e-7)
    with pytest.raises(NotImplementedError):n.positive_removal_histogram(h,.22,.938,.01,use_mb=True)


@pytest.mark.parametrize('kf,mass,offset',[(.22,.938,jnp.inf),(jnp.inf,.938,.01),(-.22,.938,.01),(.22,-.938,.01),(.22,jnp.nan,.01)])
def test_positive_removal_rejects_malformed_active_inputs(kf,mass,offset):
    h=n.local_histogram(n.LocalParameters(src_fraction=.2),.22,n.HistogramSpec(1000))
    _,_,weights,norm=n.positive_removal_histogram(h,kf,mass,offset,momentum_dependent=True)
    assert np.isnan(weights).all() and np.isnan(norm)


def test_constant_removal_does_not_depend_on_inactive_kf_or_mass():
    h=n.local_histogram(n.LocalParameters(),.22,n.HistogramSpec(1000))
    _,_,weights,norm=n.positive_removal_histogram(h,jnp.nan,jnp.nan,.01)
    np.testing.assert_allclose(weights,h.masses,rtol=2e-15)
    assert norm==pytest.approx(1.)
    assert np.isnan(n.positive_removal_histogram(h,.22,.938,jnp.inf)[3])


@pytest.mark.parametrize('model,p',[(n.local_histogram,n.LocalParameters(.2005,.15,.2)),(n.br_histogram,n.BRParameters(.2005,.15))])
def test_core_only_histogram_and_safe_inactive_tail(model,p):
    spec=n.HistogramSpec.at(p.pmax)
    for kf in (.228,p.pmax):
        h=model(p,kf,spec)
        assert h.valid
        expected=jnp.arange(spec.nbins,dtype=float)**2
        expected=expected.at[-1].set(0.);expected/=expected.sum()
        np.testing.assert_allclose(h.masses,expected,atol=1e-16)
        assert np.isfinite(jax.jacfwd(lambda k:model(p,k,spec).masses)(kf)).all()
    assert n.derivative_domain(p,p.pmax,spec,['kf'])
    with pytest.raises(ValueError,match='final-fill'):
        n.derivative_domain(p,p.pmax,spec,['pmax'])


def test_native_last_fill_rounding_is_preserved_under_jit():
    spec=n.HistogramSpec(100)
    f=lambda maximum:n.br_histogram(n.BRParameters(maximum,.09),.228,spec).masses
    for actual in (f(.1005),jax.jit(f)(.1005)):
        assert actual[-1]==pytest.approx(.02984924623115578,abs=2e-16)
        assert actual.sum()==pytest.approx(1.,abs=1e-14)
    with pytest.raises(ValueError,match='fill crossing'):
        n.derivative_domain(n.BRParameters(.1005,.09),.1005,spec,['kf'])


def test_absent_local_src_tail_and_native_br_cutoff_constraint():
    p=n.LocalParameters(1.0005,.15,.2);spec=n.HistogramSpec.at(p.pmax)
    h=n.local_histogram(p,.26,spec)
    assert h.valid
    np.testing.assert_allclose(h.masses,n.local_histogram(p._replace(src_fraction=0),.26,spec).masses,atol=1e-16)
    assert not n.local_histogram(p._replace(src_fraction=1),.26,spec).valid
    assert not n.br_histogram(n.BRParameters(.2005,.2005),.228,n.HistogramSpec(200)).valid


def test_removal_xml_is_resolved_by_z_with_first_isotope_winning():
    registry={'RFG-NucRemovalE@Pdg=1000060130':.045,'RFG-NucRemovalE@Pdg=1000060120':.025}
    eb,key=n.resolve_removal_energy(registry,n.Target(13,6))
    assert eb==.025 and key.endswith('1000060120')
    assert jax.grad(lambda e:n.resolve_removal_energy({key:e},n.Target(13,6))[0])(.025)==1
    assert n.resolve_removal_energy({},n.Target(12,6))[0]==n.binding_energy_per_nucleon(n.Target(12,6))


def test_fermi_xml_reader_and_native_nearest_z(tmp_path):
    path=tmp_path/'fermi.xml';path.write_text('<fermi_momentum_const><kf_table name="Default"><kf nucleus_pdgc="1000060120"><p>.22</p><n>.23</n></kf><kf nucleus_pdgc="1000080160"><p>.24</p><n>.25</n></kf></kf_table></fermi_momentum_const>')
    table=n.load_fermi_table(path)
    assert n.table_fermi_momentum(table,n.Target(14,7,True))==(.23,1000060120)
    assert n.table_fermi_momentum(table,n.Target(16,8))==(.24,1000080160)
    with pytest.raises(ValueError):n.load_fermi_table(path,'Missing')


def test_saved_native_qualification_receipt():
    path=Path(__file__).parents[1]/'audit/full-port-execution-2026-10-31/nuclear/qualification-v6/summary.json'
    if not path.exists():pytest.skip('Native qualification has not been run')
    s=json.loads(path.read_text())
    assert s['passed'] and s['native_cases']>=30
    assert s['max_bin_mass_error']<1e-13


def test_native_root_uniform_lookup_internal_edge_rounding_eager_and_jit():
    # ROOT 6.40 compares against width*i; .238 is below rounded .001*238.
    hist=n.Histogram(jnp.arange(1001,dtype=jnp.float64)/1000,
                     jnp.arange(1,1001,dtype=jnp.float64),jnp.asarray(True),jnp.asarray(1.))
    points=jnp.array([.238,jnp.nextafter(.238,jnp.inf),-.1,1.,jnp.nan,np.nextafter(0.,-1.),-0.])
    for lookup in (n.bin_probability,jax.jit(n.bin_probability)):
        np.testing.assert_array_equal(np.asarray(lookup(hist,points))[:4],[238.,239.,0.,0.])
        assert np.isnan(lookup(hist,points)[4])
        np.testing.assert_array_equal(np.asarray(lookup(hist,points))[5:],[0.,1.])


def test_compiled_ad_clipped_empty_bins_remain_exactly_empty():
    spec=n.HistogramSpec.at(1.0005);kf=.2600265256263232;mass=.9382720813
    def moment(v):
        hist=n.local_histogram(n.LocalParameters(*v[:3]),kf,spec)
        low,high,prob,accept=n.positive_removal_histogram(hist,kf,mass,v[3],momentum_dependent=True)
        value=jnp.sum(prob*(low*low+low*high+high*high)/3)
        return value,jnp.array([jnp.min(high-low),jnp.min(prob),jnp.sum((high==low)&(prob!=0)),accept])
    v=jnp.array([1.0005,.70037,.2,.0317])
    forward,aux=jax.jit(jax.jacfwd(moment,has_aux=True))(v)
    reverse,rev_aux=jax.jit(jax.grad(moment,has_aux=True))(v)
    assert float(aux[0])==0 and float(aux[1])==0 and float(aux[2])==0
    np.testing.assert_array_equal(aux,rev_aux)
    assert np.all(np.isfinite(forward)) and np.all(np.isfinite(reverse))
    np.testing.assert_allclose(forward,reverse,rtol=2e-12,atol=2e-14)
    for i in range(4):
        step=np.zeros(4);step[i]=3e-7
        fd=(float(moment(v+step)[0])-float(moment(v-step)[0]))/(2*step[i])
        assert float(forward[i])==pytest.approx(fd,rel=3e-7,abs=3e-9)
