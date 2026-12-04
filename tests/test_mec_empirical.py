import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import mec_empirical as m
from genie_diff_scanner.core.contracts import Status,Target
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre

P={'EmpiricalMEC-Mq2d':.4,'EmpiricalMEC-Mass':2.15,'EmpiricalMEC-Width':.05}
AR=Target(1000180400,40,18)


def test_shape_xml_width_and_mq2d_are_live_and_distinct_from_normal_total():
    options=dict(cluster_mass=1.877837494,final_mass=.1056583745,current='CC')
    fn=lambda p:m.shape_wq2(p,1.,2.13,.2,**options).value
    gradient=jax.jit(jax.jacfwd(fn))(P)
    for key in P:
        h=P[key]*1e-5;a={**P,key:P[key]+h};b={**P,key:P[key]-h}
        np.testing.assert_allclose(gradient[key],(fn(a)-fn(b))/(2*h),rtol=2e-7)
    with pytest.raises(ValueError):m.shape_wq2({**P,'EmpiricalMEC-APower':.9},1.,2.13,.2,**options)


def test_native_inelastic_shape_does_not_add_dis_pion_threshold():
    lo,hi,_,_=m.shape_limits(1.,1.,cluster_mass=1.877837494,final_mass=.1,current='CC')
    np.testing.assert_allclose(lo,.939565413+2e-6,rtol=0,atol=1e-15)
    assert hi>2.


def test_malformed_parameters_remain_invalid_outside_support():
    result=m.shape_wq2({**P,'EmpiricalMEC-Width':jnp.nan},0.,8.,.2,cluster_mass=1.8,final_mass=.1,current='CC')
    assert result.value_status==Status.INVALID_INPUT and np.isnan(result.value)
    fn=lambda e:m.shape_wq2(P,e,2.15,.2,cluster_mass=1.8,final_mass=.1,current='CC').value
    assert fn(.01)==0 and jax.grad(fn)(.01)==0


def test_stationary_measure_jacobian_and_explicit_cluster_mass_distinction():
    e=1.;t=.6;c=.9;mf=.1056583745;mass=1.877837494;pv=e;pl=np.sqrt(t*t+2*mf*t)
    q=-mf*mf+2*e*(t+mf)-2*pv*pl*c;w=np.sqrt(mass*mass-q+2*(e-t-mf)*mass)
    shape=m.shape_wq2(P,e,w,q,cluster_mass=mass,final_mass=mf,current='CC').value
    converted=m.shape_tlcos(P,e,t,c,cluster_mass=mass,hit_p4_mass=mass,incident_mass=0.,final_mass=mf,current='CC').value
    np.testing.assert_allclose(converted,shape*2*mass*pv*pl/w,rtol=1e-14)


def test_rate_pair_partition_and_native_nonisoscalar_cc_apower():
    p={'EmpiricalMEC-APower':.9,'EmpiricalMEC-FracCCQE':.3,'EmpiricalMEC-FracPN_CC':.8}
    for probe,allowed in ((14,'nn'),(-14,'pp')):
        values={pair:float(m.rate_factor(p,target=AR,probe=probe,current='CC',cluster=pair).value) for pair in m.CLUSTERS}
        expected=.3*((40-18)/6.)**-.1
        np.testing.assert_allclose(sum(values.values()),expected,rtol=1e-14)
        np.testing.assert_allclose(values[allowed],.2*expected)
        assert values['pp' if allowed=='nn' else 'nn']==0.
    derivative=jax.grad(lambda a:m.rate_factor({**p,'EmpiricalMEC-APower':a},target=AR,probe=-14,current='CC',cluster='pn').value)(.9)
    np.testing.assert_allclose(derivative,m.rate_factor(p,target=AR,probe=-14,current='CC',cluster='pn').value*np.log(22/6.))


def test_nc_em_weighted_selected_child_totals_stay_live_and_required():
    for current,probe in [('NC',14),('EM',11)]:
        p={'EmpiricalMEC-APower':.9,'EmpiricalMEC-Frac'+current+'QE':.3,'EmpiricalMEC-FracPN_'+current:.8}
        fn=lambda child:m.combine_selected_qe(p,target=AR,probe=probe,current=current,cluster='pn',proton_total=child[0],neutron_total=child[1]).value
        factor=float(m.rate_factor(p,target=AR,probe=probe,current=current,cluster='pn').value)
        np.testing.assert_allclose(jax.jacfwd(fn)(jnp.array([2.,3.])),factor*np.array([18,22])/40)
        with pytest.raises(ValueError):m.combine_selected_qe(p,target=AR,probe=probe,current=current,cluster='pn',proton_total=2.)


def test_raw_shape_box_and_em_cut_flux_are_not_selected_qe_total():
    rule=gauss_legendre(16);bounds=(2.1,2.2,.01,.2)
    fn=jax.jit(lambda cut:m.shape_box_integral(P,1.,bounds,rule,rule,cluster_mass=1.877837494,final_mass=.00051099895,current='EM',em_q2_min=cut).value)
    actual=jax.grad(fn)(.02)
    h=1e-6;np.testing.assert_allclose(actual,(fn(.02+h)-fn(.02-h))/(2*h),rtol=2e-7)
    assert fn(.02)>0 and actual<0


def test_positive_rate_and_integral_status_are_not_default_boolean_zero():
    p={'EmpiricalMEC-APower':.9,'EmpiricalMEC-FracCCQE':1.2,'EmpiricalMEC-FracPN_CC':.8}
    result=m.rate_factor(p,target=AR,probe=14,current='CC',cluster='pn')
    assert result.value>0 and result.value_status==Status.OK and result.gradient_status==Status.OK
    rule=gauss_legendre(8)
    integral=m.shape_box_integral(P,1.,(2.1,2.2,.05,.2),rule,rule,cluster_mass=1.877837494,final_mass=.00051099895,current='EM')
    assert integral.value>0 and integral.value_status==Status.OK
