import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models.elastic_form_factors import elastic_form_factors
from genie_diff_scanner.models.free_elastic import rosenbluth_dq2,rosenbluth_elastic_measure,rosenbluth_bin,q2_from_cosine

P={'QEL-Mv':.84,'AnomMagnMoment-P':2.793,'AnomMagnMoment-N':-1.913042}
M=.938272081
ALPHA=.0072973525332858851

def test_rosenbluth_scale_and_assume_free_are_distinct():
    f=elastic_form_factors('Dipole',P,.3,M)
    v=rosenbluth_dq2(2.,.3,M,f,proton=True,alpha=ALPHA)
    np.testing.assert_allclose(rosenbluth_dq2(2.,.3,M,f,proton=True,alpha=ALPHA,scale=2),2*v)
    np.testing.assert_allclose(rosenbluth_dq2(2.,.3,M,f,proton=True,alpha=ALPHA,scale=2,assume_free_nucleon=True),v)
    assert float(rosenbluth_dq2(2.,100.,M,f,proton=True,alpha=ALPHA))==0.
    assert np.isnan(rosenbluth_dq2(-1.,.3,M,f,proton=True,alpha=ALPHA))
    assert np.isinf(rosenbluth_dq2(2.,0.,M,f,proton=True,alpha=ALPHA,check_kinematics=False))


def test_analytic_delta_measure_bin_matches_angle_integration():
    e=2.;c0=.2;c1=.9
    value=rosenbluth_bin('Dipole',P,e,0.,e,c0,c1,M,proton=True,alpha=ALPHA,order=96)
    x,w=np.polynomial.legendre.leggauss(128);cs=(c0+c1)/2+(c1-c0)/2*x
    m=rosenbluth_elastic_measure('Dipole',P,e,jnp.asarray(cs),M,proton=True,alpha=ALPHA,q2_min=.02)
    expected=np.dot(w,m.dsigma_dcosine)*(c1-c0)/2
    np.testing.assert_allclose(value,expected,rtol=5e-13)
    q2=2*M*(e-m.outgoing_energy)
    momentum=np.sqrt(e*e-.0005109989461**2);outgoing=np.sqrt(np.asarray(m.outgoing_energy)**2-.0005109989461**2)
    np.testing.assert_allclose(q2,2*(e*m.outgoing_energy-momentum*outgoing*cs-.0005109989461**2),rtol=3e-14)
    assert float(rosenbluth_bin('Dipole',P,e,e+1,e+2,c0,c1,M,proton=True,alpha=ALPHA))==0.


def test_moving_energy_bin_edge_derivative_matches_density():
    e=2.;hi=1.5;lo=.9
    fn=lambda upper:rosenbluth_bin('Dipole',P,e,lo,upper,-1.,1.,M,proton=True,alpha=ALPHA,order=96)
    ad=jax.grad(fn)(hi)
    q=2*M*(e-hi);ff=elastic_form_factors('Dipole',P,q,M)
    expected=2*M*rosenbluth_dq2(e,q,M,ff,proton=True,alpha=ALPHA)
    np.testing.assert_allclose(ad,expected,rtol=2e-12)
    np.testing.assert_allclose(ad,(fn(hi+1e-5)-fn(hi-1e-5))/2e-5,rtol=1e-8)


def test_native_q2_support_is_not_the_massless_endpoint():
    from genie_diff_scanner.models.free_elastic import native_em_q2_limits
    low,high=native_em_q2_limits(1.,M)
    massless=4/(1+2/M)
    assert float(low)==.02 and float(high)<massless
    qs=jnp.array([0.,.02-1e-8,.02,.02+1e-8,float(high)*(1-1e-8),float(high)*(1+1e-8),massless])
    ff=elastic_form_factors('Dipole',P,qs,M)
    vals=np.asarray(rosenbluth_dq2(1.,qs,M,ff,proton=True,alpha=ALPHA))
    np.testing.assert_array_equal(vals[[0,1,5,6]],0.)
    assert np.all(vals[[2,3,4]]>0)
    assert np.isnan(rosenbluth_dq2(1.,.2,M,ff[0],proton=True,alpha=ALPHA,scale=-1))
    assert np.isnan(rosenbluth_bin('Dipole',P,2.,3.,4.,.2,.9,M,proton=True,alpha=ALPHA,scale=-1))



def test_nonfinite_bin_inputs_are_invalid_even_with_empty_support():
    defaults=dict(energy=2.,ep_lower=.1,ep_upper=.5,cosine_lower=-1.,cosine_upper=1.,mass=M,alpha=ALPHA,scale=1.,q2_min=.02,lepton_mass=.0005109989461)
    for key in defaults:
        for value in (float('inf'),float('-inf'),float('nan')):
            inputs=dict(defaults,**{key:value})
            assert np.isnan(rosenbluth_bin('Dipole',P,proton=True,**inputs)),(key,value)
    assert np.isnan(rosenbluth_bin('Dipole',P,2.,.1,.5,-1.,1.,M,proton=True,alpha=ALPHA,lepton_mass=-1.))
