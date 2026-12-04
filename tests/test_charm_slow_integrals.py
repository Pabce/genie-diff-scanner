import jax
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import charm_slow_integrals as m
from genie_diff_scanner.core import Current
from test_dis_general import CP
from test_res_dis import grid

def test_offshell_pdf_boundary_uses_live_slow_rescaling_mass():
    mass=.91;mn=.938272081;q=2.73;mc=CP['charm']['Charm-Mass'];provider_q=q*mn/mass
    fn=lambda c:m.x_partitions(grid(),dict(CP,charm=dict(CP['charm'],**{'Charm-Mass':c})),q,0.,.9,
         family='CHARM',mass=mass,nucleon_mass=mn,current=Current.CC,pdf_model='GRV98LO')
    expected=.5/(1+mc*mc/provider_q);edges=fn(mc);i=int(jnp.argmin(abs(edges-expected)))
    np.testing.assert_allclose(edges[i],expected,rtol=2e-15)
    np.testing.assert_allclose(jax.grad(lambda c:fn(c)[i])(mc),-mc/provider_q/(1+mc*mc/provider_q)**2,rtol=2e-14)

def test_exact_xy_measure_on_supported_box():
    e=50.;mass=.938272081;ql,qh=.9,1.1;xl,xh=.05,.08
    *_,weights,valid=m.nodes(grid(),CP,e,family='CHARM',mass=mass,lepton_mass=.1056583745,current=Current.CC,
        q2_bounds=(ql,qh),x_bounds=(xl,xh),q_order=6,x_order=6,log_panels=2,pdf_model='GRV98LO')
    assert valid
    np.testing.assert_allclose(weights.sum(),(qh-ql)*np.log(xh/xl)/(2*mass*e),rtol=2e-11)

def test_family_and_invalid_geometry_do_not_become_physical_zero():
    opts=dict(mass=.938272081,lepton_mass=1.77686,current=Current.CC,pdf_model='GRV98LO')
    with pytest.raises(ValueError):m.nodes(grid(),CP,20.,family='QPM',**opts)
    *_,weights,valid=m.nodes(grid(),CP,1.,family='CHARM',**opts)
    assert valid and weights.sum()==0
    *_,valid=m.nodes(grid(),CP,20.,family='CHARM',q2_bounds=(2.,1.),**opts)
    assert not valid
