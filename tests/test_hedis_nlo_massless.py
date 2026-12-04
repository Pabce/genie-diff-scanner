"""Status and domain contracts for the raw massless NLO graph."""
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.assets import lhagrid, lhagrid_multi, lhapdf_alphas
from genie_diff_scanner.models import hedis_nlo_massless as model, apfel_grid
from genie_diff_scanner.core.contracts import Status


def inputs():
    x=jnp.array([1e-8,.01,.8,1.]);q2=jnp.array([1.,10.,1e9]);flavors=jnp.array([-6,-5,-4,-3,-2,-1,1,2,3,4,5,6,21])
    pdf=lhagrid_multi.prepare(lhagrid_multi.Grid((lhagrid.Grid(x,q2,flavors,jnp.ones((4,3,13)),jnp.asarray(0)),)))
    alpha=lhapdf_alphas.Table((lhapdf_alphas.Block(q2,jnp.array([.2,.18,.1])),))
    p={k:.1 for k in model.POINT_KEYS}
    p.update(MassW=80.398,MassZ=91.1876,Sin2ThW=.22308,Rho=.03)
    p['XGrid-Min']=1.07e-6
    return p,pdf,alpha,apfel_grid.prepare(p['XGrid-Min'])


def test_malformed_table_endpoints_are_invalid_not_numerical_failure():
    p,pdf,alpha,topology=inputs()
    def run(endpoints):
        parameters=dict(p);parameters.update({'Q2Grid-Min':endpoints[0],'Q2Grid-Max':endpoints[1]})
        return model.structure_tables(parameters,pdf,alpha,topology,constants=model.Constants(1.4,4.75),
                                      current='CC',target='proton',probe_sign=1,profile='continuous_log',
                                      nx=2,nq2=2,order=8)
    run=jax.jit(run)
    for endpoints in ((-1.,100.),(10.,1.),(float('nan'),100.),(1.,float('inf')),(2.,2.)):
        result=run(jnp.asarray(endpoints))
        assert np.all(np.asarray(result.value_status)==Status.INVALID_INPUT)
        assert np.all(np.asarray(result.gradient_status)==Status.INVALID_INPUT)
        assert np.isnan(result.values).all()


def test_pdf_extrapolation_is_explicitly_unsupported():
    p,pdf,alpha,topology=inputs()
    result=model.at_scale(p,pdf,alpha,topology,jnp.array([.01,.2]),.25,
                         constants=model.Constants(1.4,4.75),current='CC',target='proton',probe_sign=1,
                         profile='continuous_log',order=8)
    assert result.value_status==Status.UNSUPPORTED
    assert result.gradient_status==Status.UNSUPPORTED
    assert np.isnan(result.values).all()


def test_missing_controls_and_unknown_policy_fail_before_evaluation():
    p,pdf,alpha,topology=inputs();kw=dict(constants=model.Constants(1.4,4.75),current='CC',target='proton',probe_sign=1,profile='continuous_log')
    with pytest.raises(ValueError,match='Complete explicit'):
        model.at_scale({k:v for k,v in p.items() if k!='Mtb'},pdf,alpha,topology,jnp.array([.1]),10.,**kw)
    with pytest.raises(ValueError,match='Explicit literal'):
        model.at_scale(p,pdf,alpha,topology,jnp.array([.1]),10.,**dict(kw,profile='implicit'))
