"""Analytic contraction, measure, species and branch-status tests."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.core import Target
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import hedis_lo as sf,hedis_lo_xsec as model

P={k:1. for k in model.KEYS}
P.update({'MassW':80.4,'MassZ':91.1876,'Rho':.01,'Sin2ThW':.231,
          'XGrid-Min':1e-6,'Q2Grid-Min':.1,'Q2Grid-Max':1e10,'Xsec-Wmin':2.})
TABLE=sf.Tables(jnp.asarray([.01,.9]),jnp.asarray([1.,1e4]),jnp.tile(jnp.asarray([2.,3.,4.]),(1,2,2,1)),jnp.asarray(True))
C=sf.channels('CC',12,2212)[0];N=sf.channels('NC',12,2212)[0]
OPTS={'target':Target(1000060120,12,6),'lepton_mass':.00051099895}


def test_massless_contraction_and_dx_dq2_measure():
    e,x,q=1e4,.1,200.;m=sf.Constants().proton_mass;y=q/(2*m*e*x)
    contraction=x*y*y*2+(1-y)*3+x*y*(1-y/2)*4
    expected=contraction*model.FERMI_CONSTANT**2/(2*np.pi*x)*(P['MassW']**2/(q+P['MassW']**2))**2
    f=jax.jit(lambda p:model.from_tables(p,TABLE,C,e,x,q,mass_terms=False,assume_free_nucleon=True,**OPTS))
    np.testing.assert_allclose(f(P),expected,rtol=3e-15)
    nucleus=model.from_tables(P,TABLE,C,e,x,q,mass_terms=False,**OPTS)
    np.testing.assert_allclose(nucleus,6*expected,rtol=3e-15)


def test_massive_five_term_contraction():
    x,y,e,m,ml=.2,.35,15.,.94,1.776;ml2=ml*ml;f1,f2,f3=2.,3.,4.
    expected=(y*(x*y+ml2/(2*e*m))*f1+(1-y-m*x*y/(2*e)-ml2/(4*e**2))*f2
              +(x*y*(1-y/2)-y*ml2/(4*m*e))*f3-ml2/(2*m*e)*(f2/x))
    np.testing.assert_allclose(model.contraction(jnp.array([f1,f2,f3]),x,y,e,m,ml,mass_terms=True),max(expected,0.),rtol=2e-15)


def test_invalid_inputs_not_hidden_by_empty_support():
    assert float(model.from_tables(P,TABLE,C,1.,.1,200.,**OPTS))==0.
    for bad in [0.,-1.,np.nan,np.inf]:
        assert np.isnan(model.from_tables(P,TABLE,C,bad,.1,200.,**OPTS))
    assert np.isnan(model.from_tables({**P,'MassW':np.nan},TABLE,C,1.,.1,200.,**OPTS))
    assert np.isnan(model.from_tables({**P,'Rho':1.},TABLE,N,1.,.1,200.,**OPTS))
    assert np.isnan(model.from_tables(P,TABLE._replace(defined=False),C,1.,.1,200.,**OPTS))
    with pytest.raises(ValueError):model.from_tables(P,TABLE,C,1e4,.1,200.,channel_index=2,**OPTS)


def test_rho_isolated_branch_never_promoted_as_zero_derivative(monkeypatch):
    monkeypatch.setattr(model,'density',lambda *args,**kwargs:jnp.asarray(0.))
    p={**P,'Rho':0.}
    nc=model.prediction(p,None,N,1e4,.1,200.,**OPTS)
    assert int(nc.gradient_status[0])==Status.UNDEFINED_DERIVATIVE
    cc=model.prediction(p,None,C,1e4,.1,200.,**OPTS)
    assert int(cc.gradient_status[0])==Status.UNQUALIFIED
    outside=model.prediction(p,None,N,1.,.1,200.,**OPTS)
    assert int(outside.gradient_status[0])==Status.UNQUALIFIED


def test_prediction_leading_component_axis_preserves_points(monkeypatch):
    monkeypatch.setattr(model,'density',lambda p,pdf,ch,e,x,q,**opts:jnp.asarray(x)+1.)
    scalar=model.prediction(P,None,C,1e4,.1,200.,**OPTS)
    assert scalar.values.shape==(1,)
    np.testing.assert_array_equal(scalar.total,1.1)
    vector=model.prediction(P,None,C,1e4,jnp.asarray([.1,.2]),200.,**OPTS)
    assert vector.values.shape==vector.value_status.shape==vector.gradient_status.shape==vector.errors.shape==(1,2)
    np.testing.assert_array_equal(vector.total,[1.1,1.2])


def test_electron_target_rejected_before_multiplicity_and_free_return():
    opts={**OPTS,'target':Target(11,0,0,kind='electron')}
    for free in (False,True):
        with pytest.raises(NotImplementedError):model.from_tables(P,TABLE,C,1e4,.1,200.,assume_free_nucleon=free,**opts)
        with pytest.raises(NotImplementedError):model.density(P,None,C,1e4,.1,200.,assume_free_nucleon=free,**opts)
