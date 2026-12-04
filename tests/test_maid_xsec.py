import jax
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import maid_xsec as m


def fixture():
    p={'RES-EM-XSecScale':1.,'Wcut':1.7,'PionMass':.13957,'EtaNMass':.547}
    res=m.ResonanceParameters(1.535,.1,.4,.2,.4,.5)
    c=m.Constants(1/137.,.938272081,.939565413)
    coeff=jnp.asarray([[20.,.3,0.,0.,.2],[0.,0.,0.,0.,0.],[10.,.2,0.,0.,.1]])
    return p,res,c,coeff


def test_pole_widths_and_independent_bw_identity():
    p,res,c,_=fixture()
    options=m.Options(running_width='MAID2007',total_width='FullMAID',use_two_pion=True,use_eta=True)
    actual=m.widths(res,res.mass,c.proton_mass,orbital=0,pion_mass=p['PionMass'],eta_mass=p['EtaNMass'],options=options)
    np.testing.assert_allclose(actual,[.1,.04,.02,.04,.1],rtol=1e-14)
    fn=lambda width:m.breit_wigner(res._replace(width=width),res.mass,c.proton_mass,
        orbital=0,pion_mass=p['PionMass'],eta_mass=p['EtaNMass'],options=options)
    expected=1/(np.pi*res.mass*res.width)
    np.testing.assert_allclose(fn(res.width),expected,rtol=1e-14)
    np.testing.assert_allclose(jax.grad(fn)(res.width),-expected/res.width,rtol=1e-14)


def test_direct_response_ratio_and_live_scale():
    p,res,c,coeff=fixture()
    fn=lambda scale:m.density(p|{'RES-EM-XSecScale':scale},res,{},4.,1.535,.3,
        resonance='S11(1535)',orbital=0,hit=2212,probe=11,lepton_mass=.000511,
        constants=c,coefficients=coeff)
    r=fn(1.)
    assert int(r.value_status)==Status.OK and float(r.value)>0
    a12=.020*(1+.3*.3)*np.exp(-.2*.3)
    s12=.010*(1+.2*.3)*np.exp(-.1*.3)
    qr2=((res.mass**2-c.proton_mass**2+.3)/(2*c.proton_mass))**2+.3
    ratio=2*.3/qr2*res.mass**2/c.proton_mass**2*s12**2/a12**2
    np.testing.assert_allclose(r.longitudinal/r.transverse,ratio,rtol=2e-14)
    np.testing.assert_allclose(jax.grad(lambda s:fn(s).value)(1.),r.value,rtol=2e-14)
    assert int(r.gradient_status)==Status.UNQUALIFIED


def test_missing_provider_cut_zero_and_invalid_remain_distinct():
    p,res,c,coeff=fixture()
    args=dict(resonance='P31(1910)',orbital=1,hit=2112,probe=-11,lepton_mass=.000511,constants=c)
    missing=m.density(p,res,{},4.,1.5,.2,**args)
    assert float(missing.value)==0 and int(missing.value_status)==Status.PHYSICAL_ZERO
    cut=m.density(p,res,{},4.,1.7,.2,coefficients=coeff,**args)
    assert float(cut.value)==0 and int(cut.value_status)==Status.PHYSICAL_ZERO
    invalid=m.density(p,res._replace(mass=0.),{},4.,1.7,.2,coefficients=coeff,**args)
    assert np.isnan(invalid.value) and int(invalid.value_status)==Status.INVALID_INPUT
    bad=m.density(p,res,{},jnp.inf,1.7,.2,coefficients=coeff,**args)
    assert np.isnan(bad.value) and int(bad.value_status)==Status.INVALID_INPUT


def test_finite_overflow_does_not_become_a_missing_provider_zero():
    p,res,c,coeff=fixture()
    huge=coeff.at[0,0].set(1e200).at[2,0].set(1e200)
    result=m.density(p,res._replace(width=1e200),{},4.,1.535,.3,
        resonance='S11(1535)',orbital=0,hit=2212,probe=11,lepton_mass=.000511,
        constants=c,coefficients=huge)
    assert np.isnan(result.value) and int(result.value_status)==Status.UNQUALIFIED
