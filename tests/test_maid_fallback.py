import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import maid_fallback as f,maid_xsec as m,res_rs_em as rs,res_weak
from genie_diff_scanner.core.contracts import Status
P={'RES-EM-XSecScale':5.,'Wcut':3.,'PionMass':.13957,'EtaNMass':.547}
H=dict(DeltaMass=1.232,DipoleMass2=.71,LuisWidthScale=1.,**{'AM@P33(1232)':300.,'AE@P33(1232)':-7.,'AS@P33(1232)':-5.,'BetaM@P33(1232)':0.,'BetaE@P33(1232)':0.,'BetaS@P33(1232)':0.,'GammaM@P33(1232)':0.,'GammaE@P33(1232)':0.,'GammaS@P33(1232)':0.,'DeltaS@P33(1232)':0.})
R={k:1. for k in rs.PARAMETERS};R.update({'RES-Omega':1.05,'RES-Mv':.84,'Wcut':3.,'MaxNWidthForN0Res':6.,'MaxNWidthForGNRes':4.,'MaxNWidthForN2Res':2.})
C=rs.Constants();COUNTS=res_weak.normalization_counts(R,C);RES=m.ResonanceParameters(1.905,.3,1.,0.,0.,.3)
ARGS=dict(resonance='F35(1905)',orbital=3,hit=2212,probe=11,lepton_mass=.0005109989461,counts=COUNTS,constants=C,coefficients=jnp.zeros((3,5)),has=(False,False,False))


def test_native_fallback_return_uses_only_child_scale():
    a=f.density(P,RES,H,R,5.,1.9,.2,**ARGS);b=f.density(P|{'RES-EM-XSecScale':1.},RES,H,R,5.,1.9,.2,**ARGS)
    expected=rs.density(R,5.,1.9,.2,hit=2212,probe=11,lepton_mass=ARGS['lepton_mass'],resonance=14,counts=COUNTS,constants=C)
    assert a.used_fallback and a.value_status==Status.OK and a.value>0
    np.testing.assert_array_equal(a.value,b.value);np.testing.assert_array_equal(a.value,expected.value)
    doubled=f.density(P,RES,H,R|{'RES-EM-XSecScale':2.},5.,1.9,.2,**ARGS)
    np.testing.assert_allclose(doubled.value,2*a.value,rtol=1e-15)


def test_parent_selection_and_wcut_return_before_fallback():
    a=f.density(P|{'Wcut':1.7},RES,H,R,5.,1.9,.2,**ARGS)
    b=f.density(P,RES,H,R,5.,1.9,.2,**(ARGS|{'selected':False}))
    for item in (a,b):assert item.value_status==Status.PHYSICAL_ZERO and item.value==0 and not item.used_fallback
    bad=f.density(P|{'PionMass':jnp.nan},RES,H,R,5.,1.9,.2,**ARGS)
    assert bad.value_status==Status.INVALID_INPUT and jnp.isnan(bad.value)
