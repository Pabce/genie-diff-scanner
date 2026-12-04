"""Cross-section composition, scale, support and inactive-branch contracts."""
import copy,json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import dis_general as dis,charm_dis as charm,inelastic_phase_space as phase
from genie_diff_scanner.core import Current,Target
from test_res_dis import grid
ROOT=Path(__file__).resolve().parents[1]
P=json.loads((ROOT/'audit/full-port-execution-2026-10-31/dis-general/xsec-pilot-v1/QPM-comparison.json').read_text())['parameters']
CP={'charm':P['charm'],'pdf':P['charm_pdf']}
C12=Target(1000060120,12,6)


def qpm(p=P,e=20.,x=.12,y=.6,**options):
    opts=dict(target=C12,hit_pdg=2212,probe_pdg=14,current=Current.CC,mass=.938272081,lepton_mass=.1056583745);opts.update(options)
    return dis.qpm_dxy(grid(),p,e,x,y,**opts)


def ch(p=CP,e=20.,x=.12,y=.6,**options):
    opts=dict(target=C12,hit_pdg=2212,probe_pdg=14,current=Current.CC,mass=.938272081,lepton_mass=.1056583745);opts.update(options)
    return charm.aivazis_dxy(grid(),p,e,x,y,**opts)


def test_native_nc_uses_em_scale_and_ignores_loaded_nc_scale():
    fn=lambda p:qpm(p,current=Current.NC,lepton_mass=0.)
    p=copy.deepcopy(P);base=fn(p);p['xsec']['DIS-NC-XSecScale']*=3
    np.testing.assert_array_equal(fn(p),base)
    p['xsec']['DIS-EM-XSecScale']*=2
    np.testing.assert_allclose(fn(p),2*base,rtol=1e-14)
    jac=jax.grad(fn)(P)
    assert jac['xsec']['DIS-NC-XSecScale']==0
    assert jac['xsec']['DIS-EM-XSecScale']>0
    # The native final clamp also applies to NC/EM after their zero charm term.
    p['xsec']['DIS-EM-XSecScale']=-1.
    assert fn(p)==0.
    assert qpm(p,current=Current.EM,probe_pdg=11,lepton_mass=.0005109989461)==0.
    assert fn({**p,'xsec':{**p['xsec'],'DIS-EM-XSecScale':0.}})==0.


def test_assume_free_bypasses_top_scales_and_charm_subtraction():
    p=copy.deepcopy(P);baseline=qpm(p,assume_free_nucleon=True)
    for key in ('DIS-CC-XSecScale','DIS-NC-XSecScale','DIS-EM-XSecScale'):p['xsec'][key]*=2
    p['charm']['CKM-Vcd']*=3;p['charm']['CKM-Vcs']*=3
    np.testing.assert_array_equal(qpm(p,assume_free_nucleon=True),baseline)
    raw=qpm(P,assume_free_nucleon=True)
    expected=jnp.maximum(0.,raw*6*P['xsec']['DIS-CC-XSecScale']-ch())
    np.testing.assert_allclose(qpm(no_nuclear_correction=True),expected,rtol=2e-14)
    derivative=jax.grad(lambda p:qpm(p,assume_free_nucleon=True))(P)
    assert derivative['charm']['Charm-Mass']==0
    assert derivative['xsec']['DIS-CC-XSecScale']==0


@pytest.mark.parametrize('probe',(12,-12,14,-14,16,-16))
def test_charm_quark_masks_sum_to_inclusive(probe):
    opts=dict(probe_pdg=probe)
    values=sum(ch(hit_quark=pair,**opts) for pair in ((1,False),(1,True),(-1,True),(3,True),(-3,True)))
    np.testing.assert_allclose(values,ch(**opts),rtol=2e-14,atol=1e-30)
    assert ch(current=Current.NC,**opts)==0
    assert ch(hit_quark=(2,False),**opts)==0


@pytest.mark.parametrize('which',('charm','qpm'))
def test_zero_support_is_finite_in_compiled_parameter_products(which):
    fn,p=(ch,CP) if which=='charm' else (qpm,P)
    coordinates=jnp.asarray([[.1,.2,.5],[20.,0.,.3],[20.,.2,0.],[20.,1.,.6]])
    batch=jax.jit(jax.vmap(lambda p,point:fn(p,e=point[0],x=point[1],y=point[2]),in_axes=(None,0)))
    np.testing.assert_array_equal(batch(p,coordinates),jnp.zeros(4))
    for mode in (jax.jacfwd,jax.jacrev):
        derivative=mode(lambda p:batch(p,coordinates))(p)
        for leaf in jax.tree_util.tree_leaves(derivative):np.testing.assert_array_equal(leaf,jnp.zeros_like(leaf))


def test_massive_threshold_and_malformed_inputs_stay_distinct():
    assert ch(e=3.,lepton_mass=1.77686)==0
    assert qpm(e=.2)==0
    for x,y in ((-.1,.3),(.1,-.2),(1.1,.3),(.1,jnp.nan)):
        assert jnp.isnan(ch(x=x,y=y)) and jnp.isnan(qpm(x=x,y=y))
    with pytest.raises(ValueError):ch(probe_pdg=11)
    with pytest.raises(NotImplementedError):ch(pdf_model='LHAPDF5')


def test_native_q2_and_w_bounds_are_not_smoothed():
    c=phase.Constants();e=10.;m=.938272081;ml=.1056583745;w=3.
    lo,hi,ql,qh,above=phase.dis_limits(e,m,ml,w,current=Current.CC,charm=True,constants=c)
    assert above and lo<=w<=hi
    assert phase.dis_supported(e,m,ml,w,ql,current=Current.CC,charm=True)
    assert not phase.dis_supported(e,m,ml,w,jnp.nextafter(ql,-jnp.inf),current=Current.CC,charm=True)


def test_off_shell_support_mass_remains_distinct_from_formula_pdg_mass():
    # The native broad-domain fixture exposed HitNucMass() versus HitNucP4.M().
    # Exact native GRV numeric comparison belongs to the domain campaign; this
    # independent synthetic-grid check preserves the two distinct dependencies.
    a=ch(mass=.83)
    np.testing.assert_array_equal(a,ch(mass=.83,nucleon_mass=.938272081))
    assert not np.isclose(float(a),float(ch(mass=.83,nucleon_mass=.83)),rtol=1e-3,atol=0)
    b=qpm(mass=.83)
    np.testing.assert_array_equal(b,qpm(mass=.83,nucleon_mass=.938272081))
    assert not np.isclose(float(b),float(qpm(mass=.83,nucleon_mass=.83)),rtol=1e-3,atol=0)
