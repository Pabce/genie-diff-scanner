"""Free weak invariants and independent native fixtures, no GENIE runtime."""
from pathlib import Path
import json
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models.free_weak import (llewellyn_smith_cc,ahrens_nc,ls_cc_form_factors,weak_q2_limits,q2_integral,LEPTON_MASSES,PROTON_MASS,NEUTRON_MASS)

FIXTURES=json.loads((Path(__file__).resolve().parents[1]/'audit/full-port-execution-2026-10-31/weak/fixtures.json').read_text())['models']
def fixture(family):return next(x for x in FIXTURES if x['family']==family)

@pytest.mark.parametrize('family',['CC','NC'])
def test_independent_native_values_all_flavors_and_signs(family):
    f=fixture(family);p=f['parameters'];m=f['masses'];rows=f['native_rows']
    for probe,hit in sorted({(r['probe'],r['hit']) for r in rows}):
        selected=[r for r in rows if (r['probe'],r['hit'])==(probe,hit)]
        e=jnp.array([r['energy'] for r in selected]);q=jnp.array([r['q2'] for r in selected])
        if family=='CC':
            v=llewellyn_smith_cc(p,e,q,probe_pdg=probe,hit_pdg=hit,initial_mass=m[str(hit)],final_mass=m[str(2212 if hit==2112 else 2112)],lepton_mass=m[str(abs(probe)-1)])
        else:v=ahrens_nc(p,e,q,probe_pdg=probe,hit_pdg=hit,mass=m[str(hit)])
        np.testing.assert_allclose(v,[r['value'] for r in selected],rtol=2e-10,atol=1e-24)


def test_cc_cvc_and_pion_pole_sign_normalizations():
    p=fixture('CC')['parameters'];f=ls_cc_form_factors(p,jnp.array(0.),NEUTRON_MASS)
    np.testing.assert_allclose(f[:3],[1.,p['AnomMagnMoment-P']-p['AnomMagnMoment-N']-1.,p['QEL-FA0']],atol=1e-14)
    np.testing.assert_allclose(f[3],2*NEUTRON_MASS**2*p['QEL-FA0']/fixture('CC')['pion_mass']**2,rtol=1e-14)
    assert float(f[3])<0


def test_cc_interference_sign_in_equal_mass_limit():
    p=fixture('CC')['parameters'];opts=dict(initial_mass=.939,final_mass=.939,lepton_mass=0.)
    nu=llewellyn_smith_cc(p,1.,.3,probe_pdg=14,hit_pdg=2112,**opts)
    anti=llewellyn_smith_cc(p,1.,.3,probe_pdg=-14,hit_pdg=2212,**opts)
    assert nu>anti>0


@pytest.mark.parametrize('probe',[12,-12,14,-14,16,-16])
def test_cc_mass_threshold_and_scale_derivative(probe):
    p=fixture('CC')['parameters'];hit=2112 if probe>0 else 2212
    mi=NEUTRON_MASS if hit==2112 else PROTON_MASS;mf=PROTON_MASS if hit==2112 else NEUTRON_MASS
    ml=LEPTON_MASSES[abs(probe)];threshold=max(0.,((mf+ml)**2-mi**2)/(2*mi))
    if threshold>0:
        assert float(llewellyn_smith_cc(p,.99*threshold,.1,probe_pdg=probe,hit_pdg=hit))==0.
    fn=lambda scale:llewellyn_smith_cc(dict(p,**{'QEL-CC-XSecScale':scale}),10.,.5,probe_pdg=probe,hit_pdg=hit)
    np.testing.assert_allclose(jax.grad(fn)(1.),fn(1.),rtol=1e-14)


def test_nc_flavor_independence_and_targets():
    p=fixture('NC')['parameters']
    for hit in (2212,2112):
        for sign in (1,-1):
            v=[ahrens_nc(p,1.,.3,probe_pdg=sign*probe,hit_pdg=hit) for probe in (12,14,16)]
            np.testing.assert_array_equal(v,[v[0]]*3)


def test_invalid_inputs_and_unsupported_dependencies_do_not_become_zero():
    cc=fixture('CC')['parameters'];nc=fixture('NC')['parameters']
    with pytest.raises(ValueError):llewellyn_smith_cc(cc,1.,.3,probe_pdg=14,hit_pdg=2212)
    with pytest.raises(ValueError):llewellyn_smith_cc(dict(cc,**{'QEL-NC-XSecScale':1.}),1.,.3,probe_pdg=14,hit_pdg=2112)
    with pytest.raises(ValueError):ahrens_nc(nc,1.,.3,probe_pdg=11,hit_pdg=2212)
    for bad in (float('nan'),float('inf'),-1.):
        assert np.isnan(llewellyn_smith_cc(cc,bad,.3,probe_pdg=14,hit_pdg=2112))
        assert np.isnan(q2_integral('AhrensNC',nc,bad,probe_pdg=14,hit_pdg=2212))
    assert np.isnan(q2_integral('AhrensNC',nc,2.,probe_pdg=14,hit_pdg=2212,q2_upper=float('inf')))


@pytest.mark.parametrize('model,family,probe,hit',[('LlewellynSmithCC','CC',16,2112),('LlewellynSmithCC','CC',-14,2212),('AhrensNC','NC',14,2212)])
def test_log_integrals_and_moving_energy_boundaries(model,family,probe,hit):
    p=fixture(family)['parameters']
    opts=dict(probe_pdg=probe,hit_pdg=hit)
    strong=q2_integral(model,p,20.,order=128,**opts)
    coarse=q2_integral(model,p,20.,order=64,**opts)
    linear=q2_integral(model,p,20.,order=512,coordinate='linear_q2',**opts)
    np.testing.assert_allclose(coarse,strong,rtol=2e-8,atol=1e-22)
    np.testing.assert_allclose(linear,strong,rtol=2e-6,atol=1e-22)
    fn=lambda energy:q2_integral(model,p,energy,order=96,**opts)
    ad=jax.grad(fn)(5.);h=1e-4
    np.testing.assert_allclose(ad,(fn(5.+h)-fn(5.-h))/(2*h),rtol=2e-5,atol=1e-18)



def test_cc_rejects_native_form_factor_singularity_even_below_threshold():
    p=dict(fixture('CC')['parameters'],**{'AnomMagnMoment-P':0.})
    assert np.isnan(llewellyn_smith_cc(p,5.,.2,probe_pdg=14,hit_pdg=2112))
    assert np.isnan(q2_integral('LlewellynSmithCC',p,.1,probe_pdg=16,hit_pdg=2112))



def test_invalid_pion_mass_is_not_masked_by_below_threshold_integral():
    p=fixture('CC')['parameters']
    for mass in (float('nan'),float('inf'),-1.,0.):
        assert np.isnan(llewellyn_smith_cc(p,.1,.2,probe_pdg=16,hit_pdg=2112,pion_mass=mass))
        assert np.isnan(q2_integral('LlewellynSmithCC',p,.1,probe_pdg=16,hit_pdg=2112,pion_mass=mass))


@pytest.mark.parametrize('probe,hit',[(16,2112),(-16,2212)])
def test_below_tau_threshold_integral_has_zero_energy_derivative(probe,hit):
    p=fixture('CC')['parameters']
    for coordinate in ('log_q2','linear_q2'):
        fn=lambda energy:q2_integral('LlewellynSmithCC',p,energy,probe_pdg=probe,hit_pdg=hit,coordinate=coordinate)
        for energy in (.1,.5,3.):
            assert float(fn(energy))==0.
            assert float(jax.grad(fn)(energy))==0.
            assert float(jax.jvp(fn,(energy,),(1.,))[1])==0.
