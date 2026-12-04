import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import mec_empirical_nc as nc,free_weak
from genie_diff_scanner.core.contracts import Target,Status
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre

FIXTURE=json.loads((Path(__file__).parents[1]/'audit/full-port-execution-2026-10-31/mec-general/empirical-nc-pilot-v1/empirical-normal-fixture.json').read_text())
P=jax.tree.map(lambda x:jnp.asarray(x,dtype=jnp.float64),FIXTURE['parameters'])
HBARC=FIXTURE['header']['hbarc'];AR=Target(1000180400,40,18)
OPTS=dict(target=AR,probe_pdg=14,hit_pdg=2212,radius=0.,mass=free_weak.PROTON_MASS,hbarc=HBARC)


def test_actual_native_selected_children_and_double_species_weighting():
    rule=gauss_legendre(20)
    fn=jax.jit(lambda p:nc.normal_nc_total(p,1.,rule,target=AR,probe_pdg=14,cluster='pn',hbarc=HBARC))
    native=next(x['native'] for x in FIXTURE['cases'] if x['input'][:3]==[AR.pdg,2000000201,14])
    result=fn(P)
    np.testing.assert_allclose(result.value,native['value'],rtol=2e-8)
    assert result.value_status==Status.OK and result.gradient_status==Status.OK
    ep=P['empirical'];expected=(18*native['proton_total']+22*native['neutron_total'])/40*ep['EmpiricalMEC-FracNCQE']*ep['EmpiricalMEC-FracPN_NC']*(40/12)**(ep['EmpiricalMEC-APower']-1)
    np.testing.assert_allclose(result.value,expected,rtol=2e-8)


def test_invalid_is_not_hidden_by_zero_energy_or_zero_pair_fraction():
    rule=gauss_legendre(4)
    fn=jax.jit(lambda p,e:nc.normal_nc_total(p,e,rule,target=AR,probe_pdg=14,cluster='pn',hbarc=HBARC))
    bad={**P,'ahrens':{**P['ahrens'],'QEL-Ma':jnp.nan},'empirical':{**P['empirical'],'EmpiricalMEC-FracPN_NC':0.}}
    result=fn(bad,0.)
    assert result.value_status==Status.INVALID_INPUT and np.isnan(result.value)
    zero=fn(P,0.)
    assert zero.value_status==Status.PHYSICAL_ZERO and zero.value==0.
    assert jax.grad(lambda e:fn(P,e).value)(0.)==0.


def test_point_phase_space_and_radius_are_live():
    assert nc.ahrens_local_density(P['ahrens'],1.,0.,**OPTS).value_status==Status.PHYSICAL_ZERO
    assert nc.ahrens_local_density(P['ahrens'],1.,10.,**OPTS).value_status==Status.PHYSICAL_ZERO
    fn=jax.jit(lambda r:nc.ahrens_local_density(P['ahrens'],1.,.02,**{**OPTS,'radius':r}).value)
    assert fn(0.)!=fn(2.) and jnp.isfinite(jax.grad(fn)(2.))
    invalid=nc.ahrens_local_density(P['ahrens'],0.,.1,**{**OPTS,'radius':jnp.nan})
    assert invalid.value_status==Status.INVALID_INPUT and np.isnan(invalid.value)


def test_unsupported_targets_and_parameter_consumers_are_explicit():
    with pytest.raises(NotImplementedError):
        nc.ahrens_local_density(P['ahrens'],0.,.1,**{**OPTS,'target':Target(1000010020,2,1)})
    with pytest.raises(ValueError):
        nc.ahrens_local_density({**P['ahrens'],'LocalFGM-MomMax':.5},0.,.1,**OPTS)
    with pytest.raises(ValueError):
        nc.normal_nc_total(P['ahrens'],0.,gauss_legendre(4),target=AR,probe_pdg=14,cluster='pn',hbarc=HBARC)


def test_invalid_child_cannot_be_overwritten_by_other_unqualified_child():
    result=jax.jit(lambda m:nc.normal_nc_total(P,1.,gauss_legendre(4),target=AR,probe_pdg=14,cluster='pn',hbarc=1.,proton_mass=m))(jnp.nan)
    assert result.value_status==Status.INVALID_INPUT
    assert result.gradient_status==Status.INVALID_INPUT and np.isnan(result.value)


def test_redundant_dipole_cut_at_q2_floor_preserves_derivative():
    rule=gauss_legendre(20)
    fn=jax.jit(lambda ma:nc.ahrens_local_total({**P['ahrens'],'QEL-Ma':ma},1.,rule,**OPTS).value)
    ad=jax.grad(fn)(.01);h=5e-8;fd=(fn(.01+h)-fn(.01-h))/(2*h)
    assert abs(ad-fd)*.01/abs(fn(.01))<1e-8


def test_coincident_interior_dipole_panels_preserve_native_integral_derivative():
    rule=gauss_legendre(20);centre=P['ahrens']['QEL-Mv']
    fn=jax.jit(lambda ma:nc.ahrens_local_total({**P['ahrens'],'QEL-Ma':ma},1.,rule,**OPTS).value)
    ad=jax.grad(fn)(centre);h=5e-6;fd=(fn(centre+h)-fn(centre-h))/(2*h)
    assert abs(ad-fd)*centre/abs(fn(centre))<1e-8
