from dataclasses import replace
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import nuclear_qel_local as l,nuclear_qel_com as q,nuclear_general as n,nuclear_radial as r,free_weak as w
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre

ROOT=Path(__file__).resolve().parents[1]
def fixture(probe=14,mode='UseNuclearModel'):
    rows=[json.loads(line) for line in (ROOT/'audit/full-port-execution-2026-10-31/nuclear-qel-angles/integrals-qualified-v2/baseline-1e-10.jsonl').read_text().splitlines()]
    meta=rows[0];row=next(row for row in rows[1:] if row['probe']==probe and row['binding_mode']==mode and row['a']==12)
    medium=l.Medium(row['nucleus_mass'],row['remnant_mass'],row['isobar_mass'],meta['local_hbarc'],meta['pauli_hbarc'])
    p={key:float(value['value']) for name in ('elastic_registry','axial_registry','registry') for key,value in meta[name].items() if key in w.cc_parameter_keys()}
    return p,medium,q.Spec(n.Target(12,6,probe>0),probe,mode)


def test_orientation_measure_normalization_and_threshold_loss():
    _,medium,spec=fixture()
    full=l.orientation_rule(.2,.025,1.3,medium,spec,.8,order=32)
    assert bool(full.valid)
    assert float(full.threshold_fraction)==1
    assert float(jnp.sum(full.weights))==pytest.approx(1.,abs=2e-14)
    assert float(jnp.dot(full.weights,full.cosine))==pytest.approx(0.,abs=2e-14)
    assert float(jnp.dot(full.weights,full.cosine**2))==pytest.approx(1/3,abs=2e-14)
    tau=replace(spec,probe_pdg=16)
    partial=l.orientation_rule(.3,.025,1.3,medium,tau,3.5,order=32)
    assert 0<float(partial.threshold_fraction)<1
    assert float(jnp.sum(partial.weights))==pytest.approx(float(partial.threshold_fraction),rel=2e-14)
    initial=l.state(.3,.025,0.,1.3,medium,tau);eb=q.bind(initial,tau,w.NEUTRON_MASS).energy
    high=2*partial.threshold_fraction-1
    assert float(eb**2-.3**2+2*3.5*(eb-.3*high))==pytest.approx((w.PROTON_MASS+w.LEPTON_MASSES[16])**2,rel=2e-14)
    fn=lambda energy:l.orientation_rule(.3,.025,1.3,medium,tau,energy,order=32).threshold_fraction
    ad=float(jax.grad(fn)(3.5));fd=float((fn(3.5+1e-5)-fn(3.5-1e-5))/(2e-5))
    assert ad==pytest.approx(fd,rel=2e-9)


def test_pauli_join_preserves_partial_masses_and_live_endpoint_cancellation():
    _,medium,spec=fixture();local=n.LocalParameters(1.0005,.70037,.2);rp=r.RadialParameters(1.4,.0317)
    rs=r.RadialSpec(n.HistogramSpec.at(local.pmax),momentum_dependent=True,force_positive=True)
    rule,degenerate=l.momentum_rule(local,rp,medium,spec,rs,1.3,order=8)
    assert bool(rule.valid) and not bool(degenerate)
    assert float(jnp.sum(rule.weights))==pytest.approx(1.,abs=2e-14)
    assert 0<float(jnp.sum(rule.weights[:8]))<1
    def moment(hbarc):
        part,_=l.momentum_rule(local,rp,medium._replace(pauli_hbarc=hbarc),spec,rs,1.3,order=8)
        return jnp.sum(part.weights*part.momentum**2)
    assert float(jax.jit(jax.grad(moment))(medium.pauli_hbarc))==pytest.approx(0.,abs=2e-12)
    exact=r.conditional_rule(local,rp,spec.target,w.NEUTRON_MASS,1.3,rs,gauss_legendre(8),hbarc=medium.local_hbarc)
    assert float(moment(medium.pauli_hbarc))==pytest.approx(float(jnp.dot(exact.weights,exact.momentum**2)),rel=3e-13)


def test_q2_floor_orientation_crossing_solves_physical_rest_limits():
    _,medium,spec=fixture(mode='OnShell')
    rule=l.orientation_rule(.2,.025,1.3,medium,spec,.5,order=8)
    interior=[float(edge) for edge in rule.edges if -1<float(edge)<1]
    assert len(interior)==1
    eb=np.sqrt(w.NEUTRON_MASS**2+.2**2)
    rest=.5*(eb-.2*interior[0])/w.NEUTRON_MASS
    lo,hi,allowed=w.weak_q2_limits(rest,w.NEUTRON_MASS,w.PROTON_MASS,w.LEPTON_MASSES[14],q2_min=0.)
    assert bool(allowed)
    assert min(abs(float(lo)-w.NATIVE_Q2_MIN),abs(float(hi)-w.NATIVE_Q2_MIN))<2e-14


def test_fixed_radius_raw_contract_and_below_threshold_zero():
    p,medium,spec=fixture();local=n.LocalParameters(.4005,.35037,.2);rp=r.RadialParameters(1.4,.025);rs=r.RadialSpec(n.HistogramSpec.at(local.pmax))
    fn=jax.jit(lambda energy:l.fixed_radius(p,local,rp,medium,replace(spec,probe_pdg=16),rs,energy,1.3,momentum_order=3,orientation_order=3,angular_order=4,phi_order=4))
    got=fn(.1)
    assert float(got.total)==0 and np.isnan(got.errors[0])
    assert float(jax.grad(lambda e:fn(e).total)(.1))==0
    invalid=l.fixed_radius(p,local,rp._replace(removal=jnp.nan),medium,spec,rs,.8,1.3,momentum_order=2,orientation_order=2,angular_order=2,phi_order=2)
    assert np.isnan(invalid.total)
