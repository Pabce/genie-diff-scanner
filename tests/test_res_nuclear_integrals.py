"""Independent algebra and measure checks; no native integral qualification."""
from pathlib import Path
import json
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import res_nuclear as n,res_nuclear_integrals as ni,res_weak as rs


def fixture():
    root=Path(__file__).resolve().parents[1]
    d=json.loads((root/'audit/full-port-execution-2026-10-31/weak-res/rs-qualified-v1/pilot-values.json').read_text())
    c=dict(d['constants']);c.update(masses=tuple(c['masses']),widths=tuple(c['widths']))
    return d['parameters']['NC'],rs.Constants(**c),tuple(d['counts'])


@pytest.mark.parametrize('family',['RS','BSKLN','MK'])
def test_pauli_root_and_implicit_derivative(family):
    w=1.15;m=.939;mpi=.139;kf=.22
    def momentum(x):
        u=x if family=='MK' else x+((w*w-m*m+x)/(2*m))**2
        return jnp.sqrt(((w*w-m*m-u)/(2*w))**2+u)
    q=np.sqrt(((w*w-m*m+mpi*mpi)/(2*w))**2-mpi*mpi)
    roots,present=ni.pauli_interfaces(w,kf,family=family,nucleon_mass=m,pion_mass=mpi)
    derivative=jax.jacfwd(lambda k:ni.pauli_interfaces(w,k,family=family,nucleon_mass=m,pion_mass=mpi)[0])(kf)
    assert np.any(present)
    for i,sign in enumerate((-1,1)):
        if not present[i]:continue
        target=2*kf+sign*q
        lo,hi=0.,10.
        for _ in range(80):
            mid=(lo+hi)/2
            if float(momentum(mid))<target:lo=mid
            else:hi=mid
        np.testing.assert_allclose(roots[i],(lo+hi)/2,rtol=2e-13,atol=1e-15)
        np.testing.assert_allclose(derivative[i],2/jax.grad(momentum)(roots[i]),rtol=2e-13)


def test_constant_density_area_and_no_artificial_kf_derivative(monkeypatch):
    p,c,counts=fixture();spec=n.NuclearSpec('RS',12,6,2112,'WQ2')
    monkeypatch.setattr(rs,'_raw',lambda p,c,e,w,q2,**kw:jnp.ones_like(e+w+q2))
    monkeypatch.setattr(n,'multiplier',lambda w,q2,**kw:n.PauliResult(jnp.ones_like(w+q2),jnp.asarray(True),jnp.asarray(True)))
    lower,upper=1.1,1.3;m=c.neutron_mass
    def prediction(energy,kf):
        return ni.integral(p,energy,spec=spec,current='NC',probe=14,hit=2112,resonance=0,
             counts=counts,constants=c,table={1000060120:jnp.array([kf,kf])},w_lower=lower,w_upper=upper,
             w_order=24,q_order=40).value
    def exact(energy):
        s=m*m+2*m*energy;a=2*energy/(m+2*energy)
        return a*(s*(upper-lower)-(upper**3-lower**3)/3)-c.q2_min*(upper-lower)
    fn=jax.jit(prediction)
    for kf in (.1,.228,.4):
        value,grad=jax.value_and_grad(fn,argnums=(0,1))(5.,kf)
        np.testing.assert_allclose(value,exact(5.),rtol=3e-12)
        np.testing.assert_allclose(grad[0],jax.grad(exact)(5.),rtol=3e-12)
        np.testing.assert_allclose(grad[1],0.,atol=1e-12)


def test_empty_support_and_invalid_active_inputs_remain_distinct():
    p,c,counts=fixture();spec=n.NuclearSpec('RS',12,6,2112,'WQ2');table={1000060120:jnp.array([.228,.228])}
    kwargs=dict(spec=spec,current='NC',probe=14,hit=2112,resonance=0,counts=counts,constants=c,
                table=table,w_order=4,q_order=4)
    fn=lambda e:ni.integral(p,e,**kwargs).value
    value,derivative=jax.value_and_grad(fn)(1e-7)
    assert float(value)==float(derivative)==0.
    bad=ni.integral(p,1e-7,**dict(kwargs,table={1000060120:jnp.array([.228,jnp.nan])}))
    assert not bool(bad.valid) and np.isnan(bad.value)
    bad=ni.integral(p,jnp.inf,**kwargs)
    assert not bool(bad.valid) and np.isnan(bad.value)


def test_bskln_zero_width_transfer_panels_have_finite_value_and_gradient():
    root=Path(__file__).resolve().parents[1]
    d=json.loads((root/'audit/full-port-execution-2026-10-31/weak-res/bskln-pilot-v2/BRS-pilot.json').read_text())
    p=d['parameters']['CC'];c=dict(d['constants']);c.update(masses=tuple(c['masses']),widths=tuple(c['widths']))
    spec=n.NuclearSpec('BSKLN',12,6,2112,'WQ2')
    def fn(ma):
        return ni.integral(dict(p,**{'RES-Ma':ma}),1.5,spec=spec,current='CC',probe=14,hit=2112,
             resonance=0,counts=tuple(d['counts']),constants=rs.Constants(**c),
             table={1000060120:jnp.array([.228,.228])},w_order=8,q_order=8).value
    value,derivative=jax.jit(jax.value_and_grad(fn))(p['RES-Ma'])
    assert np.isfinite(value) and value>0 and np.isfinite(derivative)
