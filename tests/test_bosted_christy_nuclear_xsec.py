"""Nuclear composition and malformed-versus-zero contracts independent of native grids."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import bosted_christy as response,bosted_christy_xsec as free,bosted_christy_nuclear as nucleus,bosted_christy_nuclear_xsec as m
ROOT=Path(__file__).resolve().parents[1]


def fixture():
    meta=json.loads((ROOT/'audit/full-port-execution-2026-10-31/bosted-christy/nuclear-helpers-v2/fixture-mec1.json').read_text())['native'][0]
    p={k:jnp.asarray(v) for k,v in (meta['response_parameters']|meta['free_parameters']).items()}
    p.update({k:jnp.asarray(v['value']) for k,v in meta['registry'].items() if k.startswith(m.MAP_PREFIXES)})
    c=free.Constants(response.Constants(**meta['constants']),**meta['cross_section_constants'])
    table=json.loads((ROOT/'audit/full-port-execution-2026-10-31/bosted-christy/nuclear-source-v1/table-extraction.json').read_text())['tables']
    t=nucleus.SmearingTables(*(jnp.asarray(table[k]) for k in ('fyp','xxp','fyd','avpz','avp2','fydf','avp2f')))
    return p,c,t


def fake_helpers(monkeypatch):
    monkeypatch.setattr(nucleus,'smear_a',lambda *a,**kw:nucleus.SmearA(2.,3.,4.,1.))
    monkeypatch.setattr(nucleus,'smear_d',lambda *a,is_deuterium=False,**kw:nucleus.SmearD(3. if is_deuterium else 2.,.0 if is_deuterium else .25,0.,0.))
    monkeypatch.setattr(nucleus,'mec2009',lambda *a,**kw:7.)
    monkeypatch.setattr(nucleus,'emc',lambda *a,**kw:1.5)
    monkeypatch.setattr(free,'density',lambda *a,**kw:free.Result(1.,Status.OK,Status.UNQUALIFIED,jnp.nan))


def test_nuclear_isospin_afit_mec_and_emc_order(monkeypatch):
    fake_helpers(monkeypatch);p,c,t=fixture();e,w,q=10.,1.4,.6;mass=p[response.PREFIX+'PM'];a=p[response.PREFIX+'Afit'];x=q/(w*w-mass*mass+q)
    result=m.raw(p,e,w,q,mass_number=40,charge=18,use_mec=True,constants=c,tables=t)
    fit=sum(a[i]*x**i for i in range(6));factor=(a[6]+(a[7]*w+a[8]*w*w)/(a[9]+a[10]*q))**2
    expected=((2*18*3+(40-2*18)*(2*3-2))/mass*fit*factor+7)*1.5
    np.testing.assert_allclose(result[1],expected,rtol=3e-15)
    np.testing.assert_allclose(result[2],.25*(a[11]+a[12]*40),rtol=3e-15)


def test_deuterium_uses_two_per_nucleon_responses_and_proton_ratio(monkeypatch):
    fake_helpers(monkeypatch);p,c,t=fixture()
    v,w1,ratio,ep=m.raw(p,10.,1.4,.6,mass_number=2,charge=1,use_mec=False,constants=c,tables=t)
    np.testing.assert_allclose(w1,2*3/p[response.PREFIX+'PM']*1.5,rtol=2e-15)
    assert ratio==.25
    nu=10.-ep;sin2=.6/(4*10*ep);w2=w1*(1+ratio)/(1+nu*nu/.6)
    lab=4*ep*ep*c.alpha*c.alpha/.6**2*(2*w1*sin2+w2*(1-sin2))
    np.testing.assert_allclose(v,lab*1.4*np.pi/(10*ep*p[response.PREFIX+'PM']),rtol=2e-15)


def test_cut_zero_invalid_and_signed_child_contracts(monkeypatch):
    fake_helpers(monkeypatch);p,c,t=fixture();kw=dict(mass_number=12,charge=6,probe=11,use_mec=True,constants=c,tables=t)
    p=p|{response.PREFIX+'Wmin':1.2}
    zero=m.density(p,10.,1.1,.6,**kw);assert zero.value==0 and zero.value_status==Status.PHYSICAL_ZERO
    bad=m.density(p|{response.PREFIX+'AM':np.nan},10.,1.1,.6,**kw);assert np.isnan(bad.value) and bad.value_status==Status.INVALID_INPUT
    monkeypatch.setattr(nucleus,'emc',lambda *a,**kw:-1.)
    signed=m.density(p,10.,1.4,.6,**kw);assert signed.value<0 and signed.value_status==Status.UNQUALIFIED
    with pytest.raises(ValueError):m.density(p,10.,1.4,.6,**(kw|{'tables':t[:-1]}))
    with pytest.raises(NotImplementedError):m.native_total()
