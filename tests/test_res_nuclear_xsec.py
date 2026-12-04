"""Bounded cached-native checks of the stationary density composition."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import res_nuclear as n,res_nuclear_xsec as full,res_weak as rs,res_mk as mk

BASE=Path(__file__).resolve().parents[1]/'audit/full-port-execution-2026-10-31/weak-res'


def fixture(family,dim):
    data=json.loads((BASE/'nuclear-pilot-v2'/(family+'-table-fixture.json')).read_text())
    row,expected=next((r,v) for r,v in zip(data['rows'],data['native'][1:])
                      if r[:4]==[12,6,2112,12] and r[4]==0 and r[7:9]==[1.15,.03] and r[11]==dim)
    template=json.loads((BASE/({'RS':'rs-qualified-v1/pilot-values.json',
        'BSKLN':'bskln-pilot-v2/BRS-pilot.json','MK':'mk-angular-xml-v1/native-fixture.json'}[family])).read_text())
    constants=dict(template['constants'])
    for key in ('masses','widths'):constants[key]=tuple(constants[key])
    c=mk.Constants(**constants) if family=='MK' else rs.Constants(**constants)
    table={int(k):jnp.asarray(v) for k,v in data['native'][0]['table'].items()}
    spec=n.NuclearSpec(family,12,6,2112,'WQ2ctp' if dim==3 else 'WQ2ctpphi' if dim==4 else 'WQ2')
    return row,expected,template,c,table,spec


@pytest.mark.parametrize('family,dim',[('RS',2),('BSKLN',2),('MK',3),('MK',4)])
def test_density_matches_independent_native_state(family,dim):
    row,expected,t,c,table,spec=fixture(family,dim)
    _,_,hit,probe,_,index,e,w,q,ct,phi,_,_=row
    if family=='MK':
        value=full.mk_density(t['parameters']['CC'],e,w,q,ct,spec=spec,channel=index,probe=probe,
              branching=tuple(t['branching']),constants=c,phi=phi if dim==4 else None,table=table)
    else:
        fn=full.rs_density if family=='RS' else full.bskln_density
        value=fn(t['parameters']['CC'],e,w,q,spec=spec,current='CC',probe=probe,hit=hit,
                 resonance=index,counts=tuple(t['counts']),constants=c,table=table)
    np.testing.assert_allclose(value,expected['value'],rtol=2e-9,atol=1e-27)


def test_invalid_selected_table_never_becomes_threshold_zero():
    _,_,t,c,table,spec=fixture('RS',2)
    table={**table,1000060120:jnp.array([.228,jnp.nan])}
    value=full.rs_density(t['parameters']['CC'],.01,1.15,.03,spec=spec,current='CC',probe=12,
                         hit=2112,resonance=0,counts=tuple(t['counts']),constants=c,table=table)
    assert np.isnan(value)


def test_open_zero_support_has_zero_energy_derivative():
    _,_,t,c,table,spec=fixture('RS',2)
    fn=lambda e:full.rs_density(t['parameters']['CC'],e,1.15,.03,spec=spec,current='CC',probe=12,
                        hit=2112,resonance=0,counts=tuple(t['counts']),constants=c,table=table)
    assert float(fn(.01))==0.
    assert float(jax.grad(fn)(.01))==0.


def test_mismatched_nuclear_measure_rejected():
    _,_,t,c,table,_=fixture('MK',3)
    spec=n.NuclearSpec('MK',12,6,2112,'WQ2ctpphi')
    with pytest.raises(ValueError,match='measure'):
        full.mk_density(t['parameters']['CC'],20.,1.15,.03,.2,spec=spec,channel=2,probe=12,
                        branching=tuple(t['branching']),constants=c,table=table)
