import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_nieves_medium as model,nuclear_nieves as plain,nuclear_qel_com as com,nuclear_general as nuclear,free_weak
from genie_diff_scanner.core.contracts import Status


def fixture():
    p=Path(__file__).resolve().parents[1]/'audit/full-port-execution-2026-10-31/nuclear-nieves/medium-pilot-v2/pauli-1.jsonl'
    meta,*rows=map(json.loads,p.read_text().splitlines())
    parameters={k:float(v['value']) for group in ('registry','elastic_registry','axial_registry') for k,v in meta[group].items() if k in free_weak.cc_parameter_keys()}
    return meta,rows,parameters


def state_spec(row):
    state=com.State(*(jnp.asarray(row[k]) for k in ('momentum','removal_input','nucleus_mass','remnant_mass','isobar_mass','kf_initial','kf_final','pauli_kf')))
    spec=com.Spec(nuclear.Target(row['a'],row['z'],row['probe']>0),row['probe'],row['binding_mode'],True)
    return state,spec


def test_signed_native_response_remains_unqualified():
    meta,rows,p=fixture();row=next(r for r in rows if r['value']<0);state,spec=state_spec(row)
    value=model.differential(p,state,spec,row['energy'],row['cosine'],row['phi'],radius=row['radius'],hbarc=meta['pauli_hbarc'])
    assert value.value_status[0]==Status.UNQUALIFIED and value.values[0]<0
    np.testing.assert_allclose(value.values[0],row['value'],rtol=3e-11,atol=0.)


def test_on_shell_removes_rpa_and_radius_dependence():
    meta,rows,p=fixture();row=next(r for r in rows if r['binding_mode']=='OnShell' and r['value']>0);state,spec=state_spec(row)
    call=lambda radius:model.differential(p,state,spec,row['energy'],row['cosine'],row['phi'],radius=radius,hbarc=meta['pauli_hbarc']).values[0]
    baseline=plain.differential(p,state,spec,row['energy'],row['cosine'],row['phi'],lindhard_kf_initial=jnp.nan,lindhard_kf_final=jnp.nan).values[0]
    np.testing.assert_allclose(call(jnp.nan),baseline,rtol=2e-14)
    assert jax.grad(call)(1.3)==0


def test_invalid_active_radius_cannot_be_hidden_by_threshold_zero():
    meta,rows,p=fixture();row=next(r for r in rows if r['binding_mode']=='UseNuclearModel');state,spec=state_spec(row)
    value=model.differential(p,state,spec,.0001,.6,.9,radius=jnp.nan)
    assert value.value_status[0]==Status.INVALID_INPUT and np.isnan(value.values[0])
