from pathlib import Path
import json
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_nieves as n, nuclear_qel_com as c, nuclear_general as g, free_weak as w
from genie_diff_scanner.core.contracts import Status


def inputs(probe=14,mode='UseNuclearModel'):
    root=Path(__file__).resolve().parents[1]
    meta=json.loads((root/'audit/full-port-execution-2026-10-31/nuclear-nieves/tensor-pilot-v2/native.jsonl').read_text().splitlines()[0])
    parameters={k:float(v['value']) for section in ('elastic_registry','axial_registry','registry') for k,v in meta[section].items() if k in w.cc_parameter_keys()}
    state=c.State(jnp.array([.13,-.08,.2]),.025,11.174862,10.254,11.176,.22,.24,.24)
    return parameters,state,c.Spec(g.Target(12,6,probe>0),probe,mode)


def test_transfer_rotation_is_orthogonal_and_aligns_direction():
    for transfer in (jnp.array([.2,-.4,.8]),jnp.array([0.,0.,1.]),jnp.array([0.,0.,-1.])):
        basis=jnp.eye(4)[:3]
        matrix=np.stack([n.rotate_to_transfer(v,transfer)[:3] for v in basis]).T
        np.testing.assert_allclose(matrix.T@matrix,np.eye(3),rtol=0,atol=4e-16)
        np.testing.assert_allclose(matrix@np.asarray(transfer),[0.,0.,np.linalg.norm(transfer)],rtol=0,atol=3e-16)


def test_forbidden_open_domain_and_invalid_active_fermi_input():
    p,state,spec=inputs(16)
    f=lambda energy:n.differential(p,state,spec,energy,.2,.9,lindhard_kf_initial=.24,lindhard_kf_final=.22).total
    assert float(f(.2))==0. and float(jax.grad(f)(.2))==0.
    result=n.differential(p,state,spec,.2,.2,.9,lindhard_kf_initial=jnp.nan,lindhard_kf_final=.22)
    assert int(result.value_status[0])==Status.INVALID_INPUT and np.isnan(result.total)


def test_assume_free_disables_lindhard_inputs_and_keeps_raw_status():
    p,state,spec=inputs(mode='OnShell')
    result=n.differential(p,state,spec,1.,.2,.9,lindhard_kf_initial=jnp.nan,lindhard_kf_final=jnp.nan)
    assert result.values.shape==(1,) and np.isfinite(result.total) and float(result.total)>0
    assert int(result.gradient_status[0])==Status.UNQUALIFIED and np.isnan(result.errors[0])
