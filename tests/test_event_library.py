import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
import pytest
from genie_diff_scanner.numerics.root_graph import Graph,evaluate
from genie_diff_scanner.models.event_library import total,differential
from genie_diff_scanner.core import Status

def test_native_unsorted_extrapolation_retains_first_secondary_candidate():
    g=Graph([1.,5.,2.,4.],[1.,25.,4.,16.])
    # Native above-range neighbors are 5 and 1, not the sorted pair 5 and 4.
    assert evaluate(g,6.).value==31.
    assert evaluate(g,3.).value==10.
    assert evaluate(g,2.).value==4.

def test_sorted_graph_extrapolation_and_live_energy_derivative():
    g=Graph([1.,2.,4.,5.],[1.,4.,16.,25.],True)
    assert evaluate(g,6.).value==34.
    np.testing.assert_allclose(jax.grad(lambda e:evaluate(g,e).value)(3.),6.)
    assert evaluate(g,2.).knot

def test_empty_singleton_and_duplicate_graphs_keep_native_values():
    assert evaluate(Graph([],[]),2.).value==0
    assert evaluate(Graph([1.],[3.]),2.).value==3
    g=Graph([1.,1.],[2.,4.]);assert evaluate(g,1.).value==2 and evaluate(g,0.).value==2

def test_nc_sign_routing_per_nucleus_and_missing_assets():
    g=Graph([1.,2.],[2.,4.],True);graphs={(1000060120,14,'NC'):g}
    r=total(graphs,1.5,target_pdg=1000060120,probe_pdg=16,current='NC',graph_unit=2.)
    assert r.values[0]==6.
    assert total(graphs,1.5,target_pdg=1000060120,probe_pdg=-16,current='NC',graph_unit=2.).value_status[0]==Status.MISSING_ASSET
    assert total(graphs,1.5,target_pdg=1000060120,probe_pdg=16,current='EM',graph_unit=2.).value_status[0]==Status.UNSUPPORTED
    with pytest.raises(NotImplementedError,match='no differential'):differential()


def test_portable_export_hash_and_native_sorted_bit_are_strict(tmp_path):
    import hashlib,json
    from genie_diff_scanner.assets.event_library import load
    payload=dict(schema_version=1,native_asset_sha256='0'*64,root_version='6.40.00',graphs=[dict(target_pdg=1000060120,probe_pdg=14,current='NC',sorted_x=True,x=[2.,1.],y=[4.,2.])])
    path=tmp_path/'graphs.json';path.write_text(json.dumps(payload));sha=hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError,match='identity'):load(path,expected_sha256='1'*64)
    with pytest.raises(ValueError,match='automatic repair'):load(path,expected_sha256=sha)
