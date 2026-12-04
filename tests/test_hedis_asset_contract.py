"""Exact HEDIS snapshots cannot silently accept malformed dimensions or state."""
import hashlib
import jax
import numpy as np
import pytest
from genie_diff_scanner.assets import hedis_sf


def load(payload, **kwargs):
    return hedis_sf.read_bytes(payload,expected_sha256=hashlib.sha256(payload).hexdigest(),
                               x=kwargs.get('x',[.1,.5]),q2=kwargs.get('q2',[1.,4.]))


def test_explicit_axes_and_native_component_order():
    jax.config.update('jax_enable_x64',True)
    table=load(b'1 2 3 4 11 12 13 14 21 22 23 24')
    np.testing.assert_array_equal(table.values[0,0,0],[1,11,21])
    np.testing.assert_array_equal(table.values[0,1,1],[4,14,24])
    np.testing.assert_array_equal(hedis_sf.evaluate_tables(table,.01,10.)[0],[3,13,23])
    assert np.isnan(hedis_sf.evaluate_tables(table,float('nan'),1.)).all()


@pytest.mark.parametrize('payload',[b'0 '*11,b'0 '*13,b'nan '+b'0 '*11,b'inf '+b'0 '*11,b'bad '+b'0 '*11])
def test_no_partial_or_nonfinite_snapshot(payload):
    jax.config.update('jax_enable_x64',True)
    with pytest.raises(ValueError):load(payload)


@pytest.mark.parametrize('axes',[{'x':[.1,.1]},{'x':[.1,1.1]},{'x':[0.,.5]},
                                 {'q2':[1.,0.]},{'q2':[1.,float('inf')]},{'x':[.1]}])
def test_no_ambiguous_construction_axes(axes):
    jax.config.update('jax_enable_x64',True)
    with pytest.raises(ValueError,match='axes'):load(b'0 '*12,**axes)


def test_exact_immutable_payload():
    jax.config.update('jax_enable_x64',True)
    payload=b'0 '*12
    with pytest.raises(ValueError,match='hash'):
        hedis_sf.read_bytes(payload,expected_sha256='0'*64,x=[.1,.5],q2=[1.,4.])
    with pytest.raises(TypeError,match='Immutable'):
        load(bytearray(payload))
