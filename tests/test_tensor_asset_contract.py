"""Pinned native loader defects cannot masquerade as nominal tensor support."""
from pathlib import Path
from genie_diff_scanner.genie_paths import genie_data_root
import jax
import numpy as np
import pytest
from genie_diff_scanner.assets.tensors import read_tensor, read_tensor_bytes

DATA = genie_data_root()/'evgen/hadron_tensors/crpa_susav2'


@pytest.mark.skipif(not DATA.exists(), reason='Externally supplied native tensor assets unavailable')
def test_nominal_weak_fullall_files_are_explicitly_invalid():
    jax.config.update('jax_enable_x64', True)
    for target in ('1000060120','1000080160'):
        with pytest.raises(ValueError, match='native tensor parser failure'):
            read_tensor(DATA/f'SuSAv2_{target}_MEC_FullAll.dat')


@pytest.mark.skipif(not DATA.exists(), reason='Externally supplied native tensor assets unavailable')
def test_total_em_tail_requires_exact_opt_in():
    jax.config.update('jax_enable_x64', True)
    payload = (DATA/'SuSAv2_1000060120_QE_EM.dat').read_bytes()
    with pytest.raises(ValueError, match='Malformed tensor payload'):
        read_tensor_bytes(payload)
    asset = read_tensor_bytes(payload, policy='g21_verified_zero_tail')
    assert asset.compatibility_zero_rows == 401
    np.testing.assert_array_equal(asset.tensor.values[-1], 0.)
    with pytest.raises(ValueError, match='Malformed tensor payload'):
        read_tensor_bytes(payload+b'\n', policy='g21_verified_zero_tail')


def test_verified_bytes_reader_does_not_need_a_path():
    jax.config.update('jax_enable_x64', True)
    payload = b'# synthetic\n6 12 diagnostic 2 2 0 0 1 0 0 1\n'+b'0 0 0 0 0\n'*4
    asset = read_tensor_bytes(payload)
    assert asset.path == '<bytes>'
    assert asset.tensor.values.shape == (2,2,5)
    with pytest.raises(TypeError, match='immutable bytes'):
        read_tensor_bytes(bytearray(payload))
