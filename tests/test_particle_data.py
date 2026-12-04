"""The portable inclusive catalogue must not guess on corrupt input."""
import hashlib
import pytest
from genie_diff_scanner.assets import particle_data


def read(payload):
    return particle_data.read_bytes(payload,expected_sha256=hashlib.sha256(payload).hexdigest())


def test_antiparticle_and_first_definition_are_explicit():
    data=(b'1 p 2212 1 100 Baryon 3 .938 .002 -100 -1 -100 -1 -1 0\n'
          b'2 pbar -2212 1 0\n'
          b'3 duplicate 2212 1 100 Baryon 0 9.9 0 -100 -1 -100 -1 -1 0\n')
    result=read(data)
    assert result[2212].mass==result[-2212].mass==.938
    assert result[-2212].charge3==-3
    assert not result[2212].stable and not result[-2212].stable
    with pytest.raises(TypeError):result[2212]=result[-2212]


@pytest.mark.parametrize('payload',[
    b'2 pbar -2212 1 0\n',
    b'1 p 2212 1 100 Baryon 3 .938 0 -100 -1 -100 -1 -1 1\n',
    b'1 p 2212 1 100 Baryon 3 nan 0 -100 -1 -100 -1 -1 0\n',
    b'1 p 2212 1 100 Baryon 3 .938 -1 -100 -1 -100 -1 -1 0\n',
    b'',
])
def test_corrupt_catalogues_raise(payload):
    with pytest.raises(ValueError):read(payload)


def test_byte_identity_and_utf8_comments():
    data='# partícula\n1 p 2212 1 100 Baryon 3 .938 0 -100 -1 -100 -1 -1 0\n'.encode()
    assert read(data)[2212].stable
    with pytest.raises(ValueError,match='hash mismatch'):
        particle_data.read_bytes(data,expected_sha256='0'*64)
    with pytest.raises(TypeError):
        particle_data.read_bytes(bytearray(data),expected_sha256=hashlib.sha256(data).hexdigest())
