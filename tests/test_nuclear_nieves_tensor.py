"""Structural checks only; native qualification is a separate pending gate."""
import itertools
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from genie_diff_scanner.models import nuclear_nieves_tensor as model


def test_contraction_uses_native_leptonic_metric_and_antisymmetric_sign():
    k=np.array([2.,.4,.5,np.sqrt(4-.4**2-.5**2)])
    l=np.array([1.2,.3,-.2,np.sqrt(1.2**2-.105**2-.3**2-.2**2)])
    p=np.array([np.sqrt(.94**2+.04+.01+.09),.2,-.1,.3])
    metric=np.diag([1,-1,-1,-1]);dot=k@metric@l
    for sign in (-1,1):
        result=model.contraction(k,p,l,.3,.8,.939,(.7,2.1,-1.1,-2.),probe_sign=sign,polarization=(.8,.9,1.2))
        a00,a03,a33,a11,a22,imag=np.asarray(result.elements)
        hadron=np.array([[a00,0,0,a03],[0,a11,1j*imag,0],[0,-1j*imag,a22,0],[a03,0,0,a33]],complex)
        lepton=np.outer(metric@l,metric@k)+np.outer(metric@k,metric@l)-metric*dot
        lepton=lepton.astype(complex)
        for indices in itertools.permutations(range(4)):
            inversions=sum(indices[i]>indices[j] for i in range(4) for j in range(i+1,4))
            mu,nu,a,b=indices
            lepton[mu,nu]-=1j*(-1)**inversions*l[a]*k[b]
        expected=np.einsum('ij,ji->',lepton,hadron)
        assert bool(result.valid)
        np.testing.assert_allclose(result.value,expected.real,rtol=2e-15,atol=2e-14)
        assert abs(expected.imag)<1e-14


def test_imaginary_lindhard_literal_argument_swap_and_positive_veto_value():
    forward=model.imaginary_lindhard(.05,.8,.24,.21,.939,is_neutrino=True)
    reverse=model.imaginary_lindhard(.05,.8,.21,.24,.939,is_neutrino=False)
    np.testing.assert_array_equal(forward[:3],reverse[:3])
    # This response's positive sign must reach the owning tensor's veto.
    assert float(forward.imaginary)>0
    assert bool(forward.valid)
    invalid=model.imaginary_lindhard(1.,.8,.24,.21,.939,is_neutrino=True)
    assert not bool(invalid.valid) and np.isnan(float(invalid.imaginary))
