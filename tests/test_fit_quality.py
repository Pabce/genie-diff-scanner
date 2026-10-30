import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
import pytest
from fit_quality import report


def data():
    d=np.zeros(6,dtype=[('xsec_nb_sr_GeV',float),('error_random_nb_sr_GeV',float),('E_GeV',float)])
    d['error_random_nb_sr_GeV']=1;d['E_GeV']=[1,1,1,2,2,2]
    return d


def test_shared_degenerate_parameter_count_is_not_subtracted_twice():
    r=report(data(),np.ones(6),np.ones((6,2)))
    assert r['identifiable_rank']==1
    assert r['global']['effective_dof']==pytest.approx(5.)
    assert r['global']['chi2_per_effective_dof']==pytest.approx(6/5)
    for panel in r['spectra'].values():
        assert panel['effective_dof']==pytest.approx(2.5)
        assert panel['chi2_per_effective_dof']==pytest.approx(3/2.5)
    assert sum(p['effective_dof'] for p in r['spectra'].values())==pytest.approx(r['global']['effective_dof'])


def test_group_specific_parameters_and_basis_rotation():
    j=np.array([[1,0]]*3+[[0,1]]*3,dtype=float)
    a=report(data(),np.ones(6),j);b=report(data(),np.ones(6),j@np.array([[2.,1.],[1.,3.]]))
    assert a['identifiable_rank']==2
    for name in a['spectra']:
        assert a['spectra'][name]['effective_dof']==pytest.approx(2.)
        assert b['spectra'][name]['effective_dof']==pytest.approx(2.)


def test_fixed_model_and_saturated_model():
    a=report(data(),np.ones(6),np.zeros((6,2)))
    assert a['global']['effective_dof']==6
    b=report(data(),np.ones(6),np.eye(6))
    assert b['global']['chi2_per_effective_dof'] is None


def test_invalid_errors_and_jacobian_fail_explicitly():
    d=data();d['error_random_nb_sr_GeV'][0]=0
    with pytest.raises(ValueError):report(d,np.ones(6),np.ones((6,2)))
    with pytest.raises(ValueError):report(data(),np.ones(6),np.full((6,2),np.nan))
