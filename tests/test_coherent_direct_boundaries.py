"""Selected XML derivatives at exact active diffraction boundaries."""
from dataclasses import replace

import numpy as np
import pytest

from genie_diff_scanner.core.diffractive import CAP, ICAP, EM_FLOOR, DiffractiveNumerics, compile_diffractive
from test_coherent_diffractive_heading14 import H1, Current, Interaction, Status, load, parameters


def test_active_dfr_cap_ties_across_two_owners_and_both_bin_faces():
    spec=load('diffractive-rein-independent-heading14')
    model=compile_diffractive(spec,interaction=Interaction(14,Current.NC,H1,'DFR',2212),
                              observable='xyt_bin',numerics=DiffractiveNumerics(order=8,fine_order=12),
                              free_parameters=(CAP,ICAP))
    row=[[3.,.19,.21,.345,.355,.22,.25]]
    p=parameters(model,spec)
    for phase,owner,expected in ((.22,.35,Status.PHYSICAL_ZERO),(.25,.35,Status.OK),(.235,.235,Status.OK)):
        p.update({CAP:phase,ICAP:owner})
        result=model.evaluate(p,row)
        assert result.value_status[0,0]==expected
        assert result.gradient_status[0,0]==Status.UNDEFINED_DERIVATIVE
        with pytest.raises(ValueError,match='Derivative unavailable'):
            model.jacobian(p,row)
        fixed=replace(model,free_parameters=('DFR-Ma',))
        assert fixed.evaluate(p,row).gradient_status[0,0]==expected
        assert np.isfinite(fixed.jacobian(p,row)[0,0])


def test_massless_direct_em_exact_zero_floor_has_selected_point_jump():
    spec=load('diffractive-rein-direct-heading14')
    model=compile_diffractive(spec,interaction=Interaction(14,Current.EM,H1,'DFR',2212),
                             observable='d3Sigma_dxdy_dt',free_parameters=(EM_FLOOR,))
    p=parameters(model,spec)
    point=[[3.,0.,.35,.22]]
    p[EM_FLOOR]=0.
    result=model.evaluate(p,point)
    assert result.value_status[0,0]==Status.OK
    assert result.gradient_status[0,0]==Status.UNDEFINED_DERIVATIVE
    p[EM_FLOOR]=-1e-5
    assert model.evaluate(p,point).gradient_status[0,0]==Status.OK
    assert model.jacobian(p,point)[0,0]==0.
