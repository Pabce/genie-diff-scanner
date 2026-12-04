import numpy as np
import pytest
from genie_diff_scanner.numerics.panel_refinement import select
from genie_diff_scanner.numerics.refinement import Budget


def test_panel_selection_prevents_value_cancellation_and_checks_all_columns():
    low=np.array([1.,-1.,.001]);high=np.zeros(3)
    jlow=np.zeros((3,36));jhigh=jlow.copy();jlow[2,31]=.1
    chosen=select((low,jlow),(high,jhigh),1.,Budget(.01,.01))
    np.testing.assert_array_equal(chosen.refine,[True,True,True])
    assert chosen.value==0 and chosen.remaining_gradient_sigma==0
    np.testing.assert_array_equal(chosen.jacobian,0.)


def test_easy_panels_remain_lower_without_hiding_the_l1_error():
    low=np.array([.1,.002,-.002]);jlow=np.zeros((3,36));jlow[0,0]=.2
    high=np.zeros(3);jhigh=jlow*0
    chosen=select((low,jlow),(high,jhigh),1.,Budget(.005,.005))
    np.testing.assert_array_equal(chosen.refine,[True,False,False])
    assert chosen.remaining_value_sigma==.004 and chosen.remaining_gradient_sigma==0


def test_bad_panel_predictions_are_not_error_estimates():
    with pytest.raises(ValueError,match='Nonfinite'):
        select((np.array([np.nan]),np.zeros((1,36))),(np.zeros(1),np.zeros((1,36))),1.)
