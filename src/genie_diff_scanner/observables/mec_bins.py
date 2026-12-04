"""Inclusive C12 MEC bins; the removal-energy shift moves nodes and endpoints."""
from genie_diff_scanner.models.mec_c12 import density, energy_shift
from .tensor_bins import Bin, CheckedBin, make_bin_functions

integrate_bin, bin_value_and_jacobian, checked_bin = make_bin_functions(
    density, lambda model:model.inclusive, energy_shift, 1)
