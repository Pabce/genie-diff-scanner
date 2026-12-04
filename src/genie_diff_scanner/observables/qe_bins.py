"""C12 QE bin API; shared integration retains model-specific support."""
from genie_diff_scanner.models.qe_c12 import density, energy_shift
from .tensor_bins import Bin, CheckedBin, make_bin_functions

integrate_bin, bin_value_and_jacobian, checked_bin = make_bin_functions(
    density, lambda model:model.proton, energy_shift, 2)
