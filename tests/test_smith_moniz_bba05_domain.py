"""Finite-transfer BBA05 denominator checks on both sides of a double pole."""
import jax
import pytest

from genie_diff_scanner.core.smith_moniz import _regular_bba05_denominators


@pytest.mark.parametrize(('linear', 'quadratic', 'cap', 'accepted'), [
    (-12., 36.001, 2.56, True),  # (1−6τ)² + 0.001τ² has a narrow positive minimum.
    (-12., 36.,    2.56, False),
    (-12., 35.999, 2.56, False),
    (-16., 64.,    .49, True),
    (-16., 64.,    .5, False),  # double root at the upper endpoint
])
def test_bba05_denominator_at_close_and_exact_poles(linear, quadratic, cap, accepted):
    coefficients = {f'BBA05-{family}-b{i}':0. for family in ('Gep','Gmp','Gen','Gmn') for i in range(1,5)}
    coefficients.update({'BBA05-Gen-b1':linear, 'BBA05-Gen-b2':quadratic})
    with jax.enable_x64():
        assert bool(_regular_bba05_denominators(coefficients,cap,1.)) is accepted
