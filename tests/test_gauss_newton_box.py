"""A least-squares step inside bounds (inference.gauss_newton.solve_in_box): coordinates the unbounded step would
carry past a bound sit on it and the others are solved again, instead of clipping the unbounded step."""
import numpy as np

from genie_diff_scanner.inference import gauss_newton


def _problem():
    rng = np.random.default_rng(1)
    jacobian = rng.normal(size=(40, 5))
    jacobian[:, 1] = jacobian[:, 0] + 0.05 * rng.normal(size=40)                    # two nearly parallel columns
    residual = jacobian @ np.array([1.0, -1.2, 0.3, 0.0, 0.5]) + 0.01 * rng.normal(size=40)
    return residual, jacobian                                                       # the free step is about (-1, 1.2, -0.3, 0, -0.5)


def test_a_bounded_step_solves_the_others_again():
    residual, jacobian = _problem()
    lower, upper = np.full(5, -10.), np.full(5, 10.)
    upper[1] = 0.2                                                                  # the second coordinate may rise by 0.2 only
    free = gauss_newton.solve(residual, jacobian, radius=100.)
    assert free.step[1] > 1.0
    boxed = gauss_newton.solve_in_box(residual, jacobian, lower, upper, radius=100.)
    assert np.all(boxed.step >= lower) and np.all(boxed.step <= upper) and boxed.step[1] == 0.2
    others = [0, 2, 3, 4]
    rest = np.linalg.lstsq(jacobian[:, others], -(residual + 0.2 * jacobian[:, 1]), rcond=None)[0]
    assert np.allclose(boxed.step[others], rest, atol=1e-9)
    clipped = np.clip(free.step, lower, upper)                                      # what clipping the free step would give
    assert boxed.predicted_reduction > 0 > gauss_newton.predicted_reduction(residual, jacobian, clipped)


def test_no_bound_in_the_way_and_no_room():
    residual, jacobian = _problem()
    wide = np.full(5, 10.)
    free = gauss_newton.solve(residual, jacobian, radius=100.)
    assert np.allclose(gauss_newton.solve_in_box(residual, jacobian, -wide, wide, radius=100.).step, free.step, atol=1e-12)
    lower, upper = -wide.copy(), wide.copy()
    lower[0] = upper[0] = 0.                                                        # held: it does not move
    held = gauss_newton.solve_in_box(residual, jacobian, lower, upper, radius=0.3)
    assert held.step[0] == 0 and np.linalg.norm(held.step) <= 0.3 * (1 + 1e-9) and held.predicted_reduction > 0
    nothing = gauss_newton.solve_in_box(residual, jacobian, np.zeros(5), np.zeros(5))
    assert np.all(nothing.step == 0) and nothing.predicted_reduction == 0
    try:
        gauss_newton.solve_in_box(residual, jacobian, np.full(5, 0.1), wide)
    except ValueError:
        pass
    else:
        raise AssertionError("bounds that do not bracket zero were accepted")
