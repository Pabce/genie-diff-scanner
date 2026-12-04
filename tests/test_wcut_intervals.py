"""Smooth intervals of Wcut for a fit (genie_diff_scanner.inference.wcut_intervals): the list of Wcut values where GENIE's
cached low-W spline makes the prediction step, the projection of a step into the current interval, and the points
of the neighbouring interval a driver evaluates when it is stopped at an end. No physics is evaluated."""
import numpy as np
import pytest

from genie_diff_scanner.inference.fit_spec import FitSpec
from genie_diff_scanner.inference.wcut_intervals import WcutIntervals
from genie_diff_scanner.observables import c12

SCALE = 0.17


@pytest.fixture(scope="module")
def intervals():
    bound = FitSpec.from_dict({"free": [{"name": "RES-Mv", "scale": 0.084}, {"name": "Wcut", "scale": SCALE}]}).bind(c12.Parameters())
    return WcutIntervals(bound)


def _z(intervals, wcut, other=0.3):
    return np.array([other, intervals.scaled(wcut)])


def test_events_hold_the_step_the_event_fit_stalled_on(intervals):
    """validation/sealock/fit_comparison.json, step_in_wcut: DIS-EM stepped when Wcut fell below 1.6944888 GeV.
    It is knot 58 of the 300 between the spline's start and Wcut + 0.1 GeV crossing the two-pion threshold."""
    common = intervals.branches.bound.fixed.inelastic.common
    start = common.neutron_mass + common.charged_pion_mass + 0.001
    two_pions = common.neutron_mass + 2 * common.charged_pion_mass
    event = start + 299 * (two_pions - start) / 58 - 0.1
    assert abs(event - 1.6944888) < 1e-6
    assert np.min(np.abs(intervals.events - event)) < 1e-12
    assert np.all(np.diff(intervals.events) > 0) and intervals.index == 1 and intervals.wcut(_z(intervals, 1.7)) == pytest.approx(1.7)
    near = intervals.events[(intervals.events > 1.6) & (intervals.events < 1.8)]
    assert 100 < len(near) < 1000                 # an event every MeV or so: a step of a fit crosses many


def test_a_step_is_kept_inside_the_current_interval(intervals):
    lower, upper = intervals.select(_z(intervals, 1.7))
    assert lower < 1.7 < upper and upper - lower < 5e-3
    for target, end in ((1.9, upper), (1.2, lower)):
        moved = intervals.project(_z(intervals, target, other=-0.8))
        assert intervals.within(moved) and not intervals.within(_z(intervals, target))
        assert abs(intervals.wcut(moved) - end) < 1e-9 and lower < intervals.wcut(moved) < upper
        assert moved[0] == -0.8                    # the other coordinates are not touched
    inside = _z(intervals, 0.5 * (lower + upper))
    assert np.array_equal(intervals.project(inside), inside)


def test_stopped_at_an_end_only_when_the_gradient_pushes_out(intervals):
    lower, upper = intervals.select(_z(intervals, 1.7))
    at_lower, at_upper = intervals.project(_z(intervals, 1.0)), intervals.project(_z(intervals, 2.0))
    down, up = np.array([0., 1.]), np.array([0., -1.])       # the objective falls as Wcut falls / rises
    assert intervals.stopped(at_lower, down) == -1 and intervals.stopped(at_lower, up) == 0
    assert intervals.stopped(at_upper, up) == 1 and intervals.stopped(at_upper, down) == 0
    assert intervals.stopped(_z(intervals, 0.5 * (lower + upper)), down) == 0


def test_neighbours_lie_in_the_next_interval(intervals):
    lower, upper = intervals.select(_z(intervals, 1.7))
    events = intervals.events
    below, above = events[np.searchsorted(events, lower) - 1], events[np.searchsorted(events, upper) + 1]
    z = intervals.project(_z(intervals, 1.0))
    for side, (a, b) in ((-1, (below, lower)), (1, (upper, above))):
        points = intervals.neighbours(z, side)
        assert len(points) == 2
        for point in points:
            assert a < intervals.wcut(point) < b and point[0] == z[0]
        assert abs(intervals.wcut(points[0]) - (lower if side < 0 else upper)) < 1e-8      # just past the event
        assert intervals.wcut(points[1]) == pytest.approx(0.5 * (a + b))                    # the middle
    assert intervals.select(_z(intervals, 1.7)) == (lower, upper)


def test_a_point_never_sits_on_an_event(intervals):
    event = intervals.events[np.searchsorted(intervals.events, 1.7)]
    moved = intervals.off_events(_z(intervals, event))
    assert intervals.wcut(moved) != event and abs(intervals.wcut(moved) - event) < 1e-9
    free = _z(intervals, event + 1e-5)
    assert np.allclose(intervals.off_events(free), free, rtol=0, atol=1e-15)
