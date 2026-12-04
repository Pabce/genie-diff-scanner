"""Steps of a fit inside one smooth interval of Wcut.

GENIE's cached low-W DIS factor is a 300-knot spline whose knots move with Wcut. The prediction steps where a knot
crosses a multiplicity threshold or Wcut, and has kinks at the resonance caps and the two-pion threshold;
``join_branches.JoinBranches`` lists those Wcut values. A derivative says nothing about the far side of a step, so
a least-squares driver keeps each step inside the interval it starts in and, when stopped at an end, evaluates the
neighbouring interval directly. This wraps the list for that use. The resonance caps are those of the bound's fixed
parameters: they do not follow fitted width limits (kinks, not steps).
"""
import numpy as np

from .join_branches import JoinBranches


class WcutIntervals:
    def __init__(self, bound):
        self.branches = JoinBranches(bound)
        self.index = self.branches.coordinate
        if self.index is None:
            raise ValueError("Wcut is not a fitted coordinate")
        self.center = float(bound.centers[self.index])
        self.scale = float(bound.spec.free[self.index].scale)
        self.events = self.branches.events

    def wcut(self, z):
        return self.center + self.scale * float(np.asarray(z)[self.index])

    def scaled(self, wcut):
        return (wcut - self.center) / self.scale

    def select(self, z):
        """Make the interval that holds z the current one; its two ends in GeV."""
        self.branches.select(np.asarray(z, float))
        return tuple(float(v) for v in self.branches.raw)

    def project(self, z):
        """z with Wcut moved into the current interval (just inside its ends)."""
        return self.branches.project(np.asarray(z, float))

    def within(self, z):
        """Whether z lies in the current interval."""
        return bool(self.branches.contains(np.asarray(z, float)))

    def off_events(self, z):
        """z with Wcut moved just inside the interval that holds it, whichever that is: a point never sits on a step."""
        z = np.asarray(z, float).copy()
        value = self.wcut(z)
        j = np.searchsorted(self.events, value, side="right")
        lower = self.events[j - 1] if j else -np.inf
        upper = self.events[j] if j < len(self.events) else np.inf
        pad = 1e-10 * max(1., abs(value))
        z[self.index] = self.scaled(min(max(value, lower + pad), upper - pad))
        return z

    def stopped(self, z, gradient, tolerance=1e-9):
        """-1 (+1) when z sits at the lower (upper) end of the current interval and the gradient of the objective
        pushes Wcut out of it; 0 otherwise. ``tolerance`` is in scaled coordinates."""
        lower, upper = (self.scaled(v) for v in self.branches.interval)
        value, slope = float(np.asarray(z)[self.index]), float(np.asarray(gradient)[self.index])
        if value <= lower + tolerance and slope > 0:
            return -1
        if value >= upper - tolerance and slope < 0:
            return 1
        return 0

    def neighbours(self, z, side):
        """Two points of the interval next to the current one on that side, the other coordinates as in z: just past
        the event between them, and the middle of that interval."""
        event = self.branches.raw[0 if side < 0 else 1]
        if not np.isfinite(event):
            return []
        j = int(np.searchsorted(self.events, event))
        adjacent = self.events[j + side] if 0 <= j + side < len(self.events) else event + side * .01
        points = []
        for cut in (event + side * 2 * self.branches.pad, (event + adjacent) / 2):
            point = np.asarray(z, float).copy()
            point[self.index] = self.scaled(cut)
            points.append(point)
        return points
