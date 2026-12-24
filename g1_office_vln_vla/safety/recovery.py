"""Backs the robot out of a place where it has been hovering, whatever the reason (docs/loi_ket_tai_cho.md).

The cage only refuses unsafe commands. When the decision behind them does not change, the robot stands in front of an obstacle or a
waiting person for good. This module notices it from the robot's own positions and walks back the way the robot came, then the
policy decides again from there. It uses nothing that the policy does not know, and it still moves through the cage.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from g1_office_vln_vla.sim.base import wrap
from g1_office_vln_vla.vln_planner.modular import Decision

XY = Tuple[float, float]


class BackOff:
    WATCH_S, RADIUS_M = 10.0, 0.50           # hovering: all positions of the last WATCH_S within RADIUS_M of their centre
    BACK_M = (1.2, 1.8, 2.4)                 # how far to walk back: first, second, every later time (a person waits up to 1.1 m away)
    MAX_S = 9.0

    def __init__(self, dt: float) -> None:
        self.dt = dt
        self.trail: List[XY] = []
        self.times = 0
        self._since = 0                      # start of the stretch that is watched
        self._path: List[XY] = []
        self._yaw = 0.0
        self._left = 0

    def update(self, pose: Sequence[float]) -> Optional[Decision]:
        """Call once per step. Returns what to do instead of the policy's decision, or None."""
        self.trail.append((float(pose[0]), float(pose[1])))
        if self._left:
            self._left -= 1
            end = self._path[-1]
            if self._left and np.hypot(end[0] - pose[0], end[1] - pose[1]) > 0.25:
                return Decision("GOAL", end, path=self._path, status="BACK_OFF")
            if self._left and abs(wrap(self._yaw - pose[2])) > 0.3:       # look at the place again, from further away
                return Decision("TURN", yaw=self._yaw, status="BACK_OFF")
            self._left, self._since = 0, len(self.trail)
            return None
        n = int(self.WATCH_S / self.dt)
        if len(self.trail) - self._since <= n:
            return None
        last = np.asarray(self.trail[-n - 1:])
        centre = last.mean(0)
        if np.hypot(*(last - centre).T).max() > self.RADIUS_M:
            return None
        self._since = len(self.trail)
        self._path = self._way_back(centre, self.BACK_M[min(self.times, len(self.BACK_M) - 1)])
        if len(self._path) < 2:
            return None
        self.times += 1
        self._yaw = float(np.arctan2(centre[1] - self._path[-1][1], centre[0] - self._path[-1][0]))
        self._left = int(self.MAX_S / self.dt)
        return Decision("GOAL", self._path[-1], path=self._path, status="BACK_OFF")

    def _way_back(self, centre: np.ndarray, back_m: float) -> List[XY]:
        """The robot's own trail, backwards and without loops, until it is back_m away from centre (or at the start)."""
        t = np.asarray(self.trail)
        far = np.nonzero(np.hypot(*(t - centre).T) >= back_m)[0]
        first = int(far[-1]) if len(far) else 0
        i, out = len(t) - 1, [tuple(t[-1])]
        while i > first:
            near = first + np.nonzero(np.hypot(*(t[first:i] - t[i]).T) < 0.15)[0]
            i = int(near[0]) if len(near) else i - 1
            out.append(tuple(t[i]))
        return out if np.hypot(out[-1][0] - out[0][0], out[-1][1] - out[0][1]) > 0.4 else []
