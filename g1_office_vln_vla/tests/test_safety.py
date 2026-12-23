"""Safety cage and gait limits."""

from __future__ import annotations

import numpy as np

from g1_office_vln_vla.embodiment import G1Gait
from g1_office_vln_vla.perception.scan_mapper import ScanMapper
from g1_office_vln_vla.safety.cage import SafetyCage
from g1_office_vln_vla.sim.base import wrap
from g1_office_vln_vla.tests.helpers import CAM, box_depth


def _drive(boxes, goal, steps=60, humans=()):
    m, cage, pose, low = ScanMapper(CAM), SafetyCage(), np.zeros(3), 9.0
    for k in range(steps):
        m.update(box_depth(pose, boxes), pose)
        m.humans = [(*h, k * .25, 0.0, 0.0) for h in humans]
        u, rep = cage.command(m, pose, goal)
        pose[2] = wrap(pose[2] + u[2] * .25)
        pose[0] += (u[0] * np.cos(pose[2]) - u[1] * np.sin(pose[2])) * .25
        pose[1] += (u[0] * np.sin(pose[2]) + u[1] * np.cos(pose[2])) * .25
        for x0, y0, x1, y1, _ in boxes:
            low = min(low, np.hypot(max(x0 - pose[0], 0, pose[0] - x1), max(y0 - pose[1], 0, pose[1] - y1)))
        for h in humans:
            low = min(low, np.hypot(pose[0] - h[0], pose[1] - h[1]))
    return pose, low


def test_cage_stops_at_wall():
    pose, low = _drive([(2.0, -3, 2.2, 3, 2.5)], (4.0, 0.0))
    assert low > 0.25 and pose[0] > 1.0, (pose, low)


def test_cage_reaches_goal_and_respects_people():
    pose, _ = _drive([], (2.0, 0.0), 40)
    assert np.hypot(pose[0] - 2, pose[1]) < 0.3
    _, low = _drive([], (3.0, 0.0), 60, humans=[(1.5, 0.0)])
    assert low > 0.55, low


def test_gait_keeps_joint_limits():
    g = G1Gait()
    q = np.array([g.advance((.6, 0, .3), .1) for _ in range(60)])
    assert (q[:, [3, 9]] > -0.08).all() and (q[:, [3, 9]] < 2.8).all() and np.ptp(q[:, 0]) > 0.3


def test_report_says_when_nothing_is_certified():
    """People close in from both sides: no command keeps the distance, so the cage stops and must not call that certified."""
    m = ScanMapper(CAM)
    m.humans = [(0.3, 0.0, 0.0, -1.2, 0.0), (-0.3, 0.0, 0.0, 1.2, 0.0)]
    u, rep = SafetyCage().command(m, (0.0, 0.0, 0.0), (2.0, 0.0))
    assert rep.level == "STOP" and u == (0.0, 0.0, 0.0) and not rep.certified, rep
