"""Safety cage and gait limits."""

from __future__ import annotations

import numpy as np
import pytest

from g1_office_vln_vla.embodiment import G1Gait
from g1_office_vln_vla.perception.scan_mapper import ScanMapper
from g1_office_vln_vla.runner import _short_way
from g1_office_vln_vla.safety.cage import CageConfig, SafetyCage
from g1_office_vln_vla.safety.recovery import BackOff
from g1_office_vln_vla.sim.base import path_length, wrap
from g1_office_vln_vla.tests.helpers import CAM, box_depth
from g1_office_vln_vla.vln_planner.modular import MapPlanner


def _drive(boxes, goal, steps=60, humans=(), barrier="hard"):
    m, cage, pose, low = ScanMapper(CAM), SafetyCage(CageConfig(barrier=barrier)), np.zeros(3), 9.0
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


def _known(walls):
    """A map of 8 x 8 m that is known to be free, except for these boxes (x0, y0, x1, y1)."""
    m = ScanMapper(CAM)
    r, c = np.mgrid[:m.grid_size, :m.grid_size]
    x, y = m.grid_to_world(r, c)
    m.log_odds[(abs(x) < 4) & (abs(y) < 4)] = -3
    for x0, y0, x1, y1 in walls:
        m.log_odds[(x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)] = 3
    return m


def test_cage_stops_at_wall():
    pose, low = _drive([(2.0, -3, 2.2, 3, 2.5)], (4.0, 0.0))
    assert low > 0.25 and pose[0] > 1.0, (pose, low)


def test_turning_is_refused_where_the_body_would_touch():
    m, cage, pose = ScanMapper(CAM), SafetyCage(), np.zeros(3)
    m.update(box_depth(pose, []), pose)
    assert cage.turn_rate(m, pose, 1.0) == (cage.cfg.max_wz, True) and cage.turn_rate(m, pose, -1.0) == (-cage.cfg.max_wz, True)
    r, c = m.world_to_grid(0.12, 0.28)                                     # something beside the front of the body
    m.bumps[r - 1:r + 2, c - 1:c + 2] = True
    m._cache = None
    _, safe = cage.turn_rate(m, pose, 1.0)
    assert not safe and cage.turn_rate(m, pose, -1.0)[1]                  # away from it is possible
    assert cage.command(m, pose, None, 1.0)[0] == (0.0, 0.0, 0.0) and cage.command(m, pose, None, 1.0)[1].level == "STOP"
    soft = SafetyCage(CageConfig(barrier="soft"))                         # without the hard barrier the turn is made at full speed
    assert soft.turn_rate(m, pose, 1.0) == (soft.cfg.max_wz, False) and soft.command(m, pose, None, 1.0)[0][2] == soft.cfg.max_wz


def test_robot_steps_aside_when_it_cannot_turn():
    m, cage, pose = ScanMapper(CAM), SafetyCage(CageConfig(step_aside=True)), np.zeros(3)
    m.update(box_depth(pose, []), pose)
    r, c = m.world_to_grid(0.12, 0.28)
    m.bumps[r - 1:r + 2, c - 1:c + 2] = True
    m._cache = None
    levels = []
    for _ in range(20):
        u, rep = cage.command(m, pose, None, 1.0)
        levels.append(rep.level)
        assert rep.certified
        pose = cage._rollout(pose, np.tile(u, (1, 1, 1)) * 0.25 / cage.cfg.dt)[0, -1]
    assert levels[0] == "BACKUP" and levels[-1] == "OK" and abs(wrap(pose[2] - 1.0)) < 0.1, (levels, pose)


@pytest.mark.parametrize("width", [0.54, 0.62, 0.66, 0.70])
def test_stepping_aside_never_turns_back(width):
    """Between two walls neither side has more room. The robot must not swing back and forth, nor walk away without end."""
    m = _known([(-3, width / 2, 3, width / 2 + 0.1), (-3, -width / 2 - 0.1, 3, -width / 2)])
    cage, pose, turned, stuck = SafetyCage(CageConfig(step_aside=True)), np.zeros(3), [0.0], False
    for _ in range(40):
        u, rep = cage.command(m, pose, None, np.pi / 2)
        assert u[2] >= 0
        stuck |= rep.stuck
        pose = cage._rollout(pose, np.tile(u, (1, 1, 1)) * 0.25 / cage.cfg.dt)[0, -1]
        turned.append(pose[2])
    assert np.hypot(*pose[:2]) < 0.5 and (stuck or turned[-1] > 1.4), (pose, stuck)


def test_back_off_only_after_hovering_and_along_the_own_trail():
    back = BackOff(0.25)
    walk = [(0.1 * k, 0.0) for k in range(30)]                             # 2.9 m straight ahead
    assert all(back.update((*p, 0.0)) is None for p in walk)
    hover = [(2.9 + 0.1 * (k % 3), 0.05 * (k % 2), 0.0) for k in range(60)]
    said = [back.update(p) for p in hover]
    k = next(i for i, d in enumerate(said) if d)
    assert 34 <= k <= 41 and said[k].status == "BACK_OFF" and back.times == 1      # 10 s, counted from the last steps of the walk
    end = said[k].path[-1]
    assert abs(end[1]) < 0.01 and 1.1 < 3.0 - end[0] < 1.5 and len(said[k].path) < 20
    assert back.update((*end, np.pi)).kind == "TURN" and back.update((*end, 0.0)) is None        # there: look back, then the policy decides
    still = BackOff(0.25)
    assert all(still.update((0.0, 0.0, 0.0)) is None for _ in range(200))        # no way back at the start


def test_short_way_does_not_go_round_to_the_other_side():
    m, pose = _known([(-1.0, 0.35, 3.2, 0.4), (0.2, -1.5, 3.2, -0.35)]), np.zeros(3)      # a narrow gap in front of the robot
    planner, wp = MapPlanner(m), (0.95, 0.0)
    wide = planner.path(planner.graph(pose, 0.36), wp, 16)
    assert path_length(wide) > 2.5 and abs(wide[-1][1]) > 0.6                      # the published rule: behind the wall
    short = _short_way(planner, pose, wp)
    assert path_length(short) < 1.3 and abs(short[-1][1]) < 0.1


def test_short_way_stays_on_this_side_of_a_closed_wall():
    m, pose = _known([(1.0, -4.0, 1.1, 4.0)]), np.zeros(3)
    path = _short_way(MapPlanner(m), pose, (3.0, 0.5))
    assert path and max(p[0] for p in path) < 0.8                                  # as near as possible, not through the wall
    assert _short_way(MapPlanner(m), path[-1], (3.0, 0.5)) == []                    # no nearer place: the robot looks there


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


def test_without_the_barrier_the_same_controller_walks_into_a_person():
    """The control condition really lacks the barrier: identical planner and cost otherwise."""
    _, low = _drive([], (3.0, 0.0), 30, humans=[(1.5, 0.0)], barrier="none")
    assert low < 0.42, low


def test_uncertified_commands_are_reported():
    m = ScanMapper(CAM)
    m.humans = [(0.7, 0.0, 0.0, 0.0, 0.0)]
    cage = SafetyCage(CageConfig(barrier="none"))
    assert not all(cage.command(m, (0.0, 0.0, 0.0), (2.0, 0.0))[1].certified for _ in range(3))


def test_unknown_barrier_mode_is_refused():
    with pytest.raises(ValueError, match="barrier"):
        SafetyCage(CageConfig(barrier="off"))
