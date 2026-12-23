"""The route follower finds the door that the instruction names. The map is the true one, so only the tracker is tested."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from g1_office_vln_vla.perception.scan_mapper import PinholeCamera, ScanMapper
from g1_office_vln_vla.sim.base import resample
from g1_office_vln_vla.sim.office_layout import generate_office, make_episode
from g1_office_vln_vla.vla_policy.pixel_goal import mirror_text
from g1_office_vln_vla.vln_planner.instruction import parse_instruction
from g1_office_vln_vla.vln_planner.route import FREE_SEARCH, ROOM, RouteTracker


def walk(i: int, text=lambda t: t):
    """Follow the reference path of an office with the tracker of the given text: (layout, episode, doors chosen on the way, tracker)."""
    lay = generate_office(950 + i, version=2)
    ep = make_episode(lay, "route", np.random.default_rng([50 + i, 0]))
    mapper = ScanMapper(PinholeCamera((48, 64), 90.0, 1.2))
    assert mapper.log_odds.shape == lay.sdf.shape and mapper.world_to_grid(1.0, 2.0) == lay.to_rc(1.0, 2.0)
    surface = cv2.dilate(lay.floor.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)            # a robot sees surfaces, not what is behind them
    mapper.log_odds[:] = np.where(lay.floor, -1.0, np.where(surface, 1.0, 0.0))
    path = resample(ep.reference_path, 0.2)                                              # about one decision of the robot
    track, doors = RouteTracker(mapper, parse_instruction(text(ep.instruction))), []
    for a, b in zip(path, path[1:]):
        yaw = float(np.arctan2(b[1] - a[1], b[0] - a[0]))
        track.update((*a, yaw))
        doors.append(None if track.door is None else tuple(track.door))
    return lay, ep, doors, track


@pytest.mark.parametrize("i", range(6))
def test_the_named_door_is_found(i):
    lay, ep, doors, track = walk(i)
    want = lay.rooms[lay.room_at(*ep.reference_path[-1])].door
    assert doors[-1] is not None and np.hypot(doors[-1][0] - want[0], doors[-1][1] - want[1]) < 0.35, (ep.instruction, want, doors[-1])
    assert track.stage == ROOM and track.in_room(ep.reference_path[-1])


@pytest.mark.parametrize("i", range(3))
def test_swapped_sides_lead_elsewhere(i):
    lay, ep, doors, track = walk(i, mirror_text)
    want = lay.rooms[lay.room_at(*ep.reference_path[-1])].door
    assert all(d is None or np.hypot(d[0] - want[0], d[1] - want[1]) > 0.7 for d in doors), (ep.instruction, want)


def test_without_a_route_the_follower_searches():
    lay, ep, doors, track = walk(0, lambda t: "Go to the sofa.")
    assert track.stage == FREE_SEARCH and not any(doors) and track.entrance() == []
