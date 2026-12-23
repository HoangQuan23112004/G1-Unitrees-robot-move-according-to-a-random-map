"""Version 2 of the office generator: the instruction is needed, and nothing ends behind a wall."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from g1_office_vln_vla.runner import goal_distance
from g1_office_vln_vla.sim.office_layout import generate_office, make_episode, route_key
from g1_office_vln_vla.vln_planner.instruction import parse_instruction
from g1_office_vln_vla.vln_planner.modular import RouteExpert

STORED = json.loads((Path(__file__).with_name("golden") / "episodes_v1.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def episodes():
    """(layout, episode) of 12 validation offices."""
    return [(lay, make_episode(lay, "route", np.random.default_rng([i, 0]))) for i in range(12) for lay in [generate_office(900 + i, version=2)]]


@pytest.mark.parametrize("seed", [int(s) for s in STORED])
def test_version_1_still_gives_the_published_episodes(seed):
    ep = make_episode(generate_office(seed), "route", np.random.default_rng([seed - 900, 0]))
    assert [ep.instruction, round(ep.shortest_m, 3)] == STORED[str(seed)] and ep.goal_box is None


def test_the_text_names_the_room_and_door_of_the_goal(episodes):
    for lay, ep in episodes:
        end = lay.room_at(*ep.reference_path[-1])
        plan = parse_instruction(ep.instruction)
        assert ep.in_goal_room(*ep.reference_path[-1]) and goal_distance(ep, ep.reference_path[-1]) < 1.0, ep.instruction
        assert (plan.turn, plan.door_side, plan.door_number, plan.room) == route_key(lay, ep.reference_path) and plan.room == lay.rooms[end].kind


def test_only_the_route_tells_the_copies_apart(episodes):
    for lay, ep in episodes:
        copies = [i for i in lay.items if i.label == ep.goal_label]
        assert len({i.room for i in copies}) >= 3
        keys = []
        for i in copies:
            r = lay.rooms[i.room]
            keys.append(route_key(lay, lay.shortest(ep.start[:2], i.outline(), (r.x0, r.y0, r.x1, r.y1))))
        assert keys.count(route_key(lay, ep.reference_path)) == 1, (ep.instruction, keys)


def test_the_expert_does_not_stop_behind_the_wall(episodes):
    """A pose on the other side of the wall is within a metre of the goal, but it is not a success and not a place to stop."""
    checked = 0
    for lay, ep in episodes:
        free = np.argwhere(lay.sdf > 0.4)
        for x, y in (lay.to_xy(*rc) for rc in free[::2]):
            if goal_distance(ep, (x, y)) < 0.74 and not ep.in_goal_room(x, y):
                assert RouteExpert(lay, ep.goal_points, box=ep.goal_box).decide((x, y, 0.0)).kind != "STOP"
                checked += 1
                break
    assert checked >= 2


def test_an_object_that_cannot_be_reached_does_not_stop_the_generator(episodes):
    """Some training offices have a copy of the goal without a way to it; drawing their episodes crashed."""
    assert route_key(episodes[0][0], []) is None
