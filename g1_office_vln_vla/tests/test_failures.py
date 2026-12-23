"""Classification of failed episodes from the trail."""

from __future__ import annotations

import numpy as np

from g1_office_vln_vla import failures as fa
from g1_office_vln_vla.sim.office_layout import generate_office, make_episode
from g1_office_vln_vla.sim.base import resample


def case(seed=905):
    lay = generate_office(seed, version=2)
    ep = make_episode(lay, "route", np.random.default_rng([seed - 900, 0]))
    return lay, ep, lay.room_at(*ep.reference_path[-1])


def walk(lay, start, targets, room=None):
    rm = lay.rooms[room] if room else None
    return np.array(resample(lay.shortest(start, targets, (rm.x0, rm.y0, rm.x1, rm.y1) if rm else None), 0.5))


def test_the_reference_path_makes_no_wrong_choice():
    for seed in range(900, 912):
        lay, ep, goal = case(seed)
        assert fa.classify(lay, ep.goal_label, goal, walk(lay, ep.start[:2], ep.goal_points, goal)) == dict(place=fa.PLACES[0], error=fa.ERRORS[4]), seed


def test_a_walk_to_another_object_of_the_same_kind_is_recognised():
    """The kind of error follows from the doors: way along the hallway first, then side, then number."""
    kinds = set()
    for seed in range(900, 940):
        lay, ep, goal = case(seed)
        start = lay.room_at(*ep.start[:2])
        x0 = lay.rooms[start].door[0] if start else ep.start[0]
        for it in lay.items:
            if it.label != ep.goal_label or it.room in (goal, start, 0):
                continue
            got = fa.classify(lay, ep.goal_label, goal, walk(lay, ep.start[:2], it.outline(), it.room))
            assert got["place"] == fa.PLACES[1], (seed, it.room)
            a, b = lay.rooms[goal], lay.rooms[it.room]
            if (a.door[0] - x0) * (b.door[0] - x0) < 0 and min(abs(a.door[0] - x0), abs(b.door[0] - x0)) > 1:
                assert got["error"] == fa.ERRORS[0]
            kinds.add(got["error"])
    assert set(fa.ERRORS[:3]) == kinds


def test_a_robot_that_stays_or_only_looks_through_a_door_entered_no_room():
    lay, ep, goal = case()
    assert fa.classify(lay, ep.goal_label, goal, np.array([ep.start[:2]] * 3))["error"] == fa.ERRORS[3]
    path = walk(lay, ep.start[:2], ep.goal_points, goal)
    ids = [lay.room_at(*p) for p in path]
    k = ids.index(goal)
    hall = path[k - 1]
    glance = np.vstack([path[:k + 1], [hall, hall]])                        # one point inside, then back
    assert fa.classify(lay, ep.goal_label, goal, glance) == dict(place=fa.PLACES[3], error=fa.ERRORS[3])
