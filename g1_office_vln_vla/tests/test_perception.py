"""Camera geometry, map and object memory."""

from __future__ import annotations

import numpy as np

from g1_office_vln_vla.perception.grid import FREE, OCCUPIED
from g1_office_vln_vla.perception.object_memory import ObjectMemory
from g1_office_vln_vla.perception.scan_mapper import ScanMapper
from g1_office_vln_vla.sim.base import Detection
from g1_office_vln_vla.tests.helpers import CAM, box_depth


def test_camera_round_trip():
    pose = (1.0, -2.0, 0.7)
    x, y, z = CAM.unproject(200, 150, 2.5, pose)
    u, v, d = CAM.project(x, y, z, pose)
    assert np.allclose([u, v, d], [200, 150, 2.5])


def test_mapper_keeps_desk_when_looking_over_it():
    """v1 erased low obstacles whenever a ray passed above them."""
    m = ScanMapper(CAM)
    desk, wall = (1.5, -.5, 2.1, .5, .75), (3.6, -3, 3.8, 3, 2.5)
    for _ in range(6):
        m.update(box_depth((0, 0, 0), [desk, wall]), (0, 0, 0))
    g = m.get_discrete_map()
    r, c = m.world_to_grid(1.55, 0.0)
    assert (g[r - 1:r + 2, c - 1:c + 2] == OCCUPIED).sum() >= 4
    assert g[m.world_to_grid(1.0, 0.0)] == FREE
    assert g[m.world_to_grid(3.6, 0.0)] == OCCUPIED


def test_people_are_tracked_not_mapped():
    m = ScanMapper(CAM)
    for k in range(4):
        y = -0.5 + 0.1 * k
        depth = box_depth((0, 0, 0), [(2.0, y - .2, 2.3, y + .2, 1.7)])
        mask = depth < box_depth((0, 0, 0), []) - 0.05
        r, c = np.nonzero(mask)
        m.update(depth, (0, 0, 0), [Detection("person", .9, (c.min(), r.min(), c.max(), r.max()), mask)], now=0.25 * k)
    assert len(m.humans) == 1 and abs(m.humans[0][0] - 2.1) < .3 and m.humans[0][4] > 0.1
    assert m.get_discrete_map()[m.world_to_grid(2.0, -0.2)] != OCCUPIED


def test_memory_corrects_far_mistakes():
    mem = ObjectMemory()
    for dist, label, conf in ((5.0, "printer", .4), (4.5, "printer", .4), (2.0, "microwave", .8), (1.6, "microwave", .9), (1.4, "microwave", .9)):
        pose = (3.0 - dist, 0.0, 0.0)
        u, v, d = CAM.project(3.0, 0.0, 1.0, pose)
        depth = np.full((CAM.h, CAM.w), float(d), np.float32)
        mem.update([Detection(label, conf, (int(u) - 12, int(v) - 12, int(u) + 12, int(v) + 12))], depth, CAM, pose)
    assert len(mem.items) == 1 and mem.items[0].verified("microwave") and not mem.items[0].verified("printer")


def test_bump_is_remembered_where_the_robot_was_pushing():
    """Sliding sideways into glass used to mark the floor in front of the robot, so it touched the same pane again and again."""
    m = ScanMapper(CAM)
    m.update(box_depth((0, 0, 0), []), (0, 0, 0))
    m.mark_blocked((0.0, 0.0, 0.0), (0.0, -0.25))
    grid = m.get_discrete_map()
    assert grid[m.world_to_grid(0.0, -0.30)] == OCCUPIED
    assert grid[m.world_to_grid(0.45, 0.0)] != OCCUPIED


def test_bump_survives_looking_through_glass():
    """Depth passes through glass and reports free floor behind it: that must not erase what the body felt."""
    m = ScanMapper(CAM)
    m.mark_blocked((0.0, 0.0, 0.0), (0.6, 0.0))
    for _ in range(12):
        m.update(box_depth((-1.0, 0, 0), []), (-1.0, 0, 0))
    assert m.get_discrete_map()[m.world_to_grid(0.38, 0.0)] == OCCUPIED


def test_two_objects_in_one_image_stay_two_objects():
    """A microwave on a kitchen counter used to be merged into the counter: neither label ever won, so the robot never stopped at it."""
    mem, pose = ObjectMemory(), (0.0, 0.0, 0.0)
    depth = np.full((CAM.h, CAM.w), 2.0, np.float32)
    counter, microwave = Detection("kitchen counter", .95, (110, 120, 210, 190)), Detection("microwave", .7, (165, 95, 195, 118))
    for seen in ([counter], [counter, microwave], [microwave, counter], [microwave], [counter, microwave], [microwave, counter]):
        mem.update(seen, depth, CAM, pose)
    assert sorted(i.label for i in mem.items) == ["kitchen counter", "microwave"]
    assert all(i.verified(i.label) for i in mem.items)
