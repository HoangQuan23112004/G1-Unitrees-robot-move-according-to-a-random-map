"""Tests for the v2 stack (no GPU, no training libraries).   python -m g1_office_vln_vla.test_v2 [-k name]"""

from __future__ import annotations

import sys
import tempfile
import time

import numpy as np

from g1_office_vln_vla.embodiment import G1Gait
from g1_office_vln_vla.perception.occupancy_map import FREE, OCCUPIED
from g1_office_vln_vla.perception.object_memory import ObjectMemory
from g1_office_vln_vla.perception.scan_mapper import PinholeCamera, ScanMapper
from g1_office_vln_vla.safety.cage import SafetyCage
from g1_office_vln_vla.sim.base import Detection, wrap
from g1_office_vln_vla.sim.office_layout import CATALOG, generate_office, make_episode
from g1_office_vln_vla.vla_policy import pixel_goal as pg
from g1_office_vln_vla.vln_planner.modular import Decision, parse_instruction

CAM = PinholeCamera((240, 320), 87.0, 1.22, np.radians(15), 0.08)


def box_depth(pose, boxes, cam=CAM):
    """Depth image of a floor plus axis-aligned boxes (x0, y0, x1, y1, z1), by ray casting."""
    v, u = np.mgrid[0:cam.h, 0:cam.w]
    o = np.stack(cam.unproject(u, v, np.zeros(u.shape), pose), -1)
    d = np.stack(cam.unproject(u, v, np.ones(u.shape), pose), -1) - o
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(d[..., 2] < -1e-6, -o[..., 2] / d[..., 2], np.inf)
        for x0, y0, x1, y1, z1 in boxes:
            a = (np.array([x0, y0, 0.0]) - o) / d
            b = (np.array([x1, y1, z1]) - o) / d
            lo, hi = np.minimum(a, b).max(-1), np.maximum(a, b).min(-1)
            t = np.where((lo < hi) & (lo > 0), np.minimum(t, lo), t)
    t[t > 8] = np.inf
    return t.astype(np.float32)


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


def test_memory_corrects_far_mistakes():
    mem = ObjectMemory()
    for dist, label, conf in ((5.0, "printer", .4), (4.5, "printer", .4), (2.0, "microwave", .8), (1.6, "microwave", .9), (1.4, "microwave", .9)):
        pose = (3.0 - dist, 0.0, 0.0)
        u, v, d = CAM.project(3.0, 0.0, 1.0, pose)
        depth = np.full((CAM.h, CAM.w), float(d), np.float32)
        mem.update([Detection(label, conf, (int(u) - 12, int(v) - 12, int(u) + 12, int(v) + 12))], depth, CAM, pose)
    assert len(mem.items) == 1 and mem.items[0].verified("microwave") and not mem.items[0].verified("printer")


def test_instructions():
    p = parse_instruction("Leave the room through the door, turn left into the hallway, take the second doorway on the right, go into the pantry, and stop next to the microwave.")
    assert (p.target, p.room, p.turn, p.door_side, p.leave_first) == ("microwave", "pantry", "left", "right", True)
    assert parse_instruction("Look for a coffee machine and stop next to it.").target == "coffee machine"
    assert parse_instruction("Walk past the plant, and wait by the sofa.").target == "sofa"


def test_generated_instructions_match_geometry():
    """The turn and door side in the text must agree with the reference path."""
    checked = 0
    for seed in range(40):
        lay = generate_office(seed)
        ep = make_episode(lay, "route", np.random.default_rng(seed))
        assert ep.goal_label in CATALOG and ep.goal_label in ep.instruction
        p = parse_instruction(ep.instruction)
        ids = [lay.room_at(*q) for q in ep.reference_path]
        if p.turn in ("left", "right") and ids[0] > 0:
            room = lay.rooms[ids[0]]
            hall = [q for q, i in zip(ep.reference_path, ids) if i == 0]
            out = np.array([0, -room.side])
            go = np.array(hall[-1]) - np.array(hall[0])
            assert (out[0] * go[1] - out[1] * go[0] > 0) == (p.turn == "left"), ep.instruction
            if p.door_side:
                cross = np.sign(go[0]) * lay.rooms[ids[-1]].side
                assert (cross > 0) == (p.door_side == "left"), ep.instruction
            checked += 1
    assert checked >= 10


def test_action_grammar_and_labels():
    assert pg.parse_action("GOAL(512, 640)") == ("GOAL", 512, 640)
    assert pg.parse_action("turn_left(30)") == ("TURN", 30.0) and pg.parse_action("TURN_RIGHT(15deg)") == ("TURN", -15.0)
    assert pg.parse_action("STOP()") == ("STOP",) and pg.parse_action("walk on") is None and pg.parse_action("GOAL(5000,1)") is None
    depth = box_depth((0, 0, 0), [])
    lab = pg.decision_to_label(Decision("GOAL", (3, .5), path=[(0, 0), (1.5, .2), (3, .5)]), (0, 0, 0), depth, CAM)
    _, u, v = pg.parse_action(lab)
    wp = pg.pixel_to_waypoint(u, v, (0, 0, 0), depth, CAM)
    assert np.hypot(wp[0] - 3, wp[1] - .5) < 0.15, (lab, wp)
    assert pg.decision_to_label(Decision("GOAL", (-2, 0), path=[(0, 0), (-1, .1), (-2, .1)]), (0, 0, 0), depth, CAM).startswith("TURN_LEFT")
    hidden = pg.decision_to_label(Decision("GOAL", (4, 0), path=[(0, 0), (4, 0)]), (0, 0, 0), box_depth((0, 0, 0), [(2, -1, 2.2, 1, 2)]), CAM)
    wp = pg.pixel_to_waypoint(*pg.parse_action(hidden)[1:], (0, 0, 0), depth, CAM)
    assert wp[0] < 2.15, "label points behind a wall"


def test_mirroring_is_an_involution():
    s = "Turn left, take the door on your RIGHT. GOAL(250,600)"
    assert pg.mirror_text(s) == "Turn right, take the door on your LEFT. GOAL(750,600)" and pg.mirror_text(pg.mirror_text(s)) == s


def test_prompt_does_not_leak_the_answer():
    text = pg.build_messages(["a.jpg", "m.png"], "Go to a sofa.", 2.0, "GOAL(1,2)", False)[1]["content"][-1]["text"].lower()
    assert "hint" not in text and "planner" not in text and "sub-goal" not in text


def test_gait_keeps_joint_limits():
    g = G1Gait()
    q = np.array([g.advance((.6, 0, .3), .1) for _ in range(60)])
    assert (q[:, [3, 9]] > -0.08).all() and (q[:, [3, 9]] < 2.8).all() and np.ptp(q[:, 0]) > 0.3


def test_following_the_labels_reaches_the_goal():
    """A student that copies the teacher perfectly must succeed. (It once scored 0 %: turn labels in the camera's blind zone.)"""
    import json
    import tempfile
    from g1_office_vln_vla.runner import run_episode
    from g1_office_vln_vla.sim.mujoco_office import MujocoOfficeSim
    from g1_office_vln_vla.sim.office_layout import make_episode
    sim = MujocoOfficeSim(905, 0, render_overview=False)
    ep = make_episode(sim.layout, "route", np.random.default_rng([5, 0]))
    with tempfile.TemporaryDirectory() as d:
        m = run_episode(sim, ep, "vla", None, 200, record_dir=d, beta=1.1)
        with open(m["jsonl"], encoding="utf-8") as f:
            acts = [json.loads(l)["messages"][-1]["content"][0]["text"][:6] for l in f]
    sim.close()
    assert m["sr"] == 1.0, m
    assert not any({x, y} == {"TURN_L", "TURN_R"} for x, y in zip(acts, acts[1:])), acts


def test_closed_loop_episode_with_video_and_dataset():
    from g1_office_vln_vla.runner import run_episode
    from g1_office_vln_vla.sim.mujoco_office import MujocoOfficeSim
    from pathlib import Path
    with tempfile.TemporaryDirectory() as td:
        sim = MujocoOfficeSim(100, 1, ego_hw=(240, 320))
        ep = make_episode(sim.layout, "route", np.random.default_rng(100))
        m = run_episode(sim, ep, "expert", video=f"{td}/v.mp4", record_dir=f"{td}/rec", frame_every=4)
        assert m["sr"] == 1.0 and m["collisions"] == 0 and m["samples"] > 10 and Path(m["video"]).stat().st_size > 50_000, m
        calls = []

        def fake(messages):                                              # a policy that only turns, then stops
            calls.append(messages)
            return "STOP()" if len(calls) > 3 else "nonsense" if len(calls) == 2 else "TURN_LEFT(30)"
        m = run_episode(sim, ep, "vla", fake, record_dir=f"{td}/dag", ep_index=1)
        assert m["stopped"] and m["invalid_actions"] == 1 and m["samples"] >= 4

        asked = []

        def pingpong(messages, prefix=""):                               # turns left and right for ever unless told to pick a goal
            asked.append(prefix)
            return prefix + "500,900)" if prefix else "TURN_LEFT(30)" if len(asked) % 2 else "TURN_RIGHT(30)"
        m = run_episode(sim, ep, "vla", pingpong, 60, video=None, record_dir=f"{td}/dag", ep_index=2)
        assert m["loop_breaks"] > 0 and m["path_m"] > 0.3, m
        m = run_episode(sim, ep, "vla", pingpong, 60, record_dir=f"{td}/dag", ep_index=3, loop_guard=False)
        assert m["loop_breaks"] == 0
        sim.close()


if __name__ == "__main__":
    pick = sys.argv[sys.argv.index("-k") + 1] if "-k" in sys.argv else ""
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and pick in name:
            t = time.time()
            try:
                fn()
                print(f"PASS {name} ({time.time() - t:.1f}s)")
            except Exception as e:
                bad += 1
                print(f"FAIL {name}: {type(e).__name__}: {e}")
    sys.exit(bad > 0)
