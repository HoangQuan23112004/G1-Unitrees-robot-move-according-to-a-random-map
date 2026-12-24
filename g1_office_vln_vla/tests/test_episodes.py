"""Closed-loop episodes in the MuJoCo office. Each test owns its simulator, so they can run side by side."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from g1_office_vln_vla import rollout
from g1_office_vln_vla.perception.scan_mapper import ScanMapper
from g1_office_vln_vla.runner import run_episode
from g1_office_vln_vla.sim.base import VLNEpisode
from g1_office_vln_vla.sim.mujoco_office import MujocoOfficeSim
from g1_office_vln_vla.sim.office_layout import make_episode

pytestmark = pytest.mark.slow


@pytest.fixture
def office():
    """Office 100 with one person and a route episode."""
    sim = MujocoOfficeSim(100, 1, ego_hw=(240, 320), render_overview=False)
    yield sim, make_episode(sim.layout, "route", np.random.default_rng(100))
    sim.close()


def pingpong():
    """A policy that turns left and right for ever unless it is told to pick a goal."""
    calls = []

    def policy(messages, prefix=""):
        calls.append(prefix)
        return prefix + "500,900)" if prefix else "TURN_LEFT(30)" if len(calls) % 2 else "TURN_RIGHT(30)"
    return policy


def test_following_the_labels_reaches_the_goal(tmp_path):
    """A student that copies the teacher perfectly must succeed. (It once scored 0 %: turn labels in the camera's blind zone.)"""
    sim = MujocoOfficeSim(905, 0, render_overview=False)
    ep = make_episode(sim.layout, "route", np.random.default_rng([5, 0]))
    m = run_episode(sim, ep, "vla", None, 200, record_dir=tmp_path, beta=1.1)
    sim.close()
    acts = [json.loads(line)["messages"][-1]["content"][0]["text"][:6] for line in Path(m["jsonl"]).read_text(encoding="utf-8").splitlines()]
    assert m["sr"] == 1.0, m
    assert not any({x, y} == {"TURN_L", "TURN_R"} for x, y in zip(acts, acts[1:])), acts


def test_expert_records_video_and_dataset(tmp_path):
    sim = MujocoOfficeSim(100, 1, ego_hw=(240, 320))
    ep = make_episode(sim.layout, "route", np.random.default_rng(100))
    m = run_episode(sim, ep, "expert", video=str(tmp_path / "v.mp4"), record_dir=tmp_path / "rec", frame_every=12)
    sim.close()
    assert m["sr"] == 1.0 and m["collisions"] == 0 and m["samples"] > 10 and Path(m["video"]).stat().st_size > 50_000, m


def test_invalid_answers_are_counted_and_stop_is_obeyed(office, tmp_path):
    calls = []

    def policy(messages):                                                # only turns, answers nonsense once, then stops
        calls.append(messages)
        return "STOP()" if len(calls) > 3 else "nonsense" if len(calls) == 2 else "TURN_LEFT(30)"
    m = run_episode(*office, "vla", policy, record_dir=tmp_path, ep_index=1)
    assert m["stopped"] and m["invalid_actions"] == 1 and m["samples"] >= 4


def test_decision_log_changes_nothing(tmp_path):
    """Same office and seed with and without the log. The policy points at a wall, so the map has no path and the cage holds the robot."""
    runs = []
    for log in (True, False):
        sim = MujocoOfficeSim(905, 1, render_overview=False)
        ep = make_episode(sim.layout, "route", np.random.default_rng([5, 0]))
        acts = iter(["GOAL(500,700)", "TURN_LEFT(60)", "GOAL(480,520)"] * 40)
        runs.append(run_episode(sim, ep, "vla", lambda messages, prefix="": next(acts), 90, record_dir=tmp_path / str(log), log_decisions=log))
        sim.close()
    decisions = runs[0].pop("decisions")
    assert "decisions" not in runs[1] and {k: v for k, v in runs[0].items() if k != "jsonl"} == {k: v for k, v in runs[1].items() if k != "jsonl"}
    assert decisions[0]["step"] == 0 and {d["action"][:4] for d in decisions} == {"GOAL", "TURN"}
    assert all(("path" in d) == d["action"].startswith("GOAL") for d in decisions)
    samples = [json.loads(line) for line in Path(runs[0]["jsonl"]).read_text(encoding="utf-8").splitlines()]
    turns = [s for s in samples if s["messages"][-1]["content"][0]["text"].startswith("TURN")]
    assert all(isinstance(s["meta"]["turn_blocked"], bool) for s in turns)


def test_robot_gets_out_of_places_where_it_hovered(tmp_path):
    """Val offices where following the labels used to end with 40 s in one place (docs/loi_ket_tai_cho.md)."""
    for seed, version, before in ((961, 1, 300), (926, 2, 184)):
        m = rollout.job(rollout.defaults(scene=seed, seed=seed - 900, tasks=["route"], videos=0, office_version=version, split="val", policy="vla", beta=1.1,
                                         record=str(tmp_path), out=str(tmp_path), fixes=["path", "aside", "back_off"]))[0]
        assert m["sr"] == 1.0 and m["steps"] < before / 2, m


def test_loop_guard_breaks_endless_turning(office, tmp_path):
    m = run_episode(*office, "vla", pingpong(), 60, record_dir=tmp_path, ep_index=2)
    assert m["loop_breaks"] > 0 and m["path_m"] > 0.3, m


def test_loop_guard_can_be_switched_off(office, tmp_path):
    m = run_episode(*office, "vla", pingpong(), 60, record_dir=tmp_path, ep_index=3, loop_guard=False)
    assert m["loop_breaks"] == 0


@pytest.mark.parametrize("person_near, marks", [(False, True), (True, False)])
def test_contact_with_a_person_leaves_no_obstacle(office, monkeypatch, person_near, marks):
    """Bumps are permanent, people are not: touching a person must not wall off the hallway."""
    sim, ep = office
    marked = []
    monkeypatch.setattr(ScanMapper, "mark_blocked", lambda self, pose, motion: marked.append(pose))
    monkeypatch.setattr(ScanMapper, "_update_humans", lambda self, depth, pose, people, now: setattr(
        self, "humans", [(pose[0] + 0.5, pose[1], now, 0.0, 0.0)] if person_near else []))
    monkeypatch.setattr(sim, "step", lambda u, dt: True)
    run_episode(sim, ep, "modular", max_steps=4)
    assert bool(marked) == marks


@pytest.mark.parametrize("yields", [True, False])
def test_people_make_way_only_when_asked_to(yields):
    """The robot stands in the lane of a walking person. A person who does not yield comes closer than the contact distance."""
    sim = MujocoOfficeSim(900, 1, ego_hw=(36, 48), render_overview=False, people_yield=yields)
    hall, y = sim.layout.rooms[0], sim.people[0]["y"]
    sim.reset(VLNEpisode("route", "", ((hall.x0 + hall.x1) / 2, y, 0.0)))
    nearest = 9.0
    for _ in range(200):
        sim.step((0.0, 0.0, 0.0), 0.25)
        nearest = min(nearest, sim.human_distance())
    sim.close()
    assert (nearest > 0.42) == yields, nearest
