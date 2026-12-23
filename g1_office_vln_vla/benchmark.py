"""Parallel benchmark on procedurally generated offices.

    python -m g1_office_vln_vla.benchmark --policies modular expert v1 --tasks route object explore --episodes 20

Seeds >= 1000 are the test split and are never used for tuning or for training data.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
TEST_SEED0 = 1000


def run_v1(sim, ep, max_steps: int) -> dict:
    """The original stack (OnlineOccupancyMapper + VLNFrontierPlanner + SafetyShield) in the same simulator.

    The old script never told the planner how far the target was, so goal mode could not succeed; here it is given the
    detector distance, i.e. this baseline is slightly better than the original code.
    """
    from g1_office_vln_vla.perception import OnlineOccupancyMapper, TopologicalSceneGraph, VLFMValueMap
    from g1_office_vln_vla.runner import coverage, goal_distance, ndtw
    from g1_office_vln_vla.safety import SafetyConfig, SafetyShield
    from g1_office_vln_vla.sim.base import path_length
    from g1_office_vln_vla.vln_planner.explorer import VLNFrontierPlanner

    sim.camera_pitch = 0.0
    obs = sim.reset(ep)
    mapper = OnlineOccupancyMapper(24.0, 0.05)
    mapper._rc = lambda x, y: (np.rint(np.asarray(y) / .05).astype(int) + mapper.origin, np.rint(np.asarray(x) / .05).astype(int) + mapper.origin)
    sim.need_rgb = False
    vmap, topo, shield = VLFMValueMap(mapper), TopologicalSceneGraph(1.2), SafetyShield(SafetyConfig())
    plan = VLNFrontierPlanner(mapper, vmap, topo, "explore" if ep.task == "explore" else "goal", ep.instruction)
    trail, col, human, fb, done, clear = [tuple(obs.pose[:2])], 0, 0, None, False, 9.0
    for step in range(max_steps):
        depth = np.where(np.isfinite(obs.depth), obs.depth, 10.0).astype(np.float32)
        mapper.update_from_depth(depth, *obs.pose)
        goal_d, person = None, 10.0
        for d in obs.detections:
            v = depth[d.mask]
            if d.label == ep.goal_label:
                goal_d = min(goal_d or 99.0, float(np.percentile(v, 25)))
            person = min(person, float(np.percentile(v, 25))) if d.label == "person" else person
        vmap.update(*obs.pose, 1.0 if goal_d else 0.5)
        topo.update(obs.pose[:2])
        sg = plan.plan(*obs.pose, fb, goal_d)
        done = sg.done
        if done:
            break
        glass = any("glass" in d.label and 93 < (d.bbox[0] + d.bbox[2]) / 2 < 227 for d in obs.detections)
        u, fb = shield.filter(sg.u_nom, depth, 0.25, person, glass)
        col += sim.step(u, 0.25)
        human += sim.human_distance() < 0.55 and abs(u[0]) > 0.05
        clear = min(clear, sim.clearance())
        obs = sim.observe()
        trail.append(tuple(obs.pose[:2]))
    walked = path_length(trail)
    m = dict(scene=sim.scene_id, task=ep.task, policy="v1", steps=step + 1, stopped=done, collisions=int(col), human_violations=int(human),
             path_m=round(walked, 2), coverage=round(coverage(sim, mapper), 4), min_clearance_m=round(float(clear), 3))
    if ep.goal_points:
        ne = goal_distance(ep, obs.pose)
        ok = done and ne <= 1.0
        m.update(ne_m=round(ne, 2), sr=float(ok), sr3=float(done and ne <= 3), spl=float(ok) * ep.shortest_m / max(walked, ep.shortest_m),
                 ndtw=ndtw(trail, ep.reference_path))
    return m


def worker(job) -> dict:
    policy, task, seed, steps, people = job
    from g1_office_vln_vla.runner import run_episode
    from g1_office_vln_vla.sim.mujoco_office import MujocoOfficeSim
    from g1_office_vln_vla.sim.office_layout import make_episode
    import cv2
    cv2.setNumThreads(1)
    sim = MujocoOfficeSim(seed, people, ego_hw=(240, 320), render_overview=False)
    ep = make_episode(sim.layout, task, np.random.default_rng(seed))
    if policy == "v1":
        m = run_v1(sim, ep, steps)
    else:
        name, _, flag = policy.partition("-")
        m = run_episode(sim, ep, name, max_steps=steps, use_cage=flag != "nocage", seed=seed)
        m["policy"] = policy
    sim.close()
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policies", nargs="+", default=["modular", "expert", "v1"])
    ap.add_argument("--tasks", nargs="+", default=["route", "object", "explore"])
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--seed0", type=int, default=TEST_SEED0)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--people", type=int, default=1)
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)))
    ap.add_argument("--out")
    a = ap.parse_args()
    from g1_office_vln_vla.runner import summarize
    jobs = [(p, t, a.seed0 + k, a.steps, a.people) for t in a.tasks for p in a.policies for k in range(a.episodes) if not (p.startswith("expert") and t != "route")]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(worker, jobs))
    table = {}
    for t in a.tasks:
        for p in a.policies:
            sel = [r for r in rows if r["task"] == t and r["policy"] == p]
            if sel:
                table[f"{t}/{p}"] = s = summarize(sel)
                print(f"{t:8s} {p:15s} " + "  ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in s.items()))
    print(f"[{time.time() - t0:.0f}s, {len(rows)} episodes]")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(dict(summary=table, episodes=rows), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
