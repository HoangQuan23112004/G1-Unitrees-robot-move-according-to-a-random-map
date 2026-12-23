"""Runs the v1 stack in the current simulator, as a baseline for benchmark.py."""

from __future__ import annotations

import numpy as np

from g1_office_vln_vla.baselines.v1.explorer import VLNFrontierPlanner
from g1_office_vln_vla.baselines.v1.occupancy_map import OnlineOccupancyMapper
from g1_office_vln_vla.baselines.v1.safety_shield import SafetyConfig, SafetyShield
from g1_office_vln_vla.baselines.v1.semantic_memory import TopologicalSceneGraph, VLFMValueMap
from g1_office_vln_vla.runner import coverage, goal_distance, ndtw
from g1_office_vln_vla.sim.base import path_length


def run_v1(sim, ep, max_steps: int) -> dict:
    """The original stack (OnlineOccupancyMapper + VLNFrontierPlanner + SafetyShield) in the same simulator.

    The old script never told the planner how far the target was, so goal mode could not succeed; here it is given the
    detector distance, i.e. this baseline is slightly better than the original code.
    """
    sim.camera_pitch = 0.0
    obs = sim.reset(ep)
    mapper = OnlineOccupancyMapper(24.0, 0.05)
    mapper._rc = lambda x, y: (np.rint(np.asarray(y) / .05).astype(int) + mapper.origin, np.rint(np.asarray(x) / .05).astype(int) + mapper.origin)
    sim.need_rgb = False
    vmap, topo, shield = VLFMValueMap(mapper), TopologicalSceneGraph(1.2), SafetyShield(SafetyConfig())
    plan = VLNFrontierPlanner(mapper, vmap, topo, "explore" if ep.task == "explore" else "goal", ep.instruction)
    trail, col, human, fb, done, clear = [tuple(obs.pose[:2])], 0, 0, None, False, 9.0
    step = 0
    for step in range(max_steps):  # noqa: B007 - the last value is the episode length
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
