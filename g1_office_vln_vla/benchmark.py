"""Parallel benchmark on procedurally generated offices.

    python -m g1_office_vln_vla.benchmark --policies modular expert v1 --tasks route object explore --episodes 20

Seeds from 1000 are the test split (see rollout.SPLITS): never tune on them.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from g1_office_vln_vla.rollout import SPLITS

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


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
        from g1_office_vln_vla.baselines.v1.run import run_v1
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
    ap.add_argument("--seed0", type=int, default=SPLITS["test"].start)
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
