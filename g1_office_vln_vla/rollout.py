"""Batch roll-outs for data collection, DAgger and closed-loop evaluation, in either simulator.

    python -m g1_office_vln_vla.rollout --backend mujoco --split train --policy expert --episodes 200 --record runs/bc
    python -m g1_office_vln_vla.rollout --backend mujoco --split train --policy vla --beta 0.3 --record runs/dagger1
    python -m g1_office_vln_vla.rollout --backend habitat --split test --policy vla --videos 2 --out runs/eval
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from typing import Optional

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

SPLITS = {"val": range(900, 1000), "test": range(1000, 10_000), "train": range(10_000, 1_000_000)}      # office seeds


def office_seeds(split: str, offset: int, n: int) -> list:
    """Seeds of n offices. Refuses to run past the end of a split, because the next seeds belong to another one."""
    allowed = SPLITS[split]
    if offset < 0 or offset + n > len(allowed):
        raise ValueError(f"{split} has {len(allowed)} offices; {n} from offset {offset} would leave the split")
    return list(allowed[offset:offset + n])


def job(a: dict) -> list:
    """Several episodes in one scene; returns their metrics."""
    import cv2
    cv2.setNumThreads(1)
    from g1_office_vln_vla.language_ablation import reword
    from g1_office_vln_vla.runner import run_episode
    from g1_office_vln_vla.vla_policy.client import RemotePolicy
    k, tasks, video = a["scene"], a["tasks"], a["videos"] > 0
    vla = RemotePolicy(a["url"]) if a["policy"] == "vla" else None
    if a["backend"] == "mujoco":
        from g1_office_vln_vla.sim.mujoco_office import MujocoOfficeSim
        from g1_office_vln_vla.sim.office_layout import make_episode
        sim = MujocoOfficeSim(k, a["people"], render_overview=video, people_yield=not a["people_fixed"], version=a["office_version"])
        new = lambda t, rng: make_episode(sim.layout, t, rng)
    else:
        from g1_office_vln_vla.sim.habitat_office import HabitatOfficeSim
        det = None
        if a["detector"] == "yolo":
            from g1_office_vln_vla.perception.yolo_detector import YoloWorldDetector
            det = YoloWorldDetector()
        sim = HabitatOfficeSim(k, a["data_dir"], a["people"], render_overview=video, detector=det, people_yield=not a["people_fixed"])
        new = sim.make_episode
    rows = []
    for i, task in enumerate(tasks):
        try:
            ep = new(task, np.random.default_rng([a["seed"], i]))
        except RuntimeError as e:
            print("skipped:", e, flush=True)
            continue
        ep = reword(ep, a["wording"])
        policy = a["policy"]
        if policy == "expert" and task != "route":
            policy = "modular"                                          # realizable teacher for exploration and ObjectNav
        path = str(Path(a["out"]) / f"{sim.scene_id}_{i}_{task}_{a['policy']}.mp4") if i < a["videos"] else None
        m = run_episode(sim, ep, policy, vla, a["steps"], a["perturb"], path, a["record"], i + a["ep_offset"], a["beta"],
                        not a["no_cage"], a["seed"], use_map=not a["no_map"], loop_guard=not a["no_loop_guard"], map_parts=a["map_parts"],
                        barrier=a["barrier"], old_labels=a["old_labels"], fixes=a["fixes"])
        items = getattr(sim.layout, "items", None) or getattr(sim, "items", [])
        rows.append(dict(m, wording=a["wording"], same_kind=sum(i.label == ep.goal_label for i in items)))     # 1: the goal is the only object of its kind
    sim.close()
    return rows


def report(args: dict, rows: list, failed: list) -> int:
    """Print and save the metrics. Returns the exit code: 1 if scenes are missing from the means."""
    from g1_office_vln_vla.runner import summarize
    name = f"{args['backend']}/{args['split']}"
    summary = {t: summarize([r for r in rows if r["task"] == t]) for t in sorted({r["task"] for r in rows})}
    for t, s in summary.items():
        print(f"{name} {t} {args['policy']}:", "  ".join(f"{k}={v}" for k, v in s.items()))
    if failed:
        print(f"WARNING: {len(failed)} scenes crashed and are not part of the means:", ", ".join(str(f["scene"]) for f in failed))
    if args["record"]:
        print("samples recorded:", sum(r.get("samples", 0) for r in rows))
    out = Path(args["out"])
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(dict(args=args, summary=summary, failed=failed, episodes=rows), indent=1)
    (out / f"metrics_{args['backend']}_{args['split']}_{args['policy']}.json").write_text(text, encoding="utf-8")
    return int(bool(failed))


def run_jobs(jobs: list, workers: int, log: Optional[Path] = None) -> tuple:
    """Run the jobs in parallel. Returns (rows, failed); a scene that crashes does not stop the others.

    With `log`, finished jobs are written to that file at once and are not repeated when the same command is started again
    (Colab may disconnect in the middle of a long run). Jobs are recognised by all options that change their result."""
    rows, failed, t0 = [], [], time.time()
    key = lambda j: json.dumps({k: v for k, v in j.items() if k not in ("workers", "url", "episodes", "resume")}, sort_keys=True)
    if log and log.exists():
        done, text = {}, log.read_text(encoding="utf-8")
        for line in text.splitlines():
            try:
                d = json.loads(line)
                done[d["job"]] = d["rows"]
            except ValueError:                                              # cut off while it was written: that job runs again
                print("ignored an incomplete line in", log.name, flush=True)
        if text and not text.endswith("\n"):
            with log.open("a", encoding="utf-8") as h:
                h.write("\n")
        rows = [r for j in jobs for r in done.get(key(j), [])]
        jobs = [j for j in jobs if key(j) not in done]
        print(f"{len(rows)} episodes were already finished", flush=True)
    total = len(rows) + sum(len(j["tasks"]) for j in jobs)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        futures = {ex.submit(job, j): j for j in jobs}
        for f in as_completed(futures):
            try:
                new = f.result()
                rows += new
                if log:
                    with log.open("a", encoding="utf-8") as h:
                        h.write(json.dumps(dict(job=key(futures[f]), rows=new)) + "\n")
            except Exception as e:
                failed.append(dict(scene=futures[f]["scene"], error=f"{type(e).__name__}: {e}"))
                print(f"scene {futures[f]['scene']} failed: {type(e).__name__}: {e}", flush=True)
            print(f"\r{len(rows)}/{total} episodes, {time.time() - t0:.0f}s", end="", flush=True)
    print()
    return rows, failed


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["mujoco", "habitat"], default="mujoco")
    ap.add_argument("--data-dir", default="/content/habitat_data/replica_cad")
    ap.add_argument("--split", choices=["train", "val", "test"], default="test")
    ap.add_argument("--policy", choices=["expert", "modular", "follower", "vla"], default="modular")
    ap.add_argument("--tasks", nargs="+", default=["route"], help="cycled over the episodes of a scene")
    ap.add_argument("--episodes", type=int, default=24)
    ap.add_argument("--per-scene", type=int, default=3)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--office-version", type=int, choices=[1, 2], default=1, help="1: offices of the published results; 2: the route instruction is needed (see office_layout.py)")
    ap.add_argument("--people", type=int, default=1)
    ap.add_argument("--record")
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--perturb", type=float, default=0.0)
    ap.add_argument("--ep-offset", type=int, default=0, help="keeps file names of DAgger rounds apart")
    ap.add_argument("--seed-offset", type=int, default=0, help="use other offices / start poses")
    ap.add_argument("--url", default="http://127.0.0.1:8011")
    ap.add_argument("--detector", choices=["oracle", "yolo"], default="oracle")
    ap.add_argument("--no-cage", action="store_true")
    ap.add_argument("--barrier", choices=["hard", "soft", "none"], default="hard", help="MPPI with certified commands, with the barrier only as a cost, or without it")
    ap.add_argument("--people-fixed", action="store_true", help="people never make way for the robot")
    ap.add_argument("--no-map", action="store_true", help="replace the map image by plain grey")
    ap.add_argument("--map-parts", nargs="*", choices=["geometry", "trail", "labels"], default=["geometry", "trail", "labels"],
                    help="draw only these parts of the map image; use the same choice for recording and for driving")
    ap.add_argument("--wording", choices=["full", "label_only", "lr_swapped"], default="full", help="change the instruction, see language_ablation.py")
    ap.add_argument("--old-labels", action="store_true", help="record the faulty labels of the first training round (experiment only)")
    ap.add_argument("--fixes", nargs="*", choices=["path", "aside", "back_off"], default=[], help="against robots that hover in one place, see runner.run_episode")
    ap.add_argument("--no-loop-guard", action="store_true", help="let the policy turn back and forth as long as it likes")
    ap.add_argument("--videos", type=int, default=0, help="overview videos of the first N episodes of the first scene")
    ap.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)), help="with --policy vla use about 16: more simulators fill the GPU batch")
    ap.add_argument("--resume", action="store_true", help="keep finished scenes in a log next to the metrics and skip them when the command is started again")
    ap.add_argument("--out", default="runs/rollout")
    return ap


def defaults(**changes) -> dict:
    """The options of one job without the command line."""
    return dict(vars(parser().parse_args([])), **changes)


def main() -> None:
    ap = parser()
    a = ap.parse_args()
    n = -(-a.episodes // a.per_scene)
    if a.backend == "mujoco":
        try:
            scenes = office_seeds(a.split, a.seed_offset, n)
        except ValueError as e:
            ap.error(str(e))
    else:
        from g1_office_vln_vla.sim.habitat_office import list_scenes
        names = list_scenes(a.data_dir, "train" if a.split == "train" else "test")
        if not names:
            sys.exit(f"no ReplicaCAD scenes in {a.data_dir}")
        np.random.default_rng(0).shuffle(names)
        scenes = [names[(i + a.seed_offset) % len(names)] for i in range(n)]
    base = vars(a)
    jobs = []
    for i, s in enumerate(scenes):
        m = min(a.per_scene, a.episodes - i * a.per_scene)
        jobs.append(dict(base, scene=s, seed=a.seed_offset + i, tasks=[a.tasks[(i * a.per_scene + j) % len(a.tasks)] for j in range(m)], videos=a.videos if i == 0 else 0))
    log = Path(a.out) / f"metrics_{a.backend}_{a.split}_{a.policy}.jsonl" if a.resume else None
    if log:
        log.parent.mkdir(parents=True, exist_ok=True)
    rows, failed = run_jobs(jobs, a.workers, log)
    if not rows:
        sys.exit("every scene failed")
    if len(rows) < a.episodes:
        print(f"WARNING: only {len(rows)} of {a.episodes} episodes finished")
    sys.exit(report(base, rows, failed))


if __name__ == "__main__":
    main()
