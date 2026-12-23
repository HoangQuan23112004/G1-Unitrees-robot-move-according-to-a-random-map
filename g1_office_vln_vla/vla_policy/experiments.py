"""Controlled training experiments: what each part of the recipe is worth, with several training seeds. Runs on Colab.

    python -m g1_office_vln_vla.vla_policy.experiments --groups map dagger --list      # stages and time, runs nothing
    python -m g1_office_vln_vla.vla_policy.experiments --groups map dagger --runs $RUNS
    python -m g1_office_vln_vla.vla_policy.experiments --groups map dagger --runs $RUNS --report

  map      one model per kind of map image: full, without object names, without the trail, walls only, none.
           The published test only removed the map from a model that had been trained with it
  labels   the same drives with the faulty labels of the first round
  dagger   continue a model with DAgger data, or for the same number of steps without it; also with all three wordings
  guard    the same models without the loop guard

Everything except the tested part is equal: offices, drives, number of steps, and the evaluation episodes. All training sets
are recorded while the expert drives, so map images and labels differ but the visited places do not. Steps are fixed in
advance: no model is selected, so nothing is tuned on the evaluation offices. Finished stages are skipped after a restart.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

MAPS = {"full": "", "no_labels": "--map-parts geometry trail", "no_trail": "--map-parts geometry labels", "geometry": "--map-parts geometry", "none": "--no-map"}
GROUPS = ("map", "labels", "dagger", "guard")
BC_STEPS, MORE_STEPS, N_BC, N_DAGGER, N_EVAL = 600, 240, 240, 200, 100
TASKS = "--tasks route route route route route object"
DATA = "/content/data"                                                   # images stay on the local disk; Drive is too slow for them
# Minutes on an L4, from results/colab/chain3.log and chain4.log
PER_STEP, PER_EVAL_STEP, MEAN_STEPS = 55 / 400, 9.6 / (45 * 137), 170
EVAL_MIN = N_EVAL * MEAN_STEPS * PER_EVAL_STEP


@dataclasses.dataclass(frozen=True)
class Stage:
    name: str
    commands: Tuple[str, ...]
    minutes: float
    done: str                                                            # this file exists when the stage has finished
    needs: Tuple[str, ...] = ()                                          # stages whose output is read
    adapter: Optional[str] = None                                        # model that must be served


def plan(groups: Sequence[str], seeds: Sequence[int], runs: str, version: int = 2, maps: Sequence[str] = tuple(MAPS), offset: int = 3000) -> List[Stage]:
    """All stages in order. A model that several groups need is trained once."""
    out: Dict[str, Stage] = {}
    office = f"python -m g1_office_vln_vla.rollout --office-version {version}"

    def record(name: str, options: str) -> str:
        cmds = [f"{office} --split train --seed-offset {off} --policy expert {TASKS} --episodes {N_BC} --workers 12 {extra} {options} "
                f"--record {DATA}/{name} --ep-offset {ep} --out {DATA}/{name}/log{ep}"
                for off, ep, extra in ((0, 0, ""), (1000, 100, "--perturb 0.2"))]
        out.setdefault(f"data_{name}", Stage(f"data_{name}", tuple(cmds), 10, f"{DATA}/{name}/done"))
        return f"data_{name}"

    def train(name: str, data: Sequence[str], steps: int, seed: int, init: Optional[str] = None) -> str:
        files = " ".join(f"'{DATA}/{d[5:]}/*.jsonl'" for d in data)
        start = f"--init {runs}/{init} --lr 5e-5" if init else "--lr 1e-4"
        cmd = f"python -m g1_office_vln_vla.vla_policy.train --no-4bit --seed {seed} {start} --max-steps {steps} --data {files} --out {runs}/{name}"
        out.setdefault(name, Stage(name, (cmd,), steps * PER_STEP, f"{runs}/{name}/train_info.json", tuple(data) + ((init,) if init else ())))
        return name

    def evaluate(model: str, options: str = "", tag: str = "full") -> None:
        name = f"eval_{model}_{tag}"
        cmd = (f"{office} --split test --seed-offset {offset} --per-scene 1 --episodes {N_EVAL} --policy vla --workers 16 --resume {options} --out {runs}/{name}")
        out.setdefault(name, Stage(name, (cmd,), EVAL_MIN, f"{runs}/{name}/metrics_mujoco_test_vla.json", (model,), model))

    for s in seeds:                                                      # seed by seed: stopping early leaves complete comparisons
        base = train(f"map_full_{s}", [record("full", "")], BC_STEPS, s)
        evaluate(base)
        if "map" in groups:
            for m in maps:
                if m != "full":
                    evaluate(train(f"map_{m}_{s}", [record(m, MAPS[m])], BC_STEPS, s), MAPS[m])
        if "labels" in groups:
            evaluate(train(f"oldlabels_{s}", [record("oldlabels", "--old-labels")], BC_STEPS, s))
        if "dagger" in groups:
            evaluate(train(f"more_{s}", ["data_full"], MORE_STEPS, s, base))
            d = f"data_dagger{s}"
            cmd = (f"{office} --split train --seed-offset {6000 + 1000 * s} --policy vla --beta 0.25 {TASKS} --episodes {N_DAGGER} --workers 12 "
                   f"--record {DATA}/dagger{s} --ep-offset 200 --out {DATA}/dagger{s}/log")
            out[d] = Stage(d, (cmd,), N_DAGGER * 150 * PER_EVAL_STEP, f"{DATA}/dagger{s}/done", (base,), base)
            model = train(f"dagger_{s}", ["data_full", d], MORE_STEPS, s, base)
            evaluate(model)
            for w in ("label_only", "lr_swapped"):
                evaluate(model, f"--wording {w}", w)
        if "guard" in groups:
            for model in [base] + ([f"dagger_{s}"] if "dagger" in groups else []):
                evaluate(model, "--no-loop-guard", "noguard")
    return list(out.values())


def pending(stages: Sequence[Stage]) -> List[Stage]:
    """Stages that still have to run. Training data is needed only by models that are not finished."""
    todo: Dict[str, Stage] = {}
    by = {s.name: s for s in stages}

    def want(name: str) -> None:
        s = by[name]
        if name not in todo and not Path(s.done).exists():
            for n in s.needs:
                want(n)
            todo[name] = s

    for s in stages:
        if not s.name.startswith("data_"):
            want(s.name)
    return list(todo.values())


def compare(a: np.ndarray, b: np.ndarray, rounds: int = 20_000) -> Tuple[float, float]:
    """(mean of a - b, p). Rows are seeds, columns offices. The office is the unit: its successes are averaged over the seeds,
    then the signs of the differences are flipped at random. The p-value says nothing about other training seeds."""
    d = a.mean(0) - b.mean(0)
    flips = np.random.default_rng(0).choice([-1, 1], (rounds, len(d))) @ d / len(d)
    return float(d.mean()), float((1 + (np.abs(flips) >= abs(d.mean()) - 1e-12).sum()) / (rounds + 1))


def report(runs: Path, seeds: Sequence[int]) -> str:
    """Success of every evaluated model per seed, and the comparisons that were planned."""
    sr: Dict[str, Dict[int, np.ndarray]] = {}
    for f in sorted(runs.glob("eval_*/metrics_mujoco_test_vla.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        model, tag = next((f.parent.name[5:-len(t) - 1], t) for t in ("full", "label_only", "lr_swapped", "noguard") if f.parent.name.endswith("_" + t))
        name, seed = model.rsplit("_", 1)
        if d["failed"] or int(seed) not in seeds:
            print("left out:", f.parent.name, "failed scenes:", len(d["failed"]))
            continue
        rows = sorted(d["episodes"], key=lambda r: r["scene"])
        sr.setdefault(f"{name} {tag}", {})[int(seed)] = np.array([r["sr"] for r in rows])
    lines = []
    for k, x in sr.items():
        each = " ".join(f"{s}:{100 * v.mean():.0f}%" for s, v in sorted(x.items()))
        lines.append(f"{k:28s} SR per seed: {each}   mean {100 * np.mean([v.mean() for v in x.values()]):.1f}%")
    pairs = [("map_full full", f"map_{m} full") for m in MAPS if m != "full"] + [
        ("map_full full", "oldlabels full"), ("dagger full", "more full"), ("more full", "map_full full"), ("map_full full", "map_full noguard"),
        ("dagger full", "dagger noguard"), ("dagger full", "dagger label_only"), ("dagger full", "dagger lr_swapped")]
    for a, b in pairs:
        both = sorted(set(sr.get(a, {})) & set(sr.get(b, {})))
        if both:
            diff, p = compare(np.stack([sr[a][s] for s in both]), np.stack([sr[b][s] for s in both]))
            each = " ".join(f"{100 * (sr[a][s].mean() - sr[b][s].mean()):+.0f}" for s in both)
            lines.append(f"{a} - {b}: {100 * diff:+.1f} points (per seed {each}), p = {p:.4f} without correction for the number of comparisons")
    return "\n".join(lines)


def run(stages: Sequence[Stage], runs: Path) -> None:
    from g1_office_vln_vla.vla_policy.client import RemotePolicy
    server, served = None, None

    def stop() -> None:
        nonlocal server, served
        if server:
            server.terminate()
            server.wait()
        server, served = None, None

    def serve(adapter: str) -> None:
        nonlocal server, served
        if served == adapter:
            return
        stop()
        server = subprocess.Popen([sys.executable, "-m", "g1_office_vln_vla.vla_policy.serve", "--no-4bit", "--adapter", str(runs / adapter)],
                                  stdout=(runs / "log_server.txt").open("w"), stderr=subprocess.STDOUT)
        end = time.time() + 900
        while True:
            try:
                RemotePolicy().status()
                break
            except OSError:
                if server.poll() is not None or time.time() > end:
                    sys.exit("the server does not start, see log_server.txt")
                time.sleep(2)
        served = adapter

    try:
        for s in stages:
            t = time.time()
            serve(s.adapter) if s.adapter else stop()                    # training needs the whole GPU memory
            with (runs / f"log_{s.name}.txt").open("w") as log:
                for c in s.commands:
                    if subprocess.run(["bash", "-c", c], stdout=log, stderr=subprocess.STDOUT).returncode:
                        sys.exit(f"stage {s.name} failed, see log_{s.name}.txt")
            if s.name.startswith("data_"):
                Path(s.done).touch()
            print(f"[{time.strftime('%H:%M')}] {s.name}: {(time.time() - t) / 60:.1f} min (planned {s.minutes:.0f})", flush=True)
    finally:
        stop()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    ap.add_argument("--maps", nargs="+", choices=list(MAPS), default=list(MAPS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--office-version", type=int, choices=[1, 2], default=2)
    ap.add_argument("--runs", default="/content/runs", help="on Drive, so that finished stages survive a disconnect")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    runs = Path(a.runs)
    if a.report:
        print(report(runs, a.seeds))
        return
    todo = pending(plan(a.groups, a.seeds, runs.as_posix(), a.office_version, a.maps))
    for s in todo:
        print(f"{s.minutes:6.0f} min  {s.name}")
    print(f"{sum(s.minutes for s in todo) / 60:6.1f} h    total, without installation")
    if not a.list:
        runs.mkdir(parents=True, exist_ok=True)
        run(todo, runs)
        print(report(runs, a.seeds))


if __name__ == "__main__":
    main()
