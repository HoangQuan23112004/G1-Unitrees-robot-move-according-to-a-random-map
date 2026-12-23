"""Controlled training experiments: what each part of the recipe is worth, with several training seeds. Runs on Colab.

    python -m g1_office_vln_vla.vla_policy.experiments --groups map dagger --list      # stages and time, runs nothing
    python -m g1_office_vln_vla.vla_policy.experiments --groups map dagger --runs $RUNS
    python -m g1_office_vln_vla.vla_policy.experiments --groups map dagger --runs $RUNS --report
    python -m g1_office_vln_vla.vla_policy.experiments --groups dagger --seeds 0 --quick --runs /content/quick     # every stage, tiny, on val

  map      one model per kind of map image: full, without object names, without the trail, walls only, none.
           The published test only removed the map from a model that had been trained with it
  labels   the same drives with the faulty labels of the first round
  dagger   continue a model with DAgger data, or for the same number of steps without it; also with all three wordings
  guard    the same models without the loop guard

Everything except the tested part is equal: offices, drives, number of steps, and the evaluation episodes. All training sets
are recorded while the expert drives, so map images and labels differ but the visited places do not. Finished stages are
skipped after a restart; images that a restart needs again are recorded again.

Fixed on 2026-12-23, before any of these models was trained or evaluated:
  * The first run is --groups dagger --seeds 0 with --baseline loraB. It is a trial: one training seed cannot show that a
    recipe is better, only that one model is.
  * If any number of these models goes into the paper, seeds 1 and 2 are run as well, whether seed 0 looks good or bad, and
    every seed is reported.
  * Steps, learning rates and amounts of data are not changed after a look at the test offices (4000-4099). Changes are chosen
    on val (900-999), and a changed recipe is then evaluated on test offices that nobody has used.
  * The comparisons are the ones in PAIRS. Their p-values are corrected together (Holm); the uncorrected value is printed too.
  * Two questions come first: does training on version 2 help (dagger - loraB), and is it due to DAgger (dagger - more)?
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
PAIRS = [("dagger full", "loraB full"), ("map_full full", "loraB full"), ("dagger full", "more full"), ("more full", "map_full full"),
         ("dagger full", "dagger label_only"), ("dagger full", "dagger lr_swapped"), ("map_full full", "map_full noguard"), ("dagger full", "dagger noguard"),
         ("map_full full", "oldlabels full")] + [("map_full full", f"map_{m} full") for m in MAPS if m != "full"]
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
    adapter: Optional[str] = None                                        # model that must be served: a name in the runs folder or a full path

    def finished(self) -> bool:
        """A model needs its weights, and an evaluation all of its scenes: Drive may have lost a file, a scene may have crashed."""
        f = Path(self.done)
        if not f.exists():
            return False
        if f.name == "train_info.json":
            return (f.parent / "adapter_model.safetensors").exists()
        return not f.name.startswith("metrics_") or not json.loads(f.read_text(encoding="utf-8"))["failed"]


def plan(groups: Sequence[str], seeds: Sequence[int], runs: str, version: int = 2, maps: Sequence[str] = tuple(MAPS), offset: int = 3000,
         baseline: Optional[str] = None, quick: bool = False) -> List[Stage]:
    """All stages in order. A model that several groups need is trained once.

    baseline: folder of the older LoRA (loraB), evaluated on the same offices. quick: the same stages with very little of everything
    and val offices instead of test, to find mistakes in the commands within minutes."""
    bc_steps, more_steps, n_bc, n_dagger, n_eval = (4, 2, 12, 12, 4) if quick else (BC_STEPS, MORE_STEPS, N_BC, N_DAGGER, N_EVAL)
    split, offset = ("val", 0) if quick else ("test", offset)
    out: Dict[str, Stage] = {}
    office = f"python -m g1_office_vln_vla.rollout --office-version {version}"

    def record(name: str, options: str) -> str:
        cmds = [f"{office} --split train --seed-offset {off} --policy expert {TASKS} --episodes {n_bc} --workers 12 {extra} {options} "
                f"--record {DATA}/{name} --ep-offset {ep} --out {DATA}/{name}/log{ep}"
                for off, ep, extra in ((0, 0, ""), (1000, 100, "--perturb 0.2"))]
        out.setdefault(f"data_{name}", Stage(f"data_{name}", tuple(cmds), 10 * n_bc / N_BC, f"{DATA}/{name}/done"))
        return f"data_{name}"

    def train(name: str, data: Sequence[str], steps: int, seed: int, init: Optional[str] = None) -> str:
        files = " ".join(f"'{DATA}/{d[5:]}/*.jsonl'" for d in data)
        start = f"--init {runs}/{init} --lr 5e-5" if init else "--lr 1e-4"
        cmd = f"python -m g1_office_vln_vla.vla_policy.train --no-4bit --seed {seed} {start} --max-steps {steps} --data {files} --out {runs}/{name}"
        out.setdefault(name, Stage(name, (cmd,), steps * PER_STEP, f"{runs}/{name}/train_info.json", tuple(data) + ((init,) if init else ())))
        return name

    def evaluate(model: str, options: str = "", tag: str = "full", adapter: Optional[str] = None) -> None:
        name = f"eval_{model}_{tag}"
        cmd = (f"{office} --split {split} --seed-offset {offset} --per-scene 1 --episodes {n_eval} --policy vla --workers 16 --resume {options} --out {runs}/{name}")
        out.setdefault(name, Stage(name, (cmd,), EVAL_MIN * n_eval / N_EVAL, f"{runs}/{name}/metrics_mujoco_{split}_vla.json",
                                    () if adapter else (model,), adapter or model))

    if baseline:                                                         # first: also shows that everything works before hours of training
        evaluate("loraB", adapter=baseline)
    for s in seeds:                                                      # seed by seed: stopping early leaves complete comparisons
        base = train(f"map_full_{s}", [record("full", "")], bc_steps, s)
        evaluate(base)
        if "map" in groups:
            for m in maps:
                if m != "full":
                    evaluate(train(f"map_{m}_{s}", [record(m, MAPS[m])], bc_steps, s), MAPS[m])
        if "labels" in groups:
            evaluate(train(f"oldlabels_{s}", [record("oldlabels", "--old-labels")], bc_steps, s))
        if "dagger" in groups:
            evaluate(train(f"more_{s}", ["data_full"], more_steps, s, base))
            d = f"data_dagger{s}"
            cmd = (f"{office} --split train --seed-offset {6000 + 1000 * s} --policy vla --beta 0.25 {TASKS} --episodes {n_dagger} --workers 12 "
                   f"--record {DATA}/dagger{s} --ep-offset 200 --out {DATA}/dagger{s}/log")
            out[d] = Stage(d, (cmd,), n_dagger * 150 * PER_EVAL_STEP, f"{DATA}/dagger{s}/done", (base,), base)
            model = train(f"dagger_{s}", ["data_full", d], more_steps, s, base)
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
        if name not in todo and not s.finished():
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


def holm(p: Sequence[float]) -> List[float]:
    """p-values corrected for the number of comparisons (Holm)."""
    out, high = [0.0] * len(p), 0.0
    for k, i in enumerate(sorted(range(len(p)), key=lambda i: p[i])):
        high = max(high, min(1.0, (len(p) - k) * p[i]))
        out[i] = high
    return out


def report(runs: Path, seeds: Sequence[int]) -> str:
    """Success of every evaluated model per seed, and the comparisons that were planned."""
    sr: Dict[str, Dict[int, np.ndarray]] = {}
    for f in sorted(runs.glob("eval_*/metrics_mujoco_*_vla.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        model, tag = next((f.parent.name[5:-len(t) - 1], t) for t in ("full", "label_only", "lr_swapped", "noguard") if f.parent.name.endswith("_" + t))
        name, seed = (model, None) if model == "loraB" else model.rsplit("_", 1)
        if d["failed"] or seed and int(seed) not in seeds:
            print("left out:", f.parent.name, "failed scenes:", len(d["failed"]))
            continue
        rows = sorted(d["episodes"], key=lambda r: r["scene"])
        for s in seeds if seed is None else [int(seed)]:                  # loraB is one model: the same row next to every seed
            sr.setdefault(f"{name} {tag}", {})[s] = np.array([r["sr"] for r in rows])
    lines = []
    for k, x in sr.items():
        if k == "loraB full":                                            # one model without a seed of this plan
            lines.append(f"{k:28s} SR {100 * x[seeds[0]].mean():.0f}%")
            continue
        each = " ".join(f"{s}:{100 * v.mean():.0f}%" for s, v in sorted(x.items()))
        lines.append(f"{k:28s} SR per seed: {each}   mean {100 * np.mean([v.mean() for v in x.values()]):.1f}%")
    found = []
    for a, b in PAIRS:
        both = sorted(set(sr.get(a, {})) & set(sr.get(b, {})))
        if both:
            each = " ".join(f"{100 * (sr[a][s].mean() - sr[b][s].mean()):+.0f}" for s in both)
            found.append((f"{a} - {b}", each, *compare(np.stack([sr[a][s] for s in both]), np.stack([sr[b][s] for s in both]))))
    for (name, each, diff, p), q in zip(found, holm([f[3] for f in found])):
        lines.append(f"{name}: {100 * diff:+.1f} points (per seed {each}), p = {p:.4f} uncorrected, {q:.4f} after Holm for {len(found)} comparisons")
    if found:
        lines.append(f"The office is the unit of these tests; they say nothing about training seeds that were not run ({len(seeds)} here).")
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

    def execute(s: Stage) -> bool:
        with (runs / f"log_{s.name}.txt").open("a") as log:
            return all(subprocess.run(["bash", "-c", c], stdout=log, stderr=subprocess.STDOUT).returncode == 0 for c in s.commands)

    broken = []
    try:
        for s in stages:
            t = time.time()
            serve(s.adapter) if s.adapter else stop()                    # training needs the whole GPU memory
            if not execute(s) and not execute(s):                        # once more: an evaluation then repeats only its crashed scenes
                if not s.name.startswith("eval_"):
                    sys.exit(f"stage {s.name} failed twice, see log_{s.name}.txt")
                broken.append(s.name)                                    # no later stage reads an evaluation: do not waste the night
                print(f"[{time.strftime('%H:%M')}] {s.name} FAILED twice, see its log; going on", flush=True)
                continue
            if s.name.startswith("data_"):
                Path(s.done).touch()
            print(f"[{time.strftime('%H:%M')}] {s.name}: {(time.time() - t) / 60:.1f} min (planned {s.minutes:.0f})", flush=True)
    finally:
        stop()
    if broken:
        sys.exit("start the same command again to repeat: " + ", ".join(broken))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    ap.add_argument("--maps", nargs="+", choices=list(MAPS), default=list(MAPS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--office-version", type=int, choices=[1, 2], default=2)
    ap.add_argument("--runs", default="/content/runs", help="on Drive, so that finished stages survive a disconnect")
    ap.add_argument("--baseline", help="folder of loraB, to evaluate it on the same offices")
    ap.add_argument("--quick", action="store_true", help="a tiny run of every stage on val offices; its numbers mean nothing")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    runs = Path(a.runs)
    if a.quick:
        global DATA
        DATA = "/content/data_quick"
    if a.report:
        print(report(runs, a.seeds))
        return
    todo = pending(plan(a.groups, a.seeds, runs.as_posix(), a.office_version, a.maps, baseline=a.baseline, quick=a.quick))
    for s in todo:
        print(f"{s.minutes:6.0f} min  {s.name}")
    print(f"{sum(s.minutes for s in todo) / 60:6.1f} h    total, without installation")
    if not a.list:
        runs.mkdir(parents=True, exist_ok=True)
        run(todo, runs)
        print(report(runs, a.seeds))


if __name__ == "__main__":
    main()
