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
  continue (alone, needs --baseline) continue loraB on version 2 offices or on version 1 offices, everything else equal
  forget   (alone) loraB and the models named with --models on version 1 offices: did they lose what loraB could do?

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

"continue", fixed on 2026-12-24 before any of its models was trained (docs/colab_goi3.md):
  * Both branches repeat the last round of loraB: 240 steps, learning rate 5e-5, 480 expert drives and 200 DAgger drives of loraB.
    They use the same office seeds and equally many samples of each kind. Nothing is chosen, so val (900-929) only finds technical faults.
  * Main comparison: from_v2 - from_v1, on version 2 offices 5000-5199 that nobody has used. Each model is evaluated there once.
    from_v2 - loraB and from_v1 - loraB are secondary. Holm for these three.
  * loraB is only called replaced after "forget" (version 1 offices 5200-5299) and Habitat have been measured as well.
  * If any number goes into the paper, seeds 1 and 2 are run and every seed is reported.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

MAPS = {"full": "", "no_labels": "--map-parts geometry trail", "no_trail": "--map-parts geometry labels", "geometry": "--map-parts geometry", "none": "--no-map"}
GROUPS = ("map", "labels", "dagger", "guard")
ALONE = ("continue", "forget")                                            # plans of their own, in a folder of their own
BC_STEPS, MORE_STEPS, N_BC, N_DAGGER, N_EVAL = 600, 240, 240, 200, 100
TASKS = "--tasks route route route route route object"
PAIRS = [("dagger full", "loraB full"), ("map_full full", "loraB full"), ("dagger full", "more full"), ("more full", "map_full full"),
         ("dagger full", "dagger label_only"), ("dagger full", "dagger lr_swapped"), ("map_full full", "map_full noguard"), ("dagger full", "dagger noguard"),
         ("map_full full", "oldlabels full")] + [("map_full full", f"map_{m} full") for m in MAPS if m != "full"]
PAIRS += [("from_v2 full", "from_v1 full"), ("from_v2 full", "loraB full"), ("from_v1 full", "loraB full")]
SEPARATE = [("from_v2 old_offices", "loraB old_offices"), ("from_v1 old_offices", "loraB old_offices")]      # another question, not in the Holm family
TAGS = ("full", "label_only", "lr_swapped", "noguard", "old_offices")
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


def plan_continue(seeds: Sequence[int], runs: str, baseline: str, quick: bool = False) -> List[Stage]:
    """Two models per seed that differ only in the version of the offices they continue on."""
    steps, n_bc, n_dagger, n_val, n_test = (12, 12, 12, 4, 4) if quick else (MORE_STEPS, N_BC, N_DAGGER, 30, 200)
    split, offset = ("val", 30) if quick else ("test", 4000)              # test office 5000 is number 4000 of the test split
    per_drive = 100 * PER_EVAL_STEP                                       # loraB needs about 90-125 steps per drive
    out: List[Stage] = []

    def evaluate(model: str, adapter: str, needs: Tuple[str, ...], tag: str, split: str, offset: int, n: int) -> str:
        name = f"eval_{model}_{tag}"
        cmd = (f"python -m g1_office_vln_vla.rollout --office-version 2 --split {split} --seed-offset {offset} --per-scene 1 --episodes {n} "
               f"--policy vla --workers 16 --resume --out {runs}/{name}")
        out.append(Stage(name, (cmd,), n * per_drive, f"{runs}/{name}/metrics_mujoco_{split}_vla.json", needs, adapter))
        return name

    evaluate("loraB", baseline, (), "full", split, offset, n_test)
    for v in (2, 1):
        cmds = tuple(f"python -m g1_office_vln_vla.rollout --office-version {v} --split train --seed-offset {off} --policy expert {TASKS} --episodes {n_bc} "
                     f"--workers 12 {extra} --record {DATA}/v{v} --ep-offset {ep} --out {DATA}/v{v}/log{ep}"
                     for off, ep, extra in ((20_000, 0, ""), (21_000, 100, "--perturb 0.2")))
        out.append(Stage(f"data_v{v}", cmds, 5.3 * n_bc / N_BC, f"{DATA}/v{v}/done"))
    for s in seeds:
        for v in (2, 1):
            cmd = (f"python -m g1_office_vln_vla.rollout --office-version {v} --split train --seed-offset {26_000 + 1000 * s} --policy vla --beta 0.25 {TASKS} "
                   f"--episodes {n_dagger} --workers 12 --record {DATA}/v{v}_dagger{s} --ep-offset 200 --out {DATA}/v{v}_dagger{s}/log")
            out.append(Stage(f"data_v{v}_dagger{s}", (cmd,), n_dagger * 1.2 * per_drive, f"{DATA}/v{v}_dagger{s}/done", (), baseline))
        for v in (2, 1):
            sets = lambda w: " ".join(f"'{DATA}/{d}/*.jsonl'" for d in (f"v{w}", f"v{w}_dagger{s}"))
            cmd = (f"python -m g1_office_vln_vla.vla_policy.train --no-4bit --seed {s} --init {baseline} --lr 5e-5 --max-steps {steps} "
                   f"--data {sets(v)} --match {sets(3 - v)} --out {runs}/from_v{v}_{s}")
            out.append(Stage(f"from_v{v}_{s}", (cmd,), steps * 0.112, f"{runs}/from_v{v}_{s}/train_info.json",
                             ("data_v2", "data_v1", f"data_v2_dagger{s}", f"data_v1_dagger{s}")))
        checked = [evaluate(f"from_v{v}_{s}", f"from_v{v}_{s}", (f"from_v{v}_{s}",), "val", "val", 0, n_val) for v in (2, 1)]
        files = " ".join(f"{runs}/{c}/metrics_mujoco_val_vla.json" for c in checked)
        infos = " ".join(f"{runs}/from_v{v}_{s}/train_info.json" for v in (2, 1))
        done = f"{runs}/check_{s}.txt"
        cmd = f"python -m g1_office_vln_vla.vla_policy.experiments --check {files} --same-samples {infos} > {done}.tmp && mv {done}.tmp {done}"
        out.append(Stage(f"check_{s}", (cmd,), 0, done, tuple(checked)))
        for v in (2, 1):
            evaluate(f"from_v{v}_{s}", f"from_v{v}_{s}", (f"from_v{v}_{s}", f"check_{s}"), "full", split, offset, n_test)
    return out


def plan_forget(models: Sequence[str], runs: str, baseline: str, quick: bool = False) -> List[Stage]:
    """The chosen models and loraB on version 1 offices 5200-5299."""
    split, offset, n = ("val", 40, 4) if quick else ("test", 4200, 100)
    out = []
    for model, adapter in [("loraB", baseline)] + [(m, m) for m in models]:
        name = f"eval_{model}_old_offices"
        cmd = (f"python -m g1_office_vln_vla.rollout --office-version 1 --split {split} --seed-offset {offset} --per-scene 1 --episodes {n} "
               f"--policy vla --workers 16 --resume --out {runs}/{name}")
        out.append(Stage(name, (cmd,), n * 100 * PER_EVAL_STEP, f"{runs}/{name}/metrics_mujoco_{split}_vla.json", (), adapter))
    return out


def technical_faults(metrics: Dict) -> List[str]:
    """What must be wrong with the software, not with the driving. A low success rate is no reason to stop."""
    rows = metrics["episodes"]
    calls = sum(len(r.get("decisions", ())) for r in rows)
    out = []
    if metrics["failed"]:
        out.append(f"{len(metrics['failed'])} scenes crashed")
    if not calls:
        out.append("no decisions were logged")
    elif sum(r["invalid_actions"] for r in rows) > 0.05 * calls:
        out.append("more than 5% of the answers are not an action")
    if not rows or np.median([r["path_m"] for r in rows]) < 1.0:
        out.append("half of the robots walked less than 1 m")
    return out


def unequal_samples(a: Dict, b: Dict) -> List[str]:
    """Were two models trained on equally many samples of each part? Not if Colab disconnected between the two trainings: the
    DAgger data is then collected again and can come out with another size."""
    used = [[p["used"] for p in info["parts"]] for info in (a, b)]
    return [] if used[0] == used[1] else [f"the two models were trained on {used[0]} and {used[1]} samples per part. Train again on the data that is on this machine: "
                                          "move away the folder of the model trained first (if the data is gone, of both) and its eval_..._val folder, then start again"]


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
        if f.parent.name.endswith("_val"):                               # only looked at for technical faults
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        model, tag = next((f.parent.name[5:-len(t) - 1], t) for t in TAGS if f.parent.name.endswith("_" + t))
        name, seed = (model, None) if model == "loraB" else model.rsplit("_", 1)
        if d["failed"] or seed and int(seed) not in seeds:
            print("left out:", f.parent.name, "failed scenes:", len(d["failed"]))
            continue
        rows = sorted(d["episodes"], key=lambda r: r["scene"])
        for s in seeds if seed is None else [int(seed)]:                  # loraB is one model: the same row next to every seed
            sr.setdefault(f"{name} {tag}", {})[s] = np.array([r["sr"] for r in rows])
    lines = []
    for k, x in sr.items():
        if k.startswith("loraB "):                                       # one model without a seed of this plan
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
    for a, b in SEPARATE:
        both = sorted(set(sr.get(a, {})) & set(sr.get(b, {})))
        if both:
            diff, p = compare(np.stack([sr[a][s] for s in both]), np.stack([sr[b][s] for s in both]))
            lines.append(f"{a} - {b}: {100 * diff:+.1f} points, p = {p:.4f} (question of its own, not corrected)")
    if found:
        lines.append(f"The office is the unit of these tests; they say nothing about training seeds that were not run ({len(seeds)} here).")
    return "\n".join(lines)


def projected_minutes(stages: Sequence[Stage], times: Dict[str, float], todo: Sequence[str]) -> float:
    """Time of a whole plan: measured for finished stages; the others are planned times, scaled by how wrong the plan was for that kind."""
    kind = lambda s: "drive" if s.adapter else "train" if s.done.endswith("train_info.json") else "other"
    ratio = {}
    for k in ("drive", "train", "other"):
        done = [s for s in stages if s.name in times and kind(s) == k and s.minutes]
        ratio[k] = sum(times[s.name] for s in done) / sum(s.minutes for s in done) if done else 1.0
    return sum(times.get(s.name, 0.0) for s in stages) + sum(s.minutes * ratio[kind(s)] for s in stages if s.name in todo)


def minutes_per_training_step(log: str) -> Optional[float]:
    """From the log of a short training run. The first step is left out, because it includes the warm-up of the GPU."""
    seen = [(int(k), float(m)) for k, m in re.findall(r"step (\d+)/\d+ .*?([\d.]+) min,", log)]
    return (seen[-1][1] - seen[0][1]) / (seen[-1][0] - seen[0][0]) if len(seen) > 1 and seen[-1][0] > seen[0][0] else None


def hours_from_quick_run(full: Sequence[Stage], quick_runs: Path) -> float:
    """Hours of the real plan with the training speed of the quick run. The quick drives are too short to measure anything;
    a slow simulator is noticed by the limit inside run(), after the first evaluation."""
    speed = [m for f in sorted(quick_runs.glob("log_*.txt")) for m in [minutes_per_training_step(f.read_text(errors="replace"))] if m]
    train = [s for s in full if s.done.endswith("train_info.json")]
    factor = max(speed) / 0.112 if speed else 1.0
    return (sum(s.minutes for s in full) + (factor - 1.0) * sum(s.minutes for s in train)) / 60


def run(stages: Sequence[Stage], runs: Path, whole: Sequence[Stage] = (), max_hours: float = 0) -> None:
    """whole: the plan including finished stages. With max_hours the run stops as soon as the measured speed says it will take longer."""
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

    broken, clock = [], runs / "times.json"                              # minutes per stage, kept over restarts
    times = json.loads(clock.read_text()) if clock.exists() else {}
    try:
        for s in stages:
            left = [x.name for x in stages[stages.index(s):]]
            hours = projected_minutes(whole or stages, times, left) / 60
            if max_hours and hours > max_hours:
                sys.exit(f"stopped before {s.name}, FAILED to stay in the time: at the measured speed everything takes {hours:.1f} h, "
                         f"more than {max_hours:g} h. Ask before going on.")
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
            times[s.name] = times.get(s.name, 0.0) + (time.time() - t) / 60
            clock.write_text(json.dumps(times, indent=1))
            print(f"[{time.strftime('%H:%M')}] {s.name}: {(time.time() - t) / 60:.1f} min (planned {s.minutes:.0f})", flush=True)
    finally:
        stop()
    if broken:
        sys.exit("start the same command again to repeat: " + ", ".join(broken))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", nargs="+", choices=GROUPS + ALONE, default=list(GROUPS))
    ap.add_argument("--maps", nargs="+", choices=list(MAPS), default=list(MAPS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--office-version", type=int, choices=[1, 2], default=2)
    ap.add_argument("--runs", default="/content/runs", help="on Drive, so that finished stages survive a disconnect")
    ap.add_argument("--baseline", help="folder of loraB, to evaluate it on the same offices")
    ap.add_argument("--models", nargs="+", default=[], help="with --groups forget: finished models in the runs folder, such as from_v2_0")
    ap.add_argument("--max-hours", type=float, default=0, help="stop when the measured speed says that the whole plan takes longer (0: no limit)")
    ap.add_argument("--check", nargs="+", metavar="METRICS", help="exit with an error if these results show a technical fault")
    ap.add_argument("--same-samples", nargs=2, default=[], metavar="TRAIN_INFO", help="with --check: exit with an error if two models were trained on unequal numbers of samples")
    ap.add_argument("--quick", action="store_true", help="a tiny run of every stage on val offices; its numbers mean nothing")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    runs = Path(a.runs)
    if a.check:
        load = lambda f: json.loads(Path(f).read_text(encoding="utf-8"))
        bad = [f"{f}: {x}" for f in a.check for x in technical_faults(load(f))]
        if a.same_samples:
            bad += unequal_samples(*map(load, a.same_samples))
        sys.exit("\n".join(bad) if bad else print("no technical fault"))
    if set(a.groups) & set(ALONE) and (len(a.groups) > 1 or not a.baseline):
        ap.error(f"{' and '.join(ALONE)} run alone and need --baseline")
    if a.quick:
        global DATA
        DATA = "/content/data_quick"
    if a.report:
        print(report(runs, a.seeds))
        return
    if a.groups == ["continue"]:
        whole = plan_continue(a.seeds, runs.as_posix(), a.baseline, a.quick)
    elif a.groups == ["forget"]:
        whole = plan_forget(a.models, runs.as_posix(), a.baseline, a.quick)
    else:
        whole = plan(a.groups, a.seeds, runs.as_posix(), a.office_version, a.maps, baseline=a.baseline, quick=a.quick)
    todo = pending(whole)
    for s in todo:
        print(f"{s.minutes:6.0f} min  {s.name}")
    print(f"{sum(s.minutes for s in todo) / 60:6.1f} h    total, without installation")
    if not a.list:
        runs.mkdir(parents=True, exist_ok=True)
        run(todo, runs, whole, 0 if a.quick else a.max_hours)
        if a.quick and a.max_hours and a.groups == ["continue"]:
            hours = hours_from_quick_run(plan_continue(a.seeds, runs.as_posix(), a.baseline), runs)
            print(f"at the training speed of this quick run the real run takes {hours:.1f} h")
            if hours > a.max_hours:
                sys.exit(f"that is more than {a.max_hours:g} h: ask before going on")
        print(report(runs, a.seeds))


if __name__ == "__main__":
    main()
