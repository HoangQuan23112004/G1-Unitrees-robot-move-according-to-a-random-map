"""The plan of the training experiments. Training itself needs a GPU and is not tested here."""

from __future__ import annotations

import json
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from g1_office_vln_vla import rollout
from g1_office_vln_vla.vla_policy import experiments as ex
from g1_office_vln_vla.vla_policy.pixel_goal import decision_to_label
from g1_office_vln_vla.vla_policy.samples import read_matched
from g1_office_vln_vla.vln_planner.modular import Decision

STAGES = ex.plan(ex.GROUPS, [0, 1, 2], "/runs", baseline="/content/lora")
BY = {s.name: s for s in STAGES}


def options(command: str):
    """Parsed options of a roll-out command."""
    words = shlex.split(command)
    return rollout.parser().parse_args(words[3:]) if words[2].endswith(".rollout") else None


def test_every_stage_reads_only_what_was_made_before():
    seen = set()
    for s in STAGES:
        assert set(s.needs) <= seen and s.name not in seen, s.name
        assert s.adapter is None or s.adapter in s.needs or s.name == "eval_loraB_full" and s.adapter == "/content/lora"
        seen.add(s.name)


def test_commands_have_known_options_and_respect_the_splits():
    source = Path(ex.__file__).with_name("train.py").read_text(encoding="utf-8")
    known = set(re.findall(r'add_argument\("(--[\w-]+)"', source))
    for s in STAGES:
        for c in s.commands:
            a = options(c)
            if a is None:
                assert set(re.findall(r"(?<= )--[\w-]+", c)) <= known, c
                continue
            offices = rollout.office_seeds(a.split, a.seed_offset, -(-a.episodes // a.per_scene))
            assert a.split == ("test" if s.name.startswith("eval_") else "train") and (a.split == "train" or offices[0] == 4000)


def test_a_model_drives_with_the_map_it_was_trained_on():
    for m in ex.MAPS:
        look = [(a.no_map, a.map_parts) for c in (*BY[f"data_{m}"].commands, *BY[f"eval_map_{m}_0_full"].commands) for a in [options(c)]]
        assert all(v == look[0] for v in look), m


def test_only_the_tested_part_differs():
    """Data sets: same offices and drives. Models: same steps and seed. DAgger and its control: same start and steps."""
    drives = [[(a.seed_offset, a.episodes, a.perturb, a.policy, a.ep_offset, a.tasks) for c in BY[f"data_{d}"].commands for a in [options(c)]] for d in (*ex.MAPS, "oldlabels")]
    assert all(d == drives[0] for d in drives)
    bare = lambda n: re.sub(r"--data .*|--out \S+", "", BY[n].commands[0]).split()
    assert bare("map_full_1") == bare("map_none_1") == bare("oldlabels_1") != bare("map_full_2") and bare("more_1") == bare("dagger_1")


def test_finished_models_do_not_need_their_data_again(tmp_path, monkeypatch):
    monkeypatch.setattr(ex, "DATA", str(tmp_path / "data"))
    stages = ex.plan(["map"], [0], tmp_path.as_posix(), maps=["full", "none"])
    assert [s.name for s in ex.pending(stages)] == ["data_full", "map_full_0", "eval_map_full_0_full", "data_none", "map_none_0", "eval_map_none_0_full"]
    (tmp_path / "map_full_0").mkdir()
    (tmp_path / "map_full_0" / "train_info.json").write_text("{}")
    assert ex.pending(stages)[1].name == "map_full_0"                     # the weights did not reach Drive
    (tmp_path / "map_full_0" / "adapter_model.safetensors").write_text("x")
    assert [s.name for s in ex.pending(stages)][:2] == ["eval_map_full_0_full", "data_none"]


def test_restart_after_the_machine_was_deleted(tmp_path, monkeypatch):
    """Models and results are on Drive, images are gone. DAgger images are recorded again with the same finished model."""
    monkeypatch.setattr(ex, "DATA", str(tmp_path / "data"))
    runs = tmp_path / "runs"
    stages = ex.plan(["dagger"], [0], runs.as_posix(), baseline="/content/lora")
    names = lambda: [s.name for s in ex.pending(stages)]
    assert names() == [s.name for s in stages] and len(stages) == 11

    def finish(name, failed=()):
        f = Path(next(s.done for s in stages if s.name == name))
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(dict(failed=list(failed))))
        if f.name == "train_info.json":
            (f.parent / "adapter_model.safetensors").write_text("x")

    for s in stages[:8]:
        finish(s.name)
    assert names() == ["eval_dagger_0_full", "eval_dagger_0_label_only", "eval_dagger_0_lr_swapped"]
    (runs / "dagger_0" / "train_info.json").unlink()                      # stopped in the middle of the last training
    for d in ("full", "dagger0"):
        (tmp_path / "data" / d / "done").unlink()                         # and the machine is a new one
    again = ex.pending(stages)
    assert [s.name for s in again][:3] == ["data_full", "data_dagger0", "dagger_0"] and again[1].adapter == "map_full_0"
    finish("eval_loraB_full", [dict(scene=4000)])                         # a crashed scene: the evaluation is not finished
    assert names()[0] == "eval_loraB_full"


def test_quick_run_has_the_same_stages_and_never_touches_test_offices():
    quick = ex.plan(["dagger"], [0], "/quick", baseline="/content/lora", quick=True)
    assert [s.name for s in quick] == [s.name for s in ex.plan(["dagger"], [0], "/runs", baseline="/content/lora")]
    seen = [a for s in quick for c in s.commands for a in [options(c)] if a]
    assert {a.split for a in seen} == {"train", "val"} and max(a.episodes for a in seen) == 12


@pytest.mark.skipif(shutil.which("bash") is None or sys.platform == "win32", reason="stages run in the bash of Colab")
def test_a_broken_evaluation_is_repeated_and_does_not_stop_the_rest(tmp_path):
    count = f"echo x >> {tmp_path.as_posix()}/count; false"
    stages = [ex.Stage("eval_a", (count,), 1, "a"), ex.Stage("eval_b", (f"touch {tmp_path.as_posix()}/b",), 1, "b")]
    with pytest.raises(SystemExit, match="eval_a"):
        ex.run(stages, tmp_path)
    assert (tmp_path / "b").exists() and (tmp_path / "count").read_text().split() == ["x", "x"]
    with pytest.raises(SystemExit, match="failed twice"):
        ex.run([ex.Stage("data_a", ("false",), 1, "a"), stages[1]], tmp_path)


def test_report_pairs_offices(tmp_path):
    rng = np.random.default_rng(0)
    for model, p in (("dagger", 0.9), ("more", 0.4), ("loraB", 0.4)):
        for s in range(3) if model != "loraB" else [None]:
            d = tmp_path / (f"eval_{model}_{s}_full" if s is not None else "eval_loraB_full")
            d.mkdir()
            rows = [dict(scene=f"office2_{k}", sr=float(rng.random() < p)) for k in rng.permutation(60)]
            (d / "metrics_mujoco_test_vla.json").write_text(json.dumps(dict(failed=[], episodes=rows)))
    text = ex.report(tmp_path, [0, 1, 2])
    for other in ("more", "loraB"):
        p, q = map(float, re.search(rf"dagger full - {other} full: \+\d+\.\d points .* p = ([\d.]+) uncorrected, ([\d.]+) after Holm for 2 ", text).groups())
        assert p < 0.001 and p <= q <= 2 * p + 1e-4
    assert text.count("loraB full  ") == 1 and np.allclose(ex.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    same = np.ones((3, 20))
    assert ex.compare(same, same) == (0.0, 1.0)


@pytest.mark.parametrize("ahead, old, new", [(0.6, "TURN_", "GOAL("), (3.0, "GOAL(", "GOAL(")])
def test_old_labels_turn_when_the_goal_is_below_the_image(ahead, old, new):
    from g1_office_vln_vla.tests.helpers import CAM, box_depth
    d, depth = Decision("GOAL", (ahead, 0.0), path=[(0, 0), (ahead, 0.0)]), box_depth((0, 0, 0), [])
    assert decision_to_label(d, (0, 0, 0), depth, CAM, old=True).startswith(old) and decision_to_label(d, (0, 0, 0), depth, CAM).startswith(new)

# ---- continuing loraB on version 2 or on version 1 offices ---------------------------------------------------------------------------
CONT = ex.plan_continue([0, 1, 2], "/runs", "/content/lora")
CB = {s.name: s for s in CONT}


def test_continue_reads_only_what_was_made_before():
    seen = set()
    for s in CONT:
        assert set(s.needs) <= seen and s.name not in seen, s.name
        assert s.adapter in (None, "/content/lora", *s.needs)
        assert not s.name.endswith("_full") or s.name == "eval_loraB_full" or any(n.startswith("check_") for n in s.needs), "test before the check on val"
        seen.add(s.name)


def test_the_two_branches_differ_only_in_the_office_version():
    for s in (0, 1, 2):
        for name in ("data_v{}", f"data_v{{}}_dagger{s}"):
            two = [[vars(options(c)) for c in CB[name.format(v)].commands] for v in (2, 1)]
            for a, b in zip(*two):
                differ = {k for k in a if a[k] != b[k]}
                assert differ == {"office_version", "record", "out"} and (a["office_version"], b["office_version"]) == (2, 1)
            assert CB[name.format(1)].adapter == CB[name.format(2)].adapter
        new, old = (CB[f"from_v{v}_{s}"].commands[0] for v in (2, 1))
        swap = lambda c: re.sub(r"v([12])(?=[/_])", lambda m: f"v{3 - int(m[1])}", c)
        assert swap(new) == old != new and f"--seed {s} " in new and "--max-steps 240 " in new and "--lr 5e-5" in new and "--init /content/lora " in new
        data, match = (re.findall(r"'([^']+)'", part) for part in new.split("--data ")[1].split("--match "))
        assert match == [swap(d) for d in data] and len(data) == 2


def _offices(stages):
    out = {}
    for s in stages:
        for a in (options(c) for c in s.commands if ".rollout" in c):
            out.setdefault(a.split, set()).update(rollout.office_seeds(a.split, a.seed_offset, -(-a.episodes // a.per_scene)))
    return out


def test_continue_uses_offices_that_nobody_has_used():
    """Used before: training 10000-10099, 10200-10379 and 16000-16049 (loraB), 10000-10079, 11000-11079 and 16000-18066 (package two);
    test 1000-1044, 2000-2099, 3000-3099 and 4000-4099."""
    new, old = _offices(CONT), _offices(STAGES)
    assert new["train"] == {*range(30_000, 30_080), *range(31_000, 31_080), *(36_000 + 1000 * s + i for s in range(3) for i in range(67))}
    assert not new["train"] & old["train"] and min(new["train"]) > 19_000
    assert new["test"] == set(range(5000, 5200)) and new["val"] == set(range(900, 930))
    forget = _offices(ex.plan_forget(["from_v2_0"], "/runs", "/content/lora"))
    assert forget == {"test": set(range(5200, 5300))}
    assert {options(s.commands[0]).office_version for s in ex.plan_forget(["from_v2_0"], "/runs", "/content/lora")} == {1}
    results = Path(ex.__file__).parents[1] / "results"
    measured = {int(x) for f in results.rglob("*.json") if "from_loraB" not in f.parts for x in re.findall(r'"scene": "office2?_(\d+)"', f.read_text(encoding="utf-8"))}
    assert not measured & {*new["test"], *forget["test"]}                  # results/from_loraB holds the results of this experiment itself


def test_quick_continue_has_the_same_stages_and_uses_val_only():
    for full, quick in ((ex.plan_continue([0], "/r", "/l"), ex.plan_continue([0], "/r", "/l", True)), (ex.plan_forget(["m"], "/r", "/l"), ex.plan_forget(["m"], "/r", "/l", True))):
        assert [s.name for s in full] == [s.name for s in quick] and "test" not in _offices(quick)


def test_both_branches_choose_from_equally_many_samples(tmp_path):
    for name, n in (("v2", 50), ("v1", 30), ("v2_dagger0", 12), ("v1_dagger0", 20)):
        (tmp_path / name).mkdir()
        for k in range(2):
            (tmp_path / name / f"{k}.jsonl").write_text("".join(json.dumps(dict(name=name, i=2 * i + k)) + "\n" for i in range(n // 2)))
    sets = lambda v: [str(tmp_path / d / "*.jsonl") for d in (f"v{v}", f"v{v}_dagger0")]
    (a, pa), (b, pb) = read_matched(sets(2), sets(1)), read_matched(sets(1), sets(2))
    kinds = lambda x: ["dagger" in s["name"] for s in x]
    assert kinds(a) == kinds(b) == [False] * 30 + [True] * 12                # so the same random numbers pick the same positions
    assert [(p["found"], p["used"]) for p in pa] == [(50, 30), (12, 12)] and [(p["found"], p["used"]) for p in pb] == [(30, 30), (20, 12)]
    assert a == read_matched(sets(2), sets(1))[0] and len({s["i"] for s in a[:30]}) == 30
    with pytest.raises(ValueError, match="no samples"):
        read_matched([sets(2)[0]], [str(tmp_path / "missing" / "*.jsonl")])
    with pytest.raises(ValueError, match="one data set for each"):
        read_matched(sets(2), sets(1)[:1])


def test_continue_goes_on_after_the_machine_was_deleted(tmp_path, monkeypatch):
    monkeypatch.setattr(ex, "DATA", str(tmp_path / "data"))
    stages = ex.plan_continue([0], (tmp_path / "runs").as_posix(), "/content/lora")
    names = lambda: [s.name for s in ex.pending(stages)]
    assert names() == [s.name for s in stages] and len(stages) == 12
    for s in stages[:6]:                                                 # everything up to the first of the two models
        f = Path(s.done)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text('{"failed": []}')
        if f.name == "train_info.json":
            (f.parent / "adapter_model.safetensors").write_text("x")
    assert names()[0] == "from_v1_0"
    shutil.rmtree(tmp_path / "data")                                      # the images are gone; both versions are needed to cut the samples again
    assert names()[:5] == ["data_v2", "data_v1", "data_v2_dagger0", "data_v1_dagger0", "from_v1_0"] and "from_v2_0" not in names()


def test_time_limit_uses_the_measured_speed(tmp_path, monkeypatch):
    stages = ex.plan_continue([0], "/runs", "/content/lora")
    names, planned = [s.name for s in stages], sum(s.minutes for s in stages)
    assert ex.projected_minutes(stages, {}, names) == pytest.approx(planned) and 3.5 * 60 < planned < 4.5 * 60
    slow = ex.projected_minutes(stages, {names[0]: 3 * stages[0].minutes}, names[1:])      # robots drive three times slower than planned
    drives = sum(s.minutes for s in stages if s.adapter)
    assert slow == pytest.approx(planned + 2 * drives) and slow > 6.5 * 60
    ran = []
    monkeypatch.setattr(ex.subprocess, "run", lambda c, **k: ran.append(c) or ex.subprocess.CompletedProcess(c, 0))
    todo = [ex.Stage("data_a", ("a",), 60, str(tmp_path / "a")), ex.Stage("data_b", ("b",), 60, str(tmp_path / "b"))]
    (tmp_path / "times.json").write_text(json.dumps({"earlier": 300.0}))     # minutes from before a restart count as well
    whole = [ex.Stage("earlier", ("e",), 60, "e"), *todo]
    with pytest.raises(SystemExit, match="FAILED to stay in the time"):
        ex.run(todo, tmp_path, whole, 6.5)
    assert not ran
    ex.run(todo, tmp_path, whole, 0)
    assert len(ran) == 2 and set(json.loads((tmp_path / "times.json").read_text())) == {"earlier", "data_a", "data_b"}


def test_quick_run_notices_a_slow_gpu(tmp_path):
    full = ex.plan_continue([0], "/runs", "/content/lora")
    planned = sum(s.minutes for s in full) / 60
    line = "step {}/12  loss 0.7000  {} min, 1.0 min left\n"
    (tmp_path / "log_from_v2_0.txt").write_text(line.format(1, 0.5) + line.format(10, 1.5) + line.format(12, round(0.5 + 11 * 0.112, 2)))
    assert ex.hours_from_quick_run(full, tmp_path) == pytest.approx(planned, rel=0.02)
    (tmp_path / "log_from_v1_0.txt").write_text(line.format(1, 0.5) + line.format(12, round(0.5 + 11 * 0.5, 2)))
    assert ex.hours_from_quick_run(full, tmp_path) > 6.5
    assert ex.minutes_per_training_step("no training here") is None


def test_check_finds_technical_faults_only():
    row = lambda **k: dict(dict(sr=0.0, path_m=4.0, invalid_actions=0, decisions=[dict(step=0, action="STOP()")] * 20), **k)
    assert ex.technical_faults(dict(failed=[], episodes=[row()] * 3)) == []                # nobody arrives: no technical fault
    assert "crashed" in ex.technical_faults(dict(failed=[dict(scene=1)], episodes=[row()]))[0]
    assert "not an action" in ex.technical_faults(dict(failed=[], episodes=[row(invalid_actions=5)]))[0]
    assert "less than 1 m" in ex.technical_faults(dict(failed=[], episodes=[row(path_m=0.2)] * 3))[0]
    assert "logged" in ex.technical_faults(dict(failed=[], episodes=[row(decisions=[])]))[0]


def test_check_stops_when_the_branches_had_unequal_samples(tmp_path):
    stage = next(s for s in CONT if s.name == "check_0")
    assert "--same-samples /runs/from_v2_0/train_info.json /runs/from_v1_0/train_info.json" in stage.commands[0]
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps(dict(failed=[], episodes=[dict(path_m=4.0, invalid_actions=0, decisions=[dict(step=0, action="STOP()")])])))
    for name, used in (("a", (400, 90)), ("b", (400, 90)), ("c", (400, 87))):
        (tmp_path / name).write_text(json.dumps(dict(parts=[dict(used=n) for n in used])))
    check = [sys.executable, "-m", "g1_office_vln_vla.vla_policy.experiments", "--check", str(metrics), "--same-samples"]
    code = lambda x, y: subprocess.run([*check, str(tmp_path / x), str(tmp_path / y)], capture_output=True, text=True)
    assert code("a", "b").returncode == 0
    wrong = code("a", "c")
    assert wrong.returncode == 1 and "[400, 90] and [400, 87]" in wrong.stderr


def test_report_of_the_continued_models(tmp_path):
    rng = np.random.default_rng(0)
    for model, p in (("loraB", 0.5), ("from_v2_0", 0.9), ("from_v1_0", 0.5)):
        for tag in ("full", "val", "old_offices"):
            d = tmp_path / f"eval_{model}_{tag}"
            d.mkdir()
            rows = [dict(scene=f"office2_{k}", sr=float(rng.random() < p)) for k in range(100)]
            (d / f"metrics_mujoco_{'val' if tag == 'val' else 'test'}_vla.json").write_text(json.dumps(dict(failed=[], episodes=rows)))
    text = ex.report(tmp_path, [0])
    assert text.count("after Holm for 3 comparisons") == 3 and "from_v2 full - from_v1 full: +" in text and "val" not in text
    assert text.count("not corrected") == 2


@pytest.mark.slow
def test_training_sets_differ_only_in_the_map_or_the_labels(tmp_path):
    """The expert drives the same way whatever is recorded, so two models see the same places."""
    seen = {}
    for name, extra in (("full", {}), ("none", dict(no_map=True)), ("oldlabels", dict(old_labels=True))):
        d = tmp_path / name
        a = rollout.defaults(policy="expert", split="train", office_version=2, record=str(d), out=str(d), steps=24, perturb=0.2, scene=10_000, seed=0, tasks=["route"], **extra)
        m = rollout.job(a)[0]
        samples = [json.loads(x) for x in Path(m["jsonl"]).read_text(encoding="utf-8").splitlines()]
        images = {k: [p.read_bytes() for p in sorted((d / "images").glob(k))] for k in ("*[0-9].jpg", "*_map.png")}
        seen[name] = dict(steps=m["steps"], path=m["path_m"], n=len(samples), camera=images["*[0-9].jpg"], map=images["*_map.png"], labels=[s["messages"][-1] for s in samples])
    a, b, c = seen["full"], seen["none"], seen["oldlabels"]
    assert a["n"] > 5 and all(a[k] == b[k] == c[k] for k in ("steps", "path", "n", "camera"))
    assert a["map"] == c["map"] != b["map"] and a["labels"] == b["labels"]
