"""The plan of the training experiments. Training itself needs a GPU and is not tested here."""

from __future__ import annotations

import json
import re
import shlex
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from g1_office_vln_vla import rollout
from g1_office_vln_vla.vla_policy import experiments as ex
from g1_office_vln_vla.vla_policy.pixel_goal import decision_to_label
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
