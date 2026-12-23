"""The plan of the training experiments. Training itself needs a GPU and is not tested here."""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path

import numpy as np
import pytest

from g1_office_vln_vla import rollout
from g1_office_vln_vla.vla_policy import experiments as ex
from g1_office_vln_vla.vla_policy.pixel_goal import decision_to_label
from g1_office_vln_vla.vln_planner.modular import Decision

STAGES = ex.plan(ex.GROUPS, [0, 1, 2], "/runs")
BY = {s.name: s for s in STAGES}


def options(command: str):
    """Parsed options of a roll-out command."""
    words = shlex.split(command)
    return rollout.parser().parse_args(words[3:]) if words[2].endswith(".rollout") else None


def test_every_stage_reads_only_what_was_made_before():
    seen = set()
    for s in STAGES:
        assert set(s.needs) <= seen and s.name not in seen, s.name
        assert s.adapter is None or s.adapter in s.needs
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
    assert [s.name for s in ex.pending(stages)][:2] == ["eval_map_full_0_full", "data_none"]


def test_report_pairs_offices(tmp_path):
    rng = np.random.default_rng(0)
    for model, p in (("dagger", 0.9), ("more", 0.4)):
        for s in range(3):
            d = tmp_path / f"eval_{model}_{s}_full"
            d.mkdir()
            rows = [dict(scene=f"office2_{k}", sr=float(rng.random() < p)) for k in rng.permutation(60)]
            (d / "metrics_mujoco_test_vla.json").write_text(json.dumps(dict(failed=[], episodes=rows)))
    text = ex.report(tmp_path, [0, 1, 2])
    p = float(re.search(r"dagger full - more full: \+\d+\.\d points .* p = ([\d.]+)", text)[1])
    assert p < 0.001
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
