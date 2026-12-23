"""The three wordings of the language ablation and their paired comparison."""

from __future__ import annotations

import dataclasses
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from g1_office_vln_vla import rollout
from g1_office_vln_vla.language_ablation import GROUPS, WORDINGS, compare, reword
from g1_office_vln_vla.sim.base import VLNEpisode

EP = VLNEpisode("route", "Turn left into the hallway, enter the second door on your right, and stop next to the sofa.",
                (0.0, 0.0, 0.0), "sofa", [(3.0, 1.0)], [(0.0, 0.0), (3.0, 0.0)], 3.0)


def test_only_the_text_changes():
    texts = {w: reword(EP, w).instruction for w in WORDINGS}
    assert texts["full"] == EP.instruction and texts["label_only"] == "Go to the sofa."
    assert texts["lr_swapped"] == "Turn right into the hallway, enter the second door on your left, and stop next to the sofa."
    assert all(dataclasses.replace(reword(EP, w), instruction="") == dataclasses.replace(EP, instruction="") for w in WORDINGS)


def test_comparison_is_paired_and_skips_incomplete_scenes():
    sr = {"full": [1, 1, 1, 0], "label_only": [0, 0, 1, 1], "lr_swapped": [1, 1, 1, 0]}
    rows = [dict(scene=f"office_{s}", episode=100 * k, wording=w, sr=float(v)) for k, w in enumerate(WORDINGS) for s, v in enumerate(sr[w])]
    rows.append(dict(scene="office_9", episode=0, wording="full", sr=1.0))                          # crashed under the other wordings
    t = compare(rows)
    assert all(v["n"] == 4 for v in t.values())
    assert (t["label_only"]["lost"], t["label_only"]["won"], t["label_only"]["p"]) == (2, 1, 1.0)
    assert np.isclose(t["full"]["rate"], 0.75) and t["lr_swapped"]["p"] == 1.0


def test_groups_split_the_offices():
    rows = [dict(scene=f"office_{s}", episode=100 * k, wording=w, sr=1.0, same_kind=1 + s % 3, instruction=f"{w if s else ''}") for k, w in enumerate(WORDINGS) for s in range(6)]
    n = {g: compare(rows, "sr", keep)["full"]["n"] for g, keep in GROUPS.items()}
    assert n == {"all": 6, "unique": 2, "repeated": 4, "changed": 5}


def _fake_job(a):
    if a["scene"] == 3:
        raise RuntimeError("boom")
    return [dict(scene=a["scene"], sr=1.0)]


def test_an_interrupted_run_continues(tmp_path, monkeypatch):
    monkeypatch.setattr(rollout, "job", _fake_job)
    monkeypatch.setattr(rollout, "ProcessPoolExecutor", lambda n, mp_context: ThreadPoolExecutor(n))
    jobs, log = [dict(scene=s, tasks=["route"], workers=1, wording="full") for s in range(4)], tmp_path / "log.jsonl"
    rows, failed = rollout.run_jobs(jobs[:2] + jobs[3:], 1, log)
    assert len(rows) == 2 and [f["scene"] for f in failed] == [3]
    seen = []
    monkeypatch.setattr(rollout, "job", lambda a: seen.append(a["scene"]) or [dict(scene=a["scene"], sr=0.0)])
    rows, failed = rollout.run_jobs([dict(j, workers=8) for j in jobs], 1, log)
    assert seen == [2, 3] and sorted(r["scene"] for r in rows) == [0, 1, 2, 3] and not failed      # a crashed scene is tried again


def test_a_half_written_line_does_not_stop_the_next_run(tmp_path, monkeypatch):
    monkeypatch.setattr(rollout, "job", _fake_job)
    monkeypatch.setattr(rollout, "ProcessPoolExecutor", lambda n, mp_context: ThreadPoolExecutor(n))
    jobs, log = [dict(scene=s, tasks=["route"]) for s in range(3)], tmp_path / "log.jsonl"
    rollout.run_jobs(jobs, 1, log)
    log.write_text(log.read_text(encoding="utf-8")[:-15], encoding="utf-8")
    for _ in range(2):
        rows, failed = rollout.run_jobs(jobs, 1, log)
        assert sorted(r["scene"] for r in rows) == [0, 1, 2] and not failed


def test_job_defaults_match_the_command_line():
    a = rollout.defaults(policy="vla")
    assert a["policy"] == "vla" and a["wording"] == "full" and a["steps"] == 300 and not a["no_map"]
