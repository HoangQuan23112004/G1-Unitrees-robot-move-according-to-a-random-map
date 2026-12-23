"""Split hygiene and failure reporting of the batch runner."""

from __future__ import annotations

import json

import pytest

from g1_office_vln_vla import rollout


def test_office_splits_never_overlap():
    train, val, test = (set(rollout.office_seeds(s, 0, 100)) for s in ("train", "val", "test"))
    assert not (train & val or train & test or val & test)


@pytest.mark.parametrize("split, offset, n", [("val", 0, 101), ("val", 60, 50), ("test", 8990, 20), ("train", -1, 5)])
def test_seeds_that_leave_their_split_are_refused(split, offset, n):
    """Validation runs with more than 100 offices used to continue silently into the test offices."""
    with pytest.raises(ValueError, match=split):
        rollout.office_seeds(split, offset, n)


def test_failed_scenes_are_reported(tmp_path):
    """Scenes that crash are not a random sample, so a mean without them is biased: the file and the exit code must say so."""
    ok = dict(scene="office_0900", task="route", sr=1.0, collisions=0, human_violations=0)
    failed = [dict(scene=901, error="RuntimeError: boom")]
    code = rollout.report(dict(backend="mujoco", split="val", policy="modular", episodes=2, record=None, out=str(tmp_path)), [ok], failed)
    data = json.loads((tmp_path / "metrics_mujoco_val_modular.json").read_text(encoding="utf-8"))
    assert code == 1 and data["failed"] == failed and data["summary"]["route"]["sr"] == 1.0
