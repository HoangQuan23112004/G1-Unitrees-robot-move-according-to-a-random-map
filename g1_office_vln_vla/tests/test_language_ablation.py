"""The three wordings of the language ablation and their paired comparison."""

from __future__ import annotations

import dataclasses

import numpy as np

from g1_office_vln_vla import rollout
from g1_office_vln_vla.language_ablation import WORDINGS, compare, reword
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


def test_job_defaults_match_the_command_line():
    a = rollout.defaults(policy="vla")
    assert a["policy"] == "vla" and a["wording"] == "full" and a["steps"] == 300 and not a["no_map"]
