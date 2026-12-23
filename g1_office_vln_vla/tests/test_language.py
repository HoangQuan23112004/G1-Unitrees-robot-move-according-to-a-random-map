"""Instruction parser and generated instructions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from g1_office_vln_vla.perception.object_memory import ObjectMemory
from g1_office_vln_vla.perception.scan_mapper import ScanMapper
from g1_office_vln_vla.sim.office_layout import CATALOG, generate_office, make_episode
from g1_office_vln_vla.tests.helpers import CAM
from g1_office_vln_vla.vln_planner.instruction import parse_instruction
from g1_office_vln_vla.vln_planner.modular import ModularNavigator


def test_instructions():
    p = parse_instruction("Leave the room through the door, turn left into the hallway, take the second doorway on the right, go into the pantry, and stop next to the microwave.")
    assert (p.target, p.room, p.turn, p.door_side, p.leave_first) == ("microwave", "pantry", "left", "right", True)
    assert parse_instruction("Look for a coffee machine and stop next to it.").target == "coffee machine"
    assert parse_instruction("Walk past the plant, and wait by the sofa.").target == "sofa"


def test_generated_instructions_match_geometry():
    """The turn and door side in the text must agree with the reference path."""
    checked = 0
    for seed in range(40):
        lay = generate_office(seed)
        ep = make_episode(lay, "route", np.random.default_rng(seed))
        assert ep.goal_label in CATALOG and ep.goal_label in ep.instruction
        p = parse_instruction(ep.instruction)
        ids = [lay.room_at(*q) for q in ep.reference_path]
        if p.turn in ("left", "right") and ids[0] > 0:
            room = lay.rooms[ids[0]]
            hall = [q for q, i in zip(ep.reference_path, ids) if i == 0]
            out = np.array([0, -room.side])
            go = np.array(hall[-1]) - np.array(hall[0])
            assert (out[0] * go[1] - out[1] * go[0] > 0) == (p.turn == "left"), ep.instruction
            if p.door_side:
                cross = np.sign(go[0]) * lay.rooms[ids[-1]].side
                assert (cross > 0) == (p.door_side == "left"), ep.instruction
            checked += 1
    assert checked >= 10


WRITTEN = json.loads((Path(__file__).with_name("golden") / "instructions.json").read_text(encoding="utf-8"))
FIELDS = ("target", "turn", "door_side", "door_number", "room")


@pytest.mark.parametrize("case", WRITTEN["dev"], ids=lambda c: c["text"][:40])
def test_everyday_wording(case):
    plan = parse_instruction(case["text"])
    assert {k: getattr(plan, k) for k in FIELDS} == {k: case[k] for k in FIELDS}


def _navigator(text, pose=(0.0, 0.0, 0.0)):
    mapper = ScanMapper(CAM)
    mapper.log_odds[:] = -3.0
    nav = ModularNavigator(mapper, ObjectMemory(), text, "route", scan=False)
    nav._start = pose
    return nav


def test_door_side_counts_when_starting_in_the_hallway():
    """"Enter the first door on your right" from the hallway gave no direction at all: the side was only used after a first doorway."""
    nav = _navigator("Enter the first door on your right, go into the pantry, and wait by the microwave.")
    assert nav._language_bias((1.5, -2.0)) > 0.3 > -0.3 > nav._language_bias((1.5, 2.0))
    assert nav._language_bias((-3.0, -2.0)) < nav._language_bias((1.5, -2.0))      # "on your right" means ahead, not behind


def test_no_direction_is_invented():
    nav = _navigator("Walk into the pantry, and stop next to the microwave.")
    assert nav._language_bias((1.5, -2.0)) == nav._language_bias((1.5, 2.0)) == 0.0
    nav = _navigator("Leave the room, take the first door on the right, and stop next to the microwave.")
    assert nav._language_bias((1.5, -2.0)) == 0.0                         # still inside the first room: the side refers to the hallway
