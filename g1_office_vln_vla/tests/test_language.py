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


def _navigator(text):
    mapper = ScanMapper(CAM)
    mapper.log_odds[:] = -3.0
    return ModularNavigator(mapper, ObjectMemory(), text, "route", scan=False)


def test_no_direction_is_invented():
    nav = _navigator("Walk into the pantry, and stop next to the microwave.")
    assert nav._language_bias((1.5, -2.0)) == nav._language_bias((1.5, 2.0)) == 0.0
    nav = _navigator("Leave the room, take the first door on the right, and stop next to the microwave.")
    assert nav._language_bias((1.5, -2.0)) == 0.0                         # still inside the first room: the side refers to the hallway


def test_a_forbidden_target_named_last_is_not_the_goal():
    assert parse_instruction("Stop at the fridge, do not go to the sofa.").target == "refrigerator"
    assert parse_instruction("Wait by the TV and never walk to the printer.").target == "television"


def test_kitchen_counter_is_an_object_not_a_room():
    plan = parse_instruction("Turn left at the plant, and stop in front of the kitchen counter.")
    assert (plan.target, plan.room, plan.turn) == ("kitchen counter", None, "left")
