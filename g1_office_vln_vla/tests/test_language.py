"""Instruction parser and generated instructions."""

from __future__ import annotations

import numpy as np

from g1_office_vln_vla.sim.office_layout import CATALOG, generate_office, make_episode
from g1_office_vln_vla.vln_planner.modular import parse_instruction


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
