"""Action grammar, labels and prompt of the VLA."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from g1_office_vln_vla.tests.helpers import CAM, box_depth
from g1_office_vln_vla.tests.make_golden import CV, GOLDEN, made_up_scene, policy_inputs
from g1_office_vln_vla.visualization.render import MAP_PARTS, render_bev
from g1_office_vln_vla.vla_policy import pixel_goal as pg
from g1_office_vln_vla.vln_planner.modular import Decision


def test_action_grammar_and_labels():
    assert pg.parse_action("GOAL(512, 640)") == ("GOAL", 512, 640)
    assert pg.parse_action("turn_left(30)") == ("TURN", 30.0) and pg.parse_action("TURN_RIGHT(15deg)") == ("TURN", -15.0)
    assert pg.parse_action("STOP()") == ("STOP",) and pg.parse_action("walk on") is None and pg.parse_action("GOAL(5000,1)") is None
    depth = box_depth((0, 0, 0), [])
    lab = pg.decision_to_label(Decision("GOAL", (3, .5), path=[(0, 0), (1.5, .2), (3, .5)]), (0, 0, 0), depth, CAM)
    _, u, v = pg.parse_action(lab)
    wp = pg.pixel_to_waypoint(u, v, (0, 0, 0), depth, CAM)
    assert np.hypot(wp[0] - 3, wp[1] - .5) < 0.15, (lab, wp)
    assert pg.decision_to_label(Decision("GOAL", (-2, 0), path=[(0, 0), (-1, .1), (-2, .1)]), (0, 0, 0), depth, CAM).startswith("TURN_LEFT")
    hidden = pg.decision_to_label(Decision("GOAL", (4, 0), path=[(0, 0), (4, 0)]), (0, 0, 0), box_depth((0, 0, 0), [(2, -1, 2.2, 1, 2)]), CAM)
    wp = pg.pixel_to_waypoint(*pg.parse_action(hidden)[1:], (0, 0, 0), depth, CAM)
    assert wp[0] < 2.15, "label points behind a wall"


def test_label_turns_when_the_route_starts_outside_the_image():
    """The route goes back and around a low table. Its later part is in view behind the table, but the robot cannot walk straight to it."""
    around = Decision("GOAL", (-.8, 0), path=[(0, 0), (-.8, 0), (-.8, .8), (1.6, .8)])
    depth = box_depth((0, 0, 0), [])
    assert pg.decision_to_label(around, (0, 0, 0), depth, CAM).startswith("TURN_LEFT")
    assert pg.decision_to_label(around, (0, 0, 0), depth, CAM, old=True).startswith("GOAL(")      # as in the first round
    bend = Decision("GOAL", (1, .5), path=[(0, 0), (.9, .3), (2.0, 1.2), (3.0, 1.6)])              # an ordinary bend is no reason to turn
    assert pg.decision_to_label(bend, (0, 0, 0), depth, CAM).startswith("GOAL(")


def test_mirroring_is_an_involution():
    s = "Turn left, take the door on your RIGHT. GOAL(250,600)"
    assert pg.mirror_text(s) == "Turn right, take the door on your LEFT. GOAL(750,600)" and pg.mirror_text(pg.mirror_text(s)) == s


def test_prompt_does_not_leak_the_answer():
    text = pg.build_messages(["a.jpg", "m.png"], "Go to a sofa.", 2.0, "GOAL(1,2)", False)[1]["content"][-1]["text"].lower()
    assert "hint" not in text and "planner" not in text and "sub-goal" not in text


def test_policy_inputs_have_not_changed():
    """The trained LoRA only fits the prompt and map image it was trained on. If this fails on purpose, retrain, then run make_golden."""
    bev, flipped, prompt = policy_inputs()
    assert prompt == json.loads((GOLDEN / "prompt.json").read_text(encoding="utf-8"))
    for img, name in ((bev, f"bev_{CV}.png"), (flipped, f"bev_flip_{CV}.png")):
        ref = cv2.imread(str(GOLDEN / name))[..., ::-1]
        assert img.shape == ref.shape
        assert (np.abs(img.astype(int) - ref).max(-1) > 40).mean() < 0.002, name


@pytest.mark.parametrize("part, colour", [("geometry", (240, 242, 244)), ("trail", (30, 110, 240)), ("labels", (0, 130, 70))])
def test_each_map_part_can_be_drawn_alone_or_left_out(part, colour):
    scene = made_up_scene()
    has = lambda parts: bool((np.abs(render_bev(*scene, parts=parts).astype(int) - colour).max(-1) <= 6).any())
    assert has(MAP_PARTS) and has((part,)) and not has([p for p in MAP_PARTS if p != part])


def test_a_map_without_parts_shows_only_the_robot():
    img = render_bev(*made_up_scene(), parts=())
    assert ((img != 112).any(-1)).mean() < 0.005
