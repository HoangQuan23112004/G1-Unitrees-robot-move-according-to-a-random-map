"""Rule-based reading of an English route instruction: target object, room, first turn and which door to take.

Works in three steps: everyday words are replaced by the labels of the detector ("fridge" -> "refrigerator"), objects that
must be avoided are dropped, and the target is the first object after the last goal verb ("stop by the TV near the sofa").
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from g1_office_vln_vla.perception.object_memory import FUNCTIONS, ROOM_FUNCTION

LABELS = {o for objs in FUNCTIONS.values() for o in objs} | {"plant", "trash can", "round table", "table", "bicycle", "lamp", "bed", "toilet", "door"}

SYNONYMS = {
    "refrigerator": "fridge|freezer", "sofa": "couch|settee", "television": "tv set|tv|telly", "microwave": "microwave oven",
    "coffee machine": "coffee ?maker|espresso (?:machine|maker)", "trash can": "(?:garbage|rubbish|trash|waste|recycling) ?(?:can|bin)|waste ?basket|bin",
    "bookshelf": "book ?case|book shelf", "whiteboard": "white board", "printer": "copier|photocopier|copy machine", "bicycle": "bike",
    "plant": "potted plant", "kitchen counter": "counter",
    "hallway": "corridor|hall|passage(?:way)?", "meeting room": "conference room|boardroom", "manager office": "(?:manager|boss)'s office",
    "pantry": "kitchenette|break ?room", "print room": "(?:copy|printer|printing) room", "workspace": "work ?space|open office|work area",
}
_NORMAL = [(re.compile(rf"\b(?<!kitchen )(?:{words})(s?)\b"), name) for name, words in SYNONYMS.items()]

_any = lambda words: "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))
_OBJECT = re.compile(rf"\b({_any(LABELS)})s?\b")
_ROOM = re.compile(rf"\b({_any(ROOM_FUNCTION)})\b(?! counter)")
_GOAL_VERB = re.compile(r"\b(?:stop|wait|halt|stand|finish|end up|find|locate|look for|search for|meet|bring me|take me|need you|until you|"
                        r"(?:go|walk|head|move|get|come|run) (?:over |back )?to|reach)\b")
_NOT = re.compile(r"\b(?:not|don't|do not|never|avoid|ignore|without|instead of|rather than)\b[^,.;]*?(?=[,.;]|\band\b|\bbut\b|$)")
_LEAVE = r"(?:leav(?:e|ing)|exit|(?:walk|go|get|head|step|come) (?:out|outside)|out of|from)"
_ORDINAL = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4}
_NTH = rf"(?P<nth>{'|'.join(_ORDINAL)})"
_WAY = r"(?:door|doorway|room|entrance|one)"
_SIDE = r"(?:on|to|at) (?:your|the) (?P<side>left|right)"
# Each pattern gives a side; the ordinal is optional. Tried in this order.
_DOORS = [re.compile(p) for p in (rf"(?:{_NTH} )?{_WAY} {_SIDE}", rf"{_SIDE}[^.;]*?{_NTH} {_WAY}",
                                 rf"\b{_NTH} (?P<side>left|right)\b", rf"\b(?P<side>left|right)(?:-| )hand {_WAY}")]
_TURN = re.compile(r"\b(?:turn|go|head|bear|swing|veer|then|make|take|hang)(?: to)?(?: a| the)?(?: sharp)? (left|right)\b(?!-| hand)")


@dataclass
class RoutePlan:
    """What the instruction says, in the order in which it matters."""
    target: Optional[str] = None
    room: Optional[str] = None
    turn: Optional[str] = None                 # turn after leaving the first room: left | right | straight
    door_side: Optional[str] = None            # side of the hallway on which the destination door lies
    door_number: Optional[int] = None          # counted along that side of the hallway, starting at 1; not used by the navigator yet
    leave_first: bool = False                  # not used by the navigator: tried on val, made it worse (see README)


def parse_instruction(text: str) -> RoutePlan:
    t = text.lower().replace("\u2019", "'")
    for pattern, name in _NORMAL:
        t = pattern.sub(rf"{name}\1", t)
    plan = RoutePlan(target=_target(t), leave_first=bool(re.search(rf"\b{_LEAVE}\b", t)))
    turn = _TURN.search(t)
    if turn:
        plan.turn = turn[1]
    elif re.search(r"\bcross\b|\bacross the hallway\b", t):
        plan.turn = "straight"
    door = next((m for m in (p.search(t) for p in _DOORS) if m), None)
    if door:
        plan.door_side = door["side"]
        plan.door_number = _ORDINAL.get(door.groupdict().get("nth"))
    rooms = [m for m in _ROOM.finditer(t) if not re.search(rf"\b{_LEAVE} (?:the |this )?$", t[:m.start()])]
    plan.room = rooms[-1][1] if rooms else None
    return plan


def _target(t: str) -> Optional[str]:
    t = _NOT.sub(lambda m: " " * len(m[0]), t)
    objects = [(m.start(), m[1]) for m in _OBJECT.finditer(t)]
    if len({o for _, o in objects}) > 1:
        objects = [(i, o) for i, o in objects if o != "door"]             # a door is usually on the way, not the goal
    verbs = [m.end() for m in _GOAL_VERB.finditer(t)]
    for k in reversed(range(len(verbs))):                                 # "find a sofa and stop next to it": the last verb has no object
        end = verbs[k + 1] if k + 1 < len(verbs) else len(t)
        named = [o for i, o in objects if verbs[k] <= i < end]
        if named:
            return named[0]
    return objects[-1][1] if objects else None
