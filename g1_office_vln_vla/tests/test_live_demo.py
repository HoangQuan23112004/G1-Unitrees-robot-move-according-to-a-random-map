"""The browser demo without a browser: navigation around a dropped box, and the web commands."""

from __future__ import annotations

import math
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from g1_office_vln_vla.live_demo import DT, LiveNavigator, LiveSim, Server, Shared, make_handler, start_pose
from g1_office_vln_vla.sim.base import VLNEpisode


@pytest.mark.slow
def test_robot_walks_around_a_dropped_box():
    sim = LiveSim(100, 0, render_overview=False)
    x, y, yaw = start_pose(sim.layout)
    obs = sim.reset(VLNEpisode("live", "", (x, y, yaw)))
    nav = LiveNavigator(sim)
    ahead = 1.0 if math.cos(yaw) > 0 else -1.0
    assert sim.toggle_box(x + 1.6 * ahead, 0.45) == ""
    nav.set_goal((x + 3.5 * ahead, 0.0))
    contacts = 0
    for k in range(160):
        contacts += sim.step(nav.tick(obs, k * DT), DT)
        obs = sim.observe()
        if nav.state.status == "ARRIVED":
            break
    sim.close()
    assert nav.state.status == "ARRIVED" and contacts == 0
    assert np.hypot(sim.pose[0] - nav.state.target[0], sim.pose[1] - nav.state.target[1]) < 0.35


def test_a_new_goal_forgets_old_bumps():
    """A box that was touched and then taken away must not block the way for ever."""
    sim = LiveSim(100, 0, render_overview=False)
    nav = LiveNavigator(sim)
    sim.close()
    nav.mapper.mark_blocked((0.0, 0.0, 0.0), (0.6, 0.0))
    nav.set_goal((1.0, 0.0))
    assert not nav.mapper.bumps.any()


@pytest.fixture
def server():
    shared = Shared()
    srv = Server(("127.0.0.1", 0), make_handler(shared))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield shared, f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def _post(url, body, **headers):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, body, headers), timeout=5) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def test_web_commands_are_checked(server):
    shared, url = server
    assert _post(url, b'{"op": "goal", "x": 1, "y": 2}', Origin=url) == 200
    assert shared.commands.get(timeout=1) == dict(op="goal", x=1.0, y=2.0)
    for bad in (b'{"op": "fly"}', b'{"op": "goal", "x": NaN, "y": 0}', b'{"op": "goal", "x": 99, "y": 0}', b"[]", b""):
        assert _post(url, bad) == 400
    assert _post(url, b'{"op": "stop"}', Origin="http://example.com") == 403
    assert shared.commands.empty()
