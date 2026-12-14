"""Tests for the robot MCP server. Run from the course folder:  .venv/bin/python -m pytest mcp_server/

Skipped when the `mcp` package is not installed (students do not need it).
"""
import base64
import json
import os
import sys
import threading
import time
import types

import pytest

pytest.importorskip("mcp")

import anyio                                                     # noqa: E402
from mcp import Client, StdioServerParameters                    # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
COURSE = os.path.abspath(os.path.join(HERE, ".."))
if COURSE not in sys.path:
    sys.path.insert(0, COURSE)

from common.mock_robot import HOME_Q                             # noqa: E402
from mcp_server import robot_mcp as server                       # noqa: E402

HOME_MM = [-133, -492, 489]                                      # the mock's tool tip at HOME_Q, no tool


@pytest.fixture(autouse=True)
def fresh(monkeypatch, tmp_path):
    """Every test starts disconnected, with no simulator, no real arm allowed and no waypoints."""
    monkeypatch.setattr("common.robot_io.simulator_is_running", lambda *a, **k: False)
    monkeypatch.delenv("ROBOT_MCP_ALLOW_REAL", raising=False)
    monkeypatch.delenv("ROBOT_MCP_BACKEND", raising=False)
    monkeypatch.setenv("ROBOT_MCP_WAYPOINTS", str(tmp_path / "waypoints.json"))
    server._close()
    yield
    server._close()


def call(tool, /, **arguments):
    """Call a tool through the real MCP machinery, in-process. Returns the CallToolResult.
    `tool` is positional-only, so tools that take a `name` argument (waypoints) work too."""
    async def go():
        async with Client(server.mcp) as client:
            return await client.call_tool(tool, arguments)
    return anyio.run(go)


def ok(tool, /, **arguments):
    """Call a tool that must succeed; return its structured result."""
    result = call(tool, **arguments)
    assert not result.is_error, text(result)
    return result.structured_content


def text(result):
    return "\n".join(c.text for c in result.content if getattr(c, "text", None))


def fake():
    """The MockRobot behind the server's connection."""
    return server._session["robot"]._r.control


def slow_mock(monkeypatch):
    """Make the fake robot move at about real time, so there is time to stop it half way."""
    monkeypatch.setitem(server.POLL_S, "mock", 0.02)


# ------------------------------------------------------------------ step 1: the skeleton
def test_get_state_connects_to_the_mock_on_first_use():
    state = server.get_state()
    assert state["backend"] == "mock" and state["safety_ok"] is True
    assert state["tcp_mm"] == HOME_MM
    assert state["box_mm"] == {"x": [-400, 100], "y": [-700, -300], "z": [100, 700]}
    assert state["speed_cm_s"] == 5 and state["max_move_cm"] == 30
    assert "box set: x [-400, 100]" in state["log"][0]           # what easy.py printed comes back as the log


def test_tools_are_listed_and_the_robot_prints_nothing_to_stdout(capsys):
    async def go():
        async with Client(server.mcp) as client:
            names = [t.name for t in (await client.list_tools()).tools]
            return names, await client.call_tool("move_by", {"dz_cm": 1})
    names, result = anyio.run(go)
    assert {"get_state", "move_by", "stop", "save_waypoint", "go_to_waypoint", "look", "touch_down"} <= set(names)
    assert not result.is_error and result.structured_content["tcp_mm"] == [-133, -492, 499]
    assert capsys.readouterr().out == ""                         # stdout belongs to the MCP protocol


def test_the_server_runs_as_a_program_over_stdio():
    params = StdioServerParameters(command=sys.executable, args=[os.path.join(HERE, "robot_mcp.py")],
                                   env=dict(os.environ, ROBOT_MCP_BACKEND="mock"), cwd=COURSE)

    async def go():
        async with Client(params) as client:
            return await client.call_tool("move_by", {"dz_cm": 2})
    result = anyio.run(go)
    assert not result.is_error, text(result)
    assert result.structured_content["backend"] == "mock" and result.structured_content["tcp_mm"][2] == 509


# ------------------------------------------------------------------ step 3: connection
def test_the_real_arm_is_refused_unless_the_server_allows_it():
    result = call("connect", backend="real", ip="192.168.0.10")
    assert result.is_error and "ROBOT_MCP_ALLOW_REAL=1" in text(result)
    assert server._session["robot"] is None                      # nothing was opened


def test_the_real_arm_needs_an_ip_even_when_allowed(monkeypatch):
    monkeypatch.setenv("ROBOT_MCP_ALLOW_REAL", "1")
    result = call("connect", backend="real")
    assert result.is_error and "IP" in text(result)


def test_auto_falls_back_to_the_mock_without_a_simulator():
    assert server.connect("auto")["backend"] == "mock"


def test_ursim_without_ur_rtde_explains_itself(monkeypatch):
    def no_rtde(*a, **k):
        raise ImportError("No module named 'rtde_receive'")
    monkeypatch.setattr("common.robot_io.connect", no_rtde)
    result = call("connect", backend="ursim")
    assert result.is_error and "ur_rtde" in text(result) and "mock" in text(result)


def test_unknown_backends_are_rejected_by_the_schema():
    result = call("connect", backend="toaster")
    assert result.is_error


def test_reconnecting_closes_the_old_session_first():
    server.connect("mock")
    old = fake()
    server.connect("mock")
    names = [c[0] for c in old.calls]
    assert names.index("stopScript") < names.index("disconnect")  # closed properly, script first


def test_disconnect_then_the_next_call_reconnects():
    server.connect("mock")
    assert server.disconnect()["disconnected"] == "mock"
    assert server._session["robot"] is None
    assert server.get_state()["backend"] == "mock"


# ------------------------------------------------------------------ step 4: settings
def pretend_real():
    """The fake robot, but the server treats it as the real arm (its guards switch on)."""
    server.connect("mock")
    server._session["robot"].name = "real"


def test_settings_show_up_in_the_state():
    server.set_box([-300, 50], [-650, -350], [150, 600])
    server.set_speed(12)
    server.set_tolerance(1)
    state = server.set_tool(20)
    assert state["box_mm"] == {"x": [-300, 50], "y": [-650, -350], "z": [150, 600]}
    assert state["speed_cm_s"] == 12 and state["tolerance_mm"] == 1 and state["tool_cm"] == 20
    assert state["tcp_mm"][2] == HOME_MM[2] - 200                # positions are now the tool tip
    assert any("checked" in line for line in state["log"])        # verify_tcp proved it


def test_out_of_range_settings_are_stopped_with_the_reason():
    for name, args, words in [("set_speed", {"cm_per_s": 30}, "at most 25"),
                              ("set_tolerance", {"mm": 50}, "tolerance"),
                              ("set_tool", {"cm": 45}, "between 0 and 30"),
                              ("set_box", {"x_mm": [100, -400], "y_mm": [-700, -300], "z_mm": [100, 700]}, "low < high")]:
        result = call(name, **args)
        assert result.is_error and "STOPPED" in text(result) and words in text(result), (name, text(result))


def test_the_real_arm_is_capped_at_10_cm_s_and_the_box_only_shrinks():
    pretend_real()
    with pytest.raises(Exception, match="at most 10 cm/s"):
        server.set_speed(15)
    assert server.set_speed(10)["speed_cm_s"] == 10
    with pytest.raises(Exception, match="only shrink"):
        server.set_box([-500, 100], [-700, -300], [100, 700])
    assert server.set_box([-300, 0], [-600, -400], [200, 600])["box_mm"]["x"] == [-300, 0]


def test_check_point_explains_but_moves_nothing():
    server.connect("mock")
    before = len(fake().moves())
    assert server.check_point(-133, -492, 400)["allowed"] is True
    low = server.check_point(-133, -492, 50)
    assert low["allowed"] is False and "Z offset" in low["reason"]
    far = server.check_point(90, -310, 150)                       # inside the box, but 44 cm away
    assert far["allowed"] is False and "30 cm" in far["reason"]
    assert len(fake().moves()) == before


# ------------------------------------------------------------------ step 5: motion
def test_move_by_goes_exactly_that_far_and_reports_arrival():
    state = ok("move_by", dz_cm=3)
    assert state["tcp_mm"] == [HOME_MM[0], HOME_MM[1], HOME_MM[2] + 30]
    assert "moving to [-133, -492, 519] mm" in state["log"] and any(l.startswith("arrived:") for l in state["log"])
    assert fake().moves()[-1][0] == "moveL"                       # one straight move, sent asynchronously, then watched
    assert ok("home")["tcp_mm"] == HOME_MM


def test_a_point_outside_the_box_is_refused_and_nothing_is_sent():
    server.connect("mock")
    before = len(fake().moves())
    assert not call("move_to", x_mm=-133, y_mm=-492, z_mm=250).is_error
    result = call("move_to", x_mm=-133, y_mm=-492, z_mm=50)        # below the box floor
    assert result.is_error and "STOPPED" in text(result) and "outside the box" in text(result)
    assert len(fake().moves()) == before + 1                       # only the good move was sent


def test_a_move_longer_than_30_cm_is_refused_before_anything_is_sent():
    server.connect("mock")
    before = len(fake().moves())
    for name, args in [("move_by", {"dx_cm": 25, "dz_cm": -20}),
                       ("move_to", {"x_mm": 90, "y_mm": -310, "z_mm": 150}),
                       ("move_path", {"points_mm": [[-133, -492, 400], [-133, -320, 150]]})]:
        result = call(name, **args)
        assert result.is_error and "at most 30 cm" in text(result), (name, text(result))
    assert len(fake().moves()) == before


def test_a_move_that_stops_short_is_reported(monkeypatch):
    server.connect("mock")
    real_move = fake().moveL

    def stops_2cm_short(pose, *args):                             # the controller gives up 2 cm early
        pose = list(pose)
        pose[2] -= 0.02
        return real_move(pose, *args)
    monkeypatch.setattr(fake(), "moveL", stops_2cm_short)
    result = call("move_by", dz_cm=3)
    assert result.is_error and "did not arrive, 20.0 mm away" in text(result) and "robot log" in text(result)


def test_a_path_goes_to_the_robot_as_one_command():
    state = ok("move_path", points_mm=[[-133, -492, 400], [-233, -492, 400], [-233, -392, 400]], blend_cm=2)
    assert state["tcp_mm"] == [-233, -392, 400]
    assert [c[0] for c in fake().moves()].count("moveL_path") == 1
    assert "path: 3 points, blend 2 cm, 5 cm/s" in state["log"]


def test_bad_paths_are_rejected():
    server.connect("mock")
    for points, words in [([[-133, -492, 400], [-133, -492]], "point 2 must be [x, y, z]"),
                          ([[-133, -492, 400]], "at least two points"),
                          ([[-133, -492, 400], [-133, -492, 50]], "point 2 of the path")]:
        result = call("move_path", points_mm=points)
        assert result.is_error and words in text(result), text(result)
    assert not [c for c in fake().moves() if c[0] == "moveL_path"]


def test_a_protective_stop_refuses_every_move():
    server.connect("mock")
    fake().protective_stop()
    for name, args in [("home", {}), ("move_by", {"dz_cm": 1}), ("move_to", {"x_mm": -133, "y_mm": -492, "z_mm": 400}),
                       ("move_path", {"points_mm": [[-133, -492, 400], [-233, -492, 400]]}), ("touch_down", {})]:
        result = call(name, **args)
        assert result.is_error and "Normal mode" in text(result), (name, text(result))
    assert server.get_state()["safety_ok"] is False


def test_stop_when_nothing_moves():
    assert "nothing to stop" in server.stop()["note"]
    server.connect("mock")
    state = server.stop()
    assert "stopped" in state["log"] and fake().calls[-1][0] == "stopL"


# ------------------------------------------------------------------ new: moves can be stopped half way
def test_stop_brakes_a_move_that_is_running(monkeypatch):
    slow_mock(monkeypatch)
    server.connect("mock")
    server.set_speed(1)
    results = {}

    async def go():
        async with Client(server.mcp) as client:
            async def mover():
                results["move"] = await client.call_tool("move_by", {"dz_cm": -10})
            async with anyio.create_task_group() as tg:
                tg.start_soon(mover)
                await anyio.sleep(0.4)
                results["stop"] = await client.call_tool("stop", {})
    anyio.run(go)
    move, stop = results["move"], results["stop"]
    assert not stop.is_error and "stopped" in stop.structured_content["log"]
    assert move.is_error and "stop was called" in text(move) and "braked at" in text(move)
    z = server.get_state()["tcp_mm"][2]
    assert HOME_MM[2] - 100 < z < HOME_MM[2] - 2                    # it went some of the way, then braked


def test_cancelling_the_call_brakes_the_arm(monkeypatch):
    slow_mock(monkeypatch)
    server.connect("mock")
    server.set_speed(1)

    async def go():
        async with Client(server.mcp) as client:
            with anyio.move_on_after(0.4):                         # like pressing Esc in Claude Code
                await client.call_tool("move_by", {"dz_cm": -10})
            return await client.call_tool("get_state", {})          # waits until the braked move is over
    state = anyio.run(go).structured_content
    assert HOME_MM[2] - 100 < state["tcp_mm"][2] < HOME_MM[2] - 2
    assert "stopL" in [c[0] for c in fake().calls]


def test_leaving_normal_mode_during_a_move_brakes_it(monkeypatch):
    slow_mock(monkeypatch)
    server.connect("mock")
    server.set_speed(1)
    threading.Timer(0.3, fake().protective_stop).start()
    result = call("move_by", dz_cm=-10)
    assert result.is_error and "left Normal mode" in text(result)


# ------------------------------------------------------------------ new: waypoints
def test_waypoints_are_saved_listed_and_visited():
    server.connect("mock")
    saved = server.save_waypoint("above_cube")
    assert saved["tcp_mm"] == HOME_MM and saved["backend"] == "mock"
    ok("move_by", dx_cm=-10, dz_cm=-5)
    listing = server.list_waypoints()["waypoints"]["above_cube"]
    assert listing["reachable_now"] is True and listing["distance_cm"] == pytest.approx(11.2, abs=0.1)
    state = ok("go_to_waypoint", name="above_cube")
    assert state["tcp_mm"] == HOME_MM and state["waypoint"] == "above_cube"
    stored = json.load(open(os.environ["ROBOT_MCP_WAYPOINTS"], encoding="utf-8"))
    assert list(stored) == ["above_cube"] and len(stored["above_cube"]["pose"]) == 6
    assert server.delete_waypoint("above_cube")["left"] == []
    result = call("go_to_waypoint", name="above_cube")
    assert result.is_error and "no waypoint called 'above_cube'" in text(result)


def test_a_waypoint_restores_the_orientation_too():
    server.connect("mock")
    server.save_waypoint("straight")
    q = list(HOME_Q)
    q[5] += 1.0                                                    # turn the last wrist joint 57 degrees
    fake().moveJ(q, 0.5, 0.5)
    ok("go_to_waypoint", name="straight")
    pose = fake().getActualTCPPose()
    assert server._turn_deg(pose[3:6], json.load(open(os.environ["ROBOT_MCP_WAYPOINTS"]))["straight"]["pose"][3:6]) < 0.5


def test_waypoints_that_are_not_safe_to_visit_are_refused():
    server.connect("mock")
    server.save_waypoint("home_pose")
    q = list(HOME_Q)
    q[5] += 2.0                                                    # 115 degrees: too much turning in one move
    fake().moveJ(q, 0.5, 0.5)
    turned = call("go_to_waypoint", name="home_pose")
    assert turned.is_error and "turn 115 degrees" in text(turned)
    fake().moveJ(list(HOME_Q), 0.5, 0.5)
    server.set_tool(10)
    tool = call("go_to_waypoint", name="home_pose")
    assert tool.is_error and "set_tool(0) first" in text(tool)
    server.set_tool(0)
    server._session["robot"].name = "real"
    real = call("go_to_waypoint", name="home_pose")
    assert real.is_error and "saved on mock" in text(real)
    assert not call("save_waypoint", name="no spaces please").structured_content


def test_bad_waypoint_names_are_refused():
    result = call("save_waypoint", name="../../etc/passwd")
    assert result.is_error and "letters, digits" in text(result)


# ------------------------------------------------------------------ new: touch down
def test_touch_down_stops_when_the_tool_feels_the_table():
    server.connect("mock")
    server.set_tool(20)
    server.set_box([-400, 100], [-700, -300], [-20, 700])
    fake().table_z = 0.012                                         # the fake table is 12 mm above the base plate
    state = ok("touch_down", max_cm=30, newtons=10)
    assert state["contact_z_mm"] == 12 and state["tcp_mm"][2] == 12
    assert "felt it: 30 N at z = 12 mm" in state["log"]
    assert "zeroFtSensor" in [c[0] for c in fake().calls]


def test_touch_down_never_goes_below_the_box_floor():
    server.connect("mock")
    result = call("touch_down", max_cm=30)                         # floor at 100 mm, the table is far below
    assert result.is_error and "felt nothing" in text(result)
    assert server.get_state()["tcp_mm"][2] == 189                  # 489 - 30 cm, inside the box
    result = call("touch_down", max_cm=10)
    assert result.is_error and "felt nothing" in text(result)
    assert server.get_state()["tcp_mm"][2] == 100                  # stopped at the floor, not 89


# ------------------------------------------------------------------ new: the camera
class FakeFrame:
    shape = (720, 1280, 3)


class FakeCapture:
    def __init__(self, index):
        self.index, self.released = index, False

    def isOpened(self):
        return self.index == 0

    def read(self):
        return True, FakeFrame()

    def release(self):
        self.released = True


class FakeCv2:
    IMWRITE_JPEG_QUALITY = 1

    def __init__(self):
        self.sizes = []

    def VideoCapture(self, index):                                 # noqa: N802 - OpenCV's name
        return FakeCapture(index)

    def resize(self, frame, size):
        self.sizes.append(size)
        return frame

    def imencode(self, ext, frame, params):
        class Buf:
            def tobytes(self):
                return b"\xff\xd8fake-jpeg"
        return True, Buf()


def test_look_returns_a_photo(monkeypatch):
    cv2 = FakeCv2()
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    result = call("look", camera=0, width=640)
    assert not result.is_error, text(result)
    image = result.content[0]
    assert image.type == "image" and image.mime_type == "image/jpeg"
    assert base64.b64decode(image.data) == b"\xff\xd8fake-jpeg"
    assert cv2.sizes == [(640, 360)]                               # scaled down, same shape


def test_look_explains_a_missing_camera_or_opencv(monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", FakeCv2())
    result = call("look", camera=3)
    assert result.is_error and "camera 3 did not open" in text(result)
    monkeypatch.setitem(sys.modules, "cv2", None)
    result = call("look")
    assert result.is_error and "opencv-python" in text(result)


# ------------------------------------------------------------------ new: frozen readings
def frozen_clock_after(monkeypatch, seconds):
    """Give the fake robot a controller clock that stops `seconds` from now, like ur_rtde's
    receive feed did on the lab arm (the mock has no clock of its own, so the check skips it)."""
    start = time.monotonic()
    monkeypatch.setattr(fake(), "getTimestamp", lambda: min(time.monotonic() - start, seconds), raising=False)


def test_frozen_readings_are_reconnected_once_then_refused(monkeypatch):
    server.connect("mock")
    frozen_clock_after(monkeypatch, 0)
    result = call("get_state")
    assert result.is_error and "readings stopped updating" in text(result) and "reconnecting them" in text(result)
    assert "reconnect" in [c[0] for c in fake().calls]
    for name, args in [("move_by", {"dz_cm": 1}), ("save_waypoint", {"name": "here"}), ("gripper", {"close": True})]:
        result = call(name, **args)
        assert result.is_error and "readings stopped updating" in text(result), name
    assert not fake().moves()


def test_readings_that_come_back_after_the_reconnect_are_used(monkeypatch):
    server.connect("mock")
    frozen_clock_after(monkeypatch, 0)
    real_reconnect = fake().reconnect

    def reconnect():
        frozen_clock_after(monkeypatch, 1e9)                       # live again
        return real_reconnect()
    monkeypatch.setattr(fake(), "reconnect", reconnect)
    state = ok("get_state")
    assert any("reconnecting them" in line for line in state["log"]) and state["tcp_mm"] == HOME_MM


def test_readings_that_freeze_during_a_move_brake_it(monkeypatch):
    slow_mock(monkeypatch)
    server.connect("mock")
    server.set_speed(1)
    frozen_clock_after(monkeypatch, 0.2)
    result = call("move_by", dz_cm=-10)
    assert result.is_error and "stopped updating during the move" in text(result)
    assert fake().calls[-1][0] == "stopL"
    monkeypatch.delattr(fake(), "getTimestamp")
    assert HOME_MM[2] - 100 < server.get_state()["tcp_mm"][2] < HOME_MM[2] - 2   # braked part of the way


# ------------------------------------------------------------------ new: gripper
def test_the_fake_robot_remembers_the_gripper():
    assert server.get_state()["gripper"] == "unknown"
    assert ok("gripper", close=True)["gripper"] == "closed"
    assert ok("gripper", close=False)["gripper"] == "open"
    fake().protective_stop()
    result = call("gripper", close=True)
    assert result.is_error and "Normal mode" in text(result)
    server.connect("mock")
    assert server.get_state()["gripper"] == "unknown"              # a new connection knows nothing


def test_the_gripper_sets_the_same_three_outputs_as_week_4(monkeypatch):
    class FakeIO:
        made = []

        def __init__(self, ip):
            self.ip, self.outputs, self.disconnected = ip, [], False
            FakeIO.made.append(self)

        def setStandardDigitalOut(self, n, value):                 # noqa: N802 - ur_rtde's names
            self.outputs.append(("DO", n, value))
            return True

        def setToolDigitalOut(self, n, value):                     # noqa: N802
            self.outputs.append(("tool DO", n, value))
            return True

        def disconnect(self):
            self.disconnected = True
    monkeypatch.setitem(sys.modules, "rtde_io", types.SimpleNamespace(RTDEIOInterface=FakeIO))
    monkeypatch.setattr(server, "GRIP_S", 0)
    server.connect("mock")
    robot = server._session["robot"]
    monkeypatch.setattr(robot, "name", "ursim")                    # take the path a real controller takes
    monkeypatch.setattr(robot._r, "ip", "10.0.0.7")
    assert ok("gripper", close=True)["gripper"] == "closed"
    io = FakeIO.made[-1]
    assert io.ip == "10.0.0.7" and io.disconnected
    assert io.outputs == [("DO", 0, True), ("DO", 2, True), ("tool DO", 0, True)]
    ok("gripper", close=False)
    assert FakeIO.made[-1].outputs == [("DO", 0, False), ("DO", 2, False), ("tool DO", 0, False)]
