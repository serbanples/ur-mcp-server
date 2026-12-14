"""An MCP server so Claude (or any MCP client) can drive the course robot directly.

    .venv/bin/python mcp_server/robot_mcp.py        # speaks MCP over stdin/stdout

Every move gets the same four checks the students' programs get (common/easy.py): safe?
send. accepted? really there? On top of that this server:

  * connects only when a tool first needs it, never on import;
  * always has a box: it is set on connect and no tool can remove it;
  * refuses the real arm unless the server was started with ROBOT_MCP_ALLOW_REAL=1,
    and there caps the speed at 10 cm/s and lets the box only shrink;
  * refuses any single move longer than 30 cm, or turning the tool more than 90 degrees;
  * WATCHES every move while it runs: stop() brakes a move in progress, and so does
    cancelling the tool call (Esc in Claude Code); a move that leaves Normal mode or
    takes far too long is braked too;
  * trusts no frozen readings: the controller's clock must keep moving, before every
    tool and during every move, or the arm is braked and the tool reports STOPPED.

Environment:
    ROBOT_MCP_BACKEND      backend for the first tool call: auto (default), mock, ursim
    ROBOT_MCP_ALLOW_REAL   1 to allow connect(backend="real")
    ROBOT_MCP_WAYPOINTS    file for saved waypoints (default mcp_server/waypoints.json)
"""
import contextlib
import io
import json
import math
import os
import re
import sys
import threading
import time
from datetime import datetime, timezone
from typing import Any, Literal

import anyio
import anyio.to_thread

HERE = os.path.dirname(os.path.abspath(__file__))
COURSE = os.path.abspath(os.path.join(HERE, ".."))
if COURSE not in sys.path:
    sys.path.insert(0, COURSE)

from mcp.server.mcpserver import MCPServer                       # noqa: E402
from mcp.server.mcpserver.exceptions import ToolError            # noqa: E402
from mcp.server.mcpserver.utilities.types import Image           # noqa: E402
from mcp_types import ToolAnnotations                            # noqa: E402

from common import robot_io                                      # noqa: E402
from common.easy import ACCEL, EasyRobot                         # noqa: E402
from common.mock_robot import HOME_Q, matrix_from_rotvec         # noqa: E402

# The week 3 box and the week 4 window speed: the same defaults the students use.
DEFAULT_BOX_MM = {"x": (-400, 100), "y": (-700, -300), "z": (100, 700)}
DEFAULT_SPEED_CM_S = 5
MAX_SPEED_CM_S = {"mock": 25, "ursim": 25, "real": 10}
MAX_MOVE_CM = 30
MAX_TURN_DEG = 90
LEVER_M = 0.1                                   # orientation counts as a point 10 cm along the tool: 1 degree = 1.7 mm
BRAKE = 2.0                                     # m/s^2 (stopL) and rad/s^2 (stopJ), like easy.stop()
POLL_S = {"mock": 0.001, "ursim": 0.008, "real": 0.008}   # how often a running move is watched
SETTLE_S = {"mock": 0.02, "ursim": 0.3, "real": 0.3}      # standing still this long = the move is over
STALE_S = 0.5                                   # the controller reports every 2-8 ms; nothing new for this long = frozen
GRIP_S = 0.6                                    # the RG2 needs about half a second to close or open

READ_ONLY = ToolAnnotations(read_only_hint=True)

mcp = MCPServer(
    "ur-robot",
    instructions=(
        "Drives a Universal Robots arm (a fake robot, the URSim simulator, or a real arm). "
        "Positions are millimetres from the robot base, like the pendant shows; relative moves "
        "and speeds are in centimetres. Every move is checked against a workspace box before it "
        "is sent, watched while it runs and checked again after it arrives; a refused or braked "
        "move returns an error that starts with STOPPED and says why. Call get_state first. "
        "Use save_waypoint to name positions you will come back to, and look to see the workspace "
        "through a camera."
    ),
)

_session = {"robot": None, "tool_cm": 0.0, "gripper": "unknown"}
_busy = threading.Lock()          # one robot tool at a time: tools run on worker threads, the robot is not thread-safe
_stops = [0]                      # stop() increments it; every running move watches it
_tls = threading.local()          # per worker thread: the print buffer and the cancel token of the running tool


# ---------------------------------------------------------------- printing and errors
class _ThreadStdout(io.TextIOBase):
    """sys.stdout stand-in: a thread running a tool prints into its own buffer, everyone else
    prints where stdout went before. Two tools at once (a move and a stop) keep their logs apart."""

    def __init__(self, fallback):
        self.fallback = fallback

    def writable(self):
        return True

    def write(self, text):
        buf = getattr(_tls, "buf", None)
        return (buf if buf is not None else self.fallback).write(text)

    def flush(self):
        if getattr(_tls, "buf", None) is None:
            self.fallback.flush()


@contextlib.contextmanager
def _capture():
    if not isinstance(sys.stdout, _ThreadStdout):
        sys.stdout = _ThreadStdout(sys.stdout)
    _tls.buf = io.StringIO()
    try:
        yield _tls.buf
    finally:
        _tls.buf = None


def _call(fn, exclusive=True, token=None):
    """Run one tool body: robot tools one at a time, prints captured as `log`, failures as ToolError."""
    _tls.token = token
    with _capture() as buf, (_busy if exclusive else contextlib.nullcontext()):
        try:
            result = fn()
        except ToolError as error:
            raise ToolError(_with_log(buf, str(error))) from error
        except Exception as error:                               # noqa: BLE001 - the model must see why
            text = str(error) if isinstance(error, RuntimeError) else "%s: %s" % (type(error).__name__, error)
            raise ToolError(_with_log(buf, text)) from error
    out = {"log": _lines(buf)}
    out.update(result or {})
    return out


async def _motion(fn):
    """Run a moving tool on a worker thread. If the call is cancelled (Esc in Claude Code),
    the move it started is braked: its watch loop sees the token within one poll."""
    token = threading.Event()
    try:
        return await anyio.to_thread.run_sync(lambda: _call(fn, token=token), abandon_on_cancel=True)
    except anyio.get_cancelled_exc_class():
        token.set()
        raise


def _lines(buf):
    return [line for line in buf.getvalue().splitlines() if line.strip()]


def _with_log(buf, message):
    lines = _lines(buf)
    return message + ("\nrobot log:\n  " + "\n  ".join(lines) if lines else "")


# ---------------------------------------------------------------- session
def _open(backend, ip=None):
    """Close any old session and connect to `backend`; apply the default box and speed."""
    backend = (backend or "auto").lower()
    if backend not in ("auto", "mock", "ursim", "real"):
        raise ToolError("backend must be auto, mock, ursim or real - got %r" % backend)
    if backend == "auto":
        backend = "ursim" if robot_io.simulator_is_running() else "mock"
    if backend == "real":
        if os.environ.get("ROBOT_MCP_ALLOW_REAL") != "1":
            raise ToolError("STOPPED: the real arm is disabled. Restart the MCP server with "
                            "ROBOT_MCP_ALLOW_REAL=1 to allow it.")
        if not ip:
            raise ToolError("STOPPED: the real arm needs its IP address")
    _close()
    try:
        inner = robot_io.connect(backend=backend, ip=ip)
    except ImportError as error:
        raise ToolError("cannot reach %s: the ur_rtde package is not installed (%s). "
                        "connect(backend='mock') works without it." % (backend, error))
    robot = EasyRobot(inner)
    robot.set_box(**{axis: DEFAULT_BOX_MM[axis] for axis in "xyz"})
    robot.speed(DEFAULT_SPEED_CM_S)
    _session.update(robot=robot, tool_cm=0.0, gripper="unknown")
    _check_feed(robot)
    return robot


def _close():
    robot = _session["robot"]
    _session.update(robot=None, tool_cm=0.0, gripper="unknown")
    if robot is not None:
        robot.close()


def _robot():
    """The connected robot, with live readings; the first call connects to ROBOT_MCP_BACKEND (default auto)."""
    if _session["robot"] is None:
        return _open(os.environ.get("ROBOT_MCP_BACKEND", "auto"))
    _check_feed(_session["robot"])
    return _session["robot"]


def _clock(robot):
    """The controller's own clock in the latest reading, or None for a backend without one (the mock)."""
    get = getattr(robot._r.receive, "getTimestamp", None)
    return None if get is None else get()


def _check_feed(robot):
    """Raise STOPPED unless the readings are live: the controller's clock must move on.

    ur_rtde's receive side can stop updating without any error. Every reading then repeats the
    last one, so the box, Normal mode and "arrived" are all judged on an old pose. It happened on
    the lab arm: the feed froze half way down a move, the arm went on and arrived, and the server
    kept reporting the old point and timed out every move after it. Reconnects once before giving up.
    """
    if _clock(robot) is None:
        return
    for attempt in (1, 2):
        first, t0 = _clock(robot), time.monotonic()
        while time.monotonic() - t0 < STALE_S:
            time.sleep(0.005)
            if _clock(robot) != first:
                return
        if attempt == 1:
            print("the robot's readings stopped updating; reconnecting them")
            with contextlib.suppress(Exception):
                robot._r.receive.reconnect()
    raise RuntimeError("STOPPED: the robot's readings stopped updating, so its position and safety are unknown. "
                       "Check the arm on the pendant, then call connect again.")


def _state(robot):
    return {
        "backend": robot.name,
        "ip": robot._r.ip,
        "safety_ok": robot.is_safe(),
        "tcp_mm": robot.position_mm(),
        "joints_deg": robot.joints_deg(),
        "box_mm": {axis: [round(lo * 1000), round(hi * 1000)] for axis, (lo, hi) in robot._box.limits.items()},
        "speed_cm_s": round(robot._speed * 100, 1),
        "tolerance_mm": round(robot._tol * 1000, 1),
        "tool_cm": _session["tool_cm"],
        "gripper": _session["gripper"],
        "max_speed_cm_s": MAX_SPEED_CM_S[robot.name],
        "max_move_cm": MAX_MOVE_CM,
    }


# ---------------------------------------------------------------- geometry
def _dist_m(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def _distance_cm(a_mm, b_mm):
    return _dist_m(a_mm, b_mm) / 10.0


def _mm(pose):
    return [round(v * 1000) for v in pose[:3]]


def _turn_deg(rotvec_a, rotvec_b):
    """The angle between two tool orientations, in degrees."""
    a, b = matrix_from_rotvec(rotvec_a), matrix_from_rotvec(rotvec_b)
    trace = sum(a[k][i] * b[k][i] for i in range(3) for k in range(3))      # trace(a^T b)
    return math.degrees(math.acos(max(-1.0, min(1.0, (trace - 1.0) / 2.0))))


def _pose_off(pose, target):
    """How far a pose is from a target, position AND orientation, in metres: a turn counts as the
    distance a point LEVER_M along the tool would be off. Without it, a move that only turns the
    wrist would count as arrived before it even started."""
    return max(_dist_m(pose, target), math.radians(_turn_deg(pose[3:6], target[3:6])) * LEVER_M)


def _not_too_far(a_mm, b_mm, what="the move"):
    d = _distance_cm(a_mm, b_mm)
    if d > MAX_MOVE_CM:
        raise ToolError("STOPPED: %s is %.1f cm long; a single move may go at most %d cm. "
                        "Split it into shorter moves." % (what, d, MAX_MOVE_CM))


# ---------------------------------------------------------------- watching a move
def _halted(stops_at_start):
    token = getattr(_tls, "token", None)
    if token is not None and token.is_set():
        return "the call was cancelled"
    if _stops[0] != stops_at_start:
        return "stop was called"
    return None


def _speed(robot, kind):
    """(speed, moving above, still below): joint speed for joint moves, tool speed for straight ones."""
    receive = robot._r.receive
    if kind == "J" and hasattr(receive, "getActualQd"):
        return math.sqrt(sum(v * v for v in receive.getActualQd())), 0.01, 0.005
    v = receive.getActualTCPSpeed()
    linear = math.sqrt(sum(c * c for c in v[:3]))
    turning = math.sqrt(sum(c * c for c in v[3:6])) * LEVER_M    # a wrist turning in place is still moving
    return max(linear, turning), 0.001, 0.0005


def _brake(robot, kind, wait=True):
    with robot._r.lock:
        if kind == "J":
            robot._r.control.stopJ(BRAKE)
        else:
            robot._r.control.stopL(BRAKE)
    t0 = time.monotonic()
    while wait and _speed(robot, kind)[0] > _speed(robot, kind)[2] and time.monotonic() - t0 < 3.0:
        time.sleep(POLL_S[robot.name])


def _watch(robot, send, off, tol, kind, expected_s, until=None):
    """Start a move with send() (it must be asynchronous) and watch it until the arm stands still.

    Brakes and raises STOPPED when stop() is called, the call is cancelled, the readings freeze,
    the robot leaves Normal mode or the move takes much longer than expected. until(): optional,
    True ends the move early on purpose (braked, no error). Returns (offset from the target,
    ended by until).
    """
    stops_at_start = _stops[0]
    why = _halted(stops_at_start)
    if why:
        raise RuntimeError("STOPPED: %s before the move started" % why)
    robot._last = kind                                   # so stop() brakes the right way
    with robot._r.lock:
        ok = send()
    if not ok:
        raise RuntimeError("STOPPED: the robot refused the move")
    t0 = time.monotonic()
    deadline = t0 + 2 * expected_s + 5.0
    poll, settle = POLL_S[robot.name], SETTLE_S[robot.name]
    moved, still_since = False, None
    clock, clock_at = _clock(robot), t0
    while True:
        speed, moving_above, still_below = _speed(robot, kind)
        now = time.monotonic()
        why = _halted(stops_at_start)
        if why is None and clock is not None:            # every check below is only as good as the readings
            latest = _clock(robot)
            if latest != clock:
                clock, clock_at = latest, now
            elif now - clock_at > STALE_S:
                _brake(robot, kind, wait=False)          # waiting for "standing still" means trusting the readings
                raise RuntimeError("STOPPED: the robot's readings stopped updating during the move, so the arm "
                                   "cannot be seen. It was told to brake; check where it is on the pendant, "
                                   "then call connect again.")
        if why is None and not robot.is_safe():
            why = "the robot left Normal mode"
        if why is None and now > deadline:
            why = "the move took more than %.0f s" % (deadline - t0)
        if why:
            _brake(robot, kind)
            raise RuntimeError("STOPPED: %s; the arm was braked at %s mm" % (why, robot.position_mm()))
        if until is not None and until():
            _brake(robot, kind)
            return off(), True
        if speed > moving_above:
            moved, still_since = True, None
        elif speed < still_below:
            still_since = still_since or now
            if off() <= tol or ((moved or now - t0 > 0.5) and now - still_since >= settle):
                return off(), False
        time.sleep(poll)


def _linear(robot, target, label=None):
    """Straight move to a 6D pose: safe? inside the box? send, watch, really there?"""
    robot._must_be_safe()
    ok, why = robot._box.check(target)
    if not ok:
        raise RuntimeError("STOPPED: %s is outside the box: %s" % (_mm(target), why))
    if label is not None:
        print("moving to", label, "mm")
    here = robot._r.receive.getActualTCPPose()
    final, _ = _watch(robot, lambda: robot._r.control.moveL(list(target), robot._speed, ACCEL, True),
                      lambda: _pose_off(robot._r.receive.getActualTCPPose(), target), robot._tol, "L",
                      _dist_m(here, target) / robot._speed + 2 * robot._speed / ACCEL
                      + math.radians(_turn_deg(here[3:6], target[3:6])) / 0.5 + 1)
    if final > robot._tol:
        now = robot._r.receive.getActualTCPPose()
        raise RuntimeError("STOPPED: did not arrive, %.1f mm away and turned %.1f degrees off"
                           % (_dist_m(now, target) * 1000, _turn_deg(now[3:6], target[3:6])))
    if label is not None:
        print("arrived: %.1f mm from the target" % (final * 1000))


def _pose_at(robot, x_mm, y_mm, z_mm):
    pose = robot._r.receive.getActualTCPPose()
    pose[0], pose[1], pose[2] = x_mm / 1000.0, y_mm / 1000.0, z_mm / 1000.0
    return pose


# ---------------------------------------------------------------- tools: eyes
@mcp.tool(annotations=READ_ONLY)
def get_state() -> dict[str, Any]:
    """Where the robot is and how it is set up.

    Returns the backend (mock, ursim or real), whether it is in Normal safety mode, the
    tool tip position in mm from the base, the joint angles in degrees, the workspace box
    in mm, speed in cm/s, tolerance in mm and tool length in cm. Connects on first use.
    """
    return _call(lambda: _state(_robot()))


@mcp.tool(annotations=READ_ONLY)
def look(camera: int = 0, width: int = 960) -> Image:
    """Take a photo with a camera on this PC and return it, so you can SEE the workspace:
    the cube, the gripper, the table. camera is the device index (0, 1, 2 ...); width is the
    picture width in pixels (160 to 1920). Needs the opencv-python package. Moves nothing.
    """
    try:
        import cv2
    except ImportError:
        raise ToolError("the camera needs OpenCV: uv pip install --python .venv opencv-python")
    width = max(160, min(1920, width))
    cap = cv2.VideoCapture(camera)
    try:
        if not cap.isOpened():
            raise ToolError("camera %d did not open. Try camera=1 or 2. On macOS the app running Claude Code "
                            "needs Camera permission (System Settings > Privacy & Security > Camera)." % camera)
        frame = None
        for _ in range(5):                       # the first frames are dark while auto-exposure settles
            ok, picture = cap.read()
            if ok:
                frame = picture
        if frame is None:
            raise ToolError("camera %d opened but gave no picture" % camera)
    finally:
        cap.release()
    h, w = frame.shape[:2]
    if w > width:
        frame = cv2.resize(frame, (width, round(h * width / w)))
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        raise ToolError("could not encode the picture")
    return Image(data=jpg.tobytes(), format="jpeg")


# ---------------------------------------------------------------- tools: connection
@mcp.tool()
def connect(backend: Literal["auto", "mock", "ursim", "real"] = "auto", ip: str | None = None) -> dict[str, Any]:
    """Connect to a robot, closing any previous connection first.

    backend: auto = the URSim simulator if it is running on this PC, otherwise the fake robot;
    mock = the fake robot (nothing moves, nothing needs installing); ursim = the simulator
    (ip defaults to 127.0.0.1); real = a real arm, only when the server was started with
    ROBOT_MCP_ALLOW_REAL=1, and ip is required.
    Every connection starts with the course box (x -400..100, y -700..-300, z 100..700 mm)
    and 5 cm/s. Returns the state, like get_state.
    """
    return _call(lambda: _state(_open(backend, ip)))


@mcp.tool()
def disconnect() -> dict[str, Any]:
    """Stop the control program on the robot and disconnect. The next tool call reconnects."""
    def body():
        was = _session["robot"].name if _session["robot"] is not None else None
        _close()
        return {"disconnected": was}
    return _call(body)


# ---------------------------------------------------------------- tools: settings
def _pair(name, value):
    if len(value) != 2 or not value[0] < value[1]:
        raise ToolError("STOPPED: %s must be [low, high] with low < high - got %s" % (name, list(value)))
    return float(value[0]), float(value[1])


@mcp.tool()
def set_box(x_mm: list[float], y_mm: list[float], z_mm: list[float]) -> dict[str, Any]:
    """Set where the tool tip MAY go: each axis as [low, high] in mm from the robot base.

    Every move is checked against this box before anything is sent. There is always a box;
    on the real arm a new box must fit inside the course box (x -400..100, y -700..-300,
    z 100..700 mm).
    """
    def body():
        robot = _robot()
        box = {"x": _pair("x_mm", x_mm), "y": _pair("y_mm", y_mm), "z": _pair("z_mm", z_mm)}
        if robot.name == "real":
            for axis, (lo, hi) in box.items():
                d_lo, d_hi = DEFAULT_BOX_MM[axis]
                if lo < d_lo or hi > d_hi:
                    raise ToolError("STOPPED: on the real arm the box may only shrink; %s must stay inside "
                                    "[%d, %d] mm" % (axis, d_lo, d_hi))
        robot.set_box(**box)
        return _state(robot)
    return _call(body)


@mcp.tool()
def set_speed(cm_per_s: float) -> dict[str, Any]:
    """Speed of straight moves in cm/s. At most 25 on the fake robot and URSim, 10 on the real arm."""
    def body():
        robot = _robot()
        cap = MAX_SPEED_CM_S[robot.name]
        if cm_per_s > cap:
            raise ToolError("STOPPED: speed must be at most %d cm/s on %s" % (cap, robot.name))
        robot.speed(cm_per_s)
        return _state(robot)
    return _call(body)


@mcp.tool()
def set_tolerance(mm: float) -> dict[str, Any]:
    """How exact a move must be (0.1 to 20 mm): it counts as arrived within this distance of the target."""
    def body():
        robot = _robot()
        robot.tolerance(mm)
        return _state(robot)
    return _call(body)


@mcp.tool()
def set_tool(cm: float) -> dict[str, Any]:
    """Tell the robot how long its tool is (flange to tip, 0 to 30 cm), and check it listened.

    After this, every position is the position of the tool TIP. The robot is asked to apply
    the length and the reported tip must really move by that much; if it does not, this fails.
    """
    def body():
        if not 0 <= cm <= 30:
            raise ToolError("STOPPED: tool length must be between 0 and 30 cm")
        robot = _robot()
        robot.set_tool(cm)
        _session["tool_cm"] = cm
        return _state(robot)
    return _call(body)


@mcp.tool(annotations=READ_ONLY)
def check_point(x_mm: float, y_mm: float, z_mm: float) -> dict[str, Any]:
    """Would a move_to this point be allowed? Checks the box and the 30 cm single-move limit. Moves nothing."""
    def body():
        robot = _robot()
        ok, why = robot._box.check([x_mm / 1000.0, y_mm / 1000.0, z_mm / 1000.0])
        distance_cm = _distance_cm(robot.position_mm(), [x_mm, y_mm, z_mm])
        if ok and distance_cm > MAX_MOVE_CM:
            ok, why = False, "%.1f cm from the tool, more than the %d cm a single move may go" % (distance_cm, MAX_MOVE_CM)
        return {"allowed": ok, "reason": why, "distance_cm": round(distance_cm, 1)}
    return _call(body)


# ---------------------------------------------------------------- tools: motion
# Every move is started asynchronously and watched until the arm stands still, so stop()
# (called while a move runs) and cancelling the call both brake it. On a real arm the
# pendant's emergency stop is still the stop you rely on.

@mcp.tool()
async def home() -> dict[str, Any]:
    """Joint move to the home pose (all joints -90/-90/-90/-90/90/0 degrees), then check it got there."""
    def body():
        robot = _robot()
        robot._must_be_safe()
        q0 = robot._r.receive.getActualQ()

        def off():
            return max(abs(a - b) for a, b in zip(robot._r.receive.getActualQ(), HOME_Q))
        final, _ = _watch(robot, lambda: robot._r.control.moveJ(list(HOME_Q), 0.8, 0.8, True), off, 0.01, "J",
                          max(abs(a - b) for a, b in zip(q0, HOME_Q)) / 0.8 + 2)
        if final > 0.01:
            raise RuntimeError("STOPPED: the robot is not at home after the move")
        print("home: joints", robot.joints_deg())
        return _state(robot)
    return await _motion(body)


@mcp.tool()
async def move_by(dx_cm: float = 0, dy_cm: float = 0, dz_cm: float = 0) -> dict[str, Any]:
    """Straight move of the tool tip by this much from where it is now, in cm (at most 30 cm).

    Orientation stays the same. Checked against the box before it is sent, watched while it
    runs (stop() brakes it), and checked again after: it fails if the tool did not arrive
    within the tolerance.
    """
    def body():
        robot = _robot()
        _not_too_far([0, 0, 0], [dx_cm * 10, dy_cm * 10, dz_cm * 10])
        target = robot._r.receive.getActualTCPPose()
        for i, d in enumerate((dx_cm, dy_cm, dz_cm)):
            target[i] += d / 100.0
        _linear(robot, target, label=_mm(target))
        return _state(robot)
    return await _motion(body)


@mcp.tool()
async def move_to(x_mm: float, y_mm: float, z_mm: float) -> dict[str, Any]:
    """Straight move of the tool tip to a point in mm from the robot base, like the pendant shows.

    Orientation stays the same. The point must be inside the box and at most 30 cm away;
    use check_point first if unsure. Fails if the tool did not arrive within the tolerance.
    """
    def body():
        robot = _robot()
        _not_too_far(robot.position_mm(), [x_mm, y_mm, z_mm])
        _linear(robot, _pose_at(robot, x_mm, y_mm, z_mm), label=[x_mm, y_mm, z_mm])
        return _state(robot)
    return await _motion(body)


@mcp.tool()
async def move_path(points_mm: list[list[float]], blend_cm: float = 2) -> dict[str, Any]:
    """Flow through several points [x, y, z] in mm from the base without stopping at each one.

    blend_cm (0 to 10) is how early the robot may start the next segment, so it rounds the
    corners instead of stopping in them. Every point is checked against the box BEFORE
    anything is sent, every segment must be at most 30 cm, and the whole path goes to the
    robot as one command. Fails if the tool did not arrive at the last point.
    """
    def body():
        robot = _robot()
        for k, p in enumerate(points_mm):
            if len(p) != 3:
                raise ToolError("STOPPED: point %d must be [x, y, z] in mm - got %s" % (k + 1, p))
        if len(points_mm) < 2:
            raise ToolError("STOPPED: a path needs at least two points")
        if not 0 <= blend_cm <= 10:
            raise ToolError("STOPPED: blend must be between 0 and 10 cm")
        robot._must_be_safe()
        here = robot._r.receive.getActualTCPPose()
        rows, prev, length = [], here[:3], 0.0
        for k, (x_mm, y_mm, z_mm) in enumerate(points_mm):
            pose = list(here)
            pose[0], pose[1], pose[2] = x_mm / 1000.0, y_mm / 1000.0, z_mm / 1000.0
            ok, why = robot._box.check(pose)
            if not ok:
                raise RuntimeError("STOPPED: point %d of the path, %s, is outside the box: %s" % (k + 1, [x_mm, y_mm, z_mm], why))
            _not_too_far(_mm(prev), _mm(pose), what="segment %d of the path" % (k + 1))
            seg = _dist_m(prev, pose)
            blend = 0.0 if k == len(points_mm) - 1 else min(blend_cm / 100.0, seg * 0.45)   # as in easy.path
            rows.append(pose + [robot._speed, ACCEL, blend])
            prev, length = pose[:3], length + seg
        print("path: %d points, blend %.0f cm, %.0f cm/s" % (len(points_mm), blend_cm, robot._speed * 100))
        final, _ = _watch(robot, lambda: robot._r.control.moveL(rows, True),
                          lambda: _dist_m(robot._r.receive.getActualTCPPose(), rows[-1]), robot._tol, "L",
                          length / robot._speed + 2 * len(rows) * robot._speed / ACCEL + 1)
        if final > robot._tol:
            raise RuntimeError("STOPPED: did not arrive at the end of the path, %.1f mm away" % (final * 1000))
        print("arrived: %.1f mm from the last point" % (final * 1000))
        return _state(robot)
    return await _motion(body)


@mcp.tool()
async def touch_down(max_cm: float = 10, newtons: float = 10) -> dict[str, Any]:
    """Move straight down at 1 cm/s until the tool FEELS something, then stop. Returns the contact height.

    The wrist force sensor is zeroed first and read while the arm goes down; at `newtons`
    (2 to 50) the arm is braked. It never goes below the box floor or further than max_cm
    (at most 30). Only the real arm can feel: on URSim it reaches the floor and fails.
    """
    def body():
        if not 0 < max_cm <= 30:
            raise ToolError("STOPPED: max_cm must be between 0 and 30")
        if not 2 <= newtons <= 50:
            raise ToolError("STOPPED: newtons must be between 2 and 50")
        robot = _robot()
        robot._must_be_safe()
        start = robot._r.receive.getActualTCPPose()
        bottom = list(start)
        bottom[2] = max(start[2] - max_cm / 100.0, robot._box.limits["z"][0])
        if bottom[2] >= start[2]:
            raise RuntimeError("STOPPED: the tool is already at the box floor")
        print("touching down: %.1f cm at most, stop at %.0f N" % ((start[2] - bottom[2]) * 100, newtons))
        with robot._r.lock:
            robot._r.control.zeroFtSensor()
        force = [0.0]

        def felt():
            force[0] = abs(robot._r.receive.getActualTCPForce()[2])
            return force[0] >= newtons
        _, touched = _watch(robot, lambda: robot._r.control.moveL(bottom, 0.01, 0.25, True),
                            lambda: _dist_m(robot._r.receive.getActualTCPPose(), bottom), 0.0005, "L",
                            (start[2] - bottom[2]) / 0.01 + 2, until=felt)
        if not touched:
            raise RuntimeError("STOPPED: went down %.1f cm and felt nothing" % ((start[2] - bottom[2]) * 100))
        z_mm = robot.position_mm()[2]
        print("felt it: %.0f N at z = %d mm" % (force[0], z_mm))
        return dict(_state(robot), contact_z_mm=z_mm)
    return await _motion(body)


def _set_gripper(robot, close):
    """Standard DO0 and DO2 and tool DO0, all at once, like week 4's apply_gripper: whichever one the
    RG2 (or the digital twin) is wired to gets the command. The fake robot has no gripper."""
    if robot.name == "mock":
        return
    import rtde_io
    io = rtde_io.RTDEIOInterface(robot._r.ip)
    try:
        answers = [io.setStandardDigitalOut(0, close), io.setStandardDigitalOut(2, close),
                   io.setToolDigitalOut(0, close)]
    finally:
        io.disconnect()
    if any(answer is False for answer in answers):
        raise RuntimeError("STOPPED: the robot did not accept the gripper outputs")


@mcp.tool()
def gripper(close: bool) -> dict[str, Any]:
    """Close (close=true) or open (close=false) the RG2 gripper, then wait for the fingers to move.

    Sets standard DO0, DO2 and tool DO0 together, like the week 4 window, so whichever one the
    gripper is wired to gets it. The arm does not move. Needs Normal mode. On the fake robot
    nothing happens, but the state remembers it.
    """
    def body():
        robot = _robot()
        robot._must_be_safe()
        _set_gripper(robot, close)
        if robot.name != "mock":
            time.sleep(GRIP_S)
        _session["gripper"] = "closed" if close else "open"
        print("gripper", _session["gripper"])
        return _state(robot)
    return _call(body)


@mcp.tool()
def stop() -> dict[str, Any]:
    """Brake NOW. Works while another tool is moving the arm: that move is braked and reports STOPPED."""
    def body():
        _stops[0] += 1
        robot = _session["robot"]
        if robot is None:
            return {"note": "not connected: nothing to stop"}
        print(robot.stop())
        return _state(robot)
    return _call(body, exclusive=False)


# ---------------------------------------------------------------- tools: waypoints
_NAME = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


def _waypoints_file():
    return os.environ.get("ROBOT_MCP_WAYPOINTS") or os.path.join(HERE, "waypoints.json")


def _load_waypoints():
    try:
        with open(_waypoints_file(), encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def _store_waypoints(waypoints):
    path = _waypoints_file()
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(waypoints, f, indent=2)
    os.replace(path + ".tmp", path)                 # never a half-written file


def _waypoint(name):
    waypoints = _load_waypoints()
    if name not in waypoints:
        raise ToolError("STOPPED: no waypoint called %r. Saved: %s" % (name, sorted(waypoints) or "none"))
    return waypoints[name]


def _waypoint_problem(robot, wp):
    """Why going to this waypoint now is not allowed, or None."""
    if robot.name == "real" and wp["backend"] != "real":
        return "it was saved on %s; on the real arm only waypoints saved on the real arm are used" % wp["backend"]
    if abs(wp["tool_cm"] - _session["tool_cm"]) > 1e-6:
        return "it was saved with a %g cm tool and the tool is now %g cm: set_tool(%g) first" % (
            wp["tool_cm"], _session["tool_cm"], wp["tool_cm"])
    ok, why = robot._box.check(wp["pose"])
    if not ok:
        return "it is outside the box: " + why
    d = _distance_cm(robot.position_mm(), _mm(wp["pose"]))
    if d > MAX_MOVE_CM:
        return "it is %.1f cm away, more than the %d cm a single move may go" % (d, MAX_MOVE_CM)
    turn = _turn_deg(robot._r.receive.getActualTCPPose()[3:6], wp["pose"][3:6])
    if turn > MAX_TURN_DEG:
        return "the tool would turn %.0f degrees, more than %d" % (turn, MAX_TURN_DEG)
    return None


@mcp.tool()
def save_waypoint(name: str) -> dict[str, Any]:
    """Remember where the tool is now, position AND orientation, under a name like 'above_cube'.

    Saved to a file, so it survives restarts. Saving under an existing name replaces it.
    Names: letters, digits, _ and -, at most 40 characters.
    """
    def body():
        if not _NAME.match(name):
            raise ToolError("STOPPED: a waypoint name is letters, digits, _ and -, at most 40 characters")
        robot = _robot()
        pose = robot._r.receive.getActualTCPPose()
        waypoints = _load_waypoints()
        waypoints[name] = {"pose": [round(v, 6) for v in pose], "tcp_mm": _mm(pose), "tool_cm": _session["tool_cm"],
                           "backend": robot.name, "saved": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        _store_waypoints(waypoints)
        print("saved waypoint %s at %s mm" % (name, _mm(pose)))
        return {"waypoint": name, **waypoints[name]}
    return _call(body)


@mcp.tool(annotations=READ_ONLY)
def list_waypoints() -> dict[str, Any]:
    """The saved waypoints: where each is, how far from the tool now, and whether go_to_waypoint
    would be allowed right now (and if not, why). Moves nothing."""
    def body():
        robot = _robot()
        here = robot.position_mm()
        out = {}
        for name, wp in sorted(_load_waypoints().items()):
            problem = _waypoint_problem(robot, wp)
            out[name] = {"tcp_mm": wp["tcp_mm"], "tool_cm": wp["tool_cm"], "backend": wp["backend"],
                         "distance_cm": round(_distance_cm(here, wp["tcp_mm"]), 1),
                         "reachable_now": problem is None, "why_not": problem or ""}
        return {"waypoints": out}
    return _call(body)


@mcp.tool()
async def go_to_waypoint(name: str) -> dict[str, Any]:
    """Straight move to a saved waypoint, restoring its orientation too.

    Same checks as move_to (box, at most 30 cm), plus: the tool may turn at most 90 degrees,
    the tool length must be the one the waypoint was saved with, and on the real arm only
    waypoints saved on the real arm are used.
    """
    def body():
        robot = _robot()
        wp = _waypoint(name)
        problem = _waypoint_problem(robot, wp)
        if problem:
            raise ToolError("STOPPED: cannot go to %s: %s" % (name, problem))
        _linear(robot, wp["pose"], label=wp["tcp_mm"])
        return dict(_state(robot), waypoint=name)
    return await _motion(body)


@mcp.tool()
def delete_waypoint(name: str) -> dict[str, Any]:
    """Forget a saved waypoint."""
    def body():
        waypoints = _load_waypoints()
        _waypoint(name)
        del waypoints[name]
        _store_waypoints(waypoints)
        return {"deleted": name, "left": sorted(waypoints)}
    return _call(body)


if __name__ == "__main__":
    mcp.run()
