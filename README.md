# ur-mcp-server

An [MCP](https://modelcontextprotocol.io) server that lets Claude (or any MCP client) drive a Universal Robots arm:
a built-in fake robot, the URSim simulator, or a real UR5e. Every move is checked against a workspace box before it is
sent, watched while it runs, and checked again after it arrives.

It was written for the "Robots Programming and AI" course, in the course repository
[`makeouthill9/course`](https://github.com/makeouthill9/course) (branch `mcp-start`), and is published here with the
owner's permission. This repository holds only the MCP server and the robot library it needs.

## Safety

- It connects only when a tool first needs it, never on import.
- There is always a workspace box: it is set on connect, and no tool can remove it.
- The real arm is refused unless the server was started with `ROBOT_MCP_ALLOW_REAL=1`. On the real arm the speed is
  capped at 10 cm/s and the box can only shrink.
- Any single move longer than 30 cm, or a tool turn of more than 90 degrees, is refused.
- Every move is watched while it runs. `stop()` brakes a move in progress, and so does cancelling the tool call (Esc in
  Claude Code). A move that leaves Normal mode or takes far too long is braked too.
- No frozen readings are trusted: the controller's clock must keep moving, before every tool and during every move, or
  the arm is braked and the tool reports `STOPPED`.

A refused or braked move returns an error that starts with `STOPPED` and says why.

## Tools

| Tool | What it does |
|---|---|
| `connect(backend, ip)` / `disconnect()` | `auto` (URSim if it is running here, else the fake robot), `mock`, `ursim` or `real` |
| `get_state()` | Backend, safety mode, tool tip position (mm), joints (degrees), the box, speed, tool and gripper |
| `set_box`, `set_speed`, `set_tolerance`, `set_tool` | Workspace box (mm), straight-move speed (cm/s), arrival tolerance (mm), tool length (cm) |
| `check_point(x, y, z)` | Whether a `move_to` there would be allowed (the box and the 30 cm limit), without moving |
| `home()`, `move_to(x, y, z)`, `move_by(dx, dy, dz)`, `move_path(points, blend)` | Moves, in mm from the base (absolute) or cm (relative) |
| `touch_down(max_cm, newtons)` | Moves straight down until the wrist force sensor feels contact, then returns the contact height |
| `gripper(close)` | Opens or closes the RG2 gripper |
| `stop()` | Brakes the arm now |
| `save_waypoint`, `list_waypoints`, `go_to_waypoint`, `delete_waypoint` | Named positions, kept in `mcp_server/waypoints.json` |
| `look(camera, width)` | A photo from a camera on this PC, so the model can see the workspace (needs OpenCV) |

## Set up

```sh
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest          # 66 tests, all against the fake robot
```

Add it to Claude Code (it speaks MCP over stdin/stdout):

```sh
claude mcp add ur-robot -- /absolute/path/to/.venv/bin/python /absolute/path/to/mcp_server/robot_mcp.py
```

To use the simulator instead of the fake robot, start URSim in Docker with `python tools/start_sim.py` (`stop` to stop
it), open the pendant at http://localhost:6080/vnc.html and power the arm on.

## Environment

| Variable | Meaning |
|---|---|
| `ROBOT_MCP_BACKEND` | Backend for the first tool call: `auto` (default), `mock` or `ursim` |
| `ROBOT_MCP_ALLOW_REAL` | `1` to allow `connect(backend="real")` |
| `ROBOT_MCP_WAYPOINTS` | File for saved waypoints (default `mcp_server/waypoints.json`) |

## Layout

```
mcp_server/robot_mcp.py      the MCP server
mcp_server/test_robot_mcp.py its tests, including a real MCP client over stdio
common/                      the robot library: connect (mock, URSim, real over RTDE), the safety box,
                             the fake robot with forward kinematics, and the checked "easy" moves
tools/start_sim.py           starts URSim in Docker
```

## License

[MIT](LICENSE).
