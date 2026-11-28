"""State, motion, gripper, force, health: the Franka API's robot endpoints for the UR (6 joints, RG6 / 2F-85)."""
import functools
import hashlib
import json
import logging
import math
import os
import re
import time

import numpy as np
import yaml
from flask import Blueprint, jsonify, request

import geom
from ctx import C
from errors import ApiError, err
from gripper import OUTCOME_STATUS, grasp_verdict
import joint_path as JP
from motion import ROBOT_MODE_NAMES, SAFETY_NAMES, _dur, decode_error, joint_travel, traj_points

bp = Blueprint("robot", __name__)
log = logging.getLogger("ur_rest_api")


# ------------------------------------------------------------------ helpers

def busy():
    return jsonify({"error": "Robot is busy", "activity": activity()}), 409


ACTIVITY = {"/control/gripper_open": "Opening gripper", "/control/gripper_close": "Closing gripper",
            "/control/gripper_open_force": "Moving gripper", "/control/go_to_gripper_state": "Moving gripper",
            "/control/gripper_grasp": "Grasping", "/control/gripper_homing": "Opening gripper",
            "/control/plan_cartesian_path": "Moving arm", "/control/plan_joint_path": "Moving arm",
            "/control/goto_joints": "Moving arm", "/control/goto_pose": "Moving to saved pose", "/control/rotate_tcp": "Rotating tool", "/control/home": "Moving home",
            "/control/nudge_joint": "Moving a joint", "/control/resume": "Resuming the move",
            "/gripper/model": "Switching the gripper model"}


def activity():
    """What is running now, for /health and the 409 answer; None when idle."""
    a = C.activity
    if a is None:
        return None
    out = {"what": a["what"], "elapsed_s": round(time.time() - a["since"], 1)}
    phase = getattr(C.gripper, "phase", None) if "ripper" in a["what"] or a["what"] == "Grasping" else None
    if phase:
        out["phase"] = phase
    return out


def with_lock(fn):
    """Motion / gripper endpoints share one NON-blocking lock: a second request gets 409, never queues."""
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        if not C.lock.acquire(blocking=False):
            return busy()
        planning = request.args.get("dry_run", "0") not in ("0", "false", "")
        C.activity = {"what": "Planning" if planning else ACTIVITY.get(request.path, request.path.rsplit("/", 1)[-1]),
                      "since": time.time()}
        try:
            return fn(*a, **kw)
        finally:
            C.activity = None
            C.last_activity_end = time.time()
            C.lock.release()
    return wrapper


def _flag(v, default=True):
    if v is None:
        return default
    return str(v) not in ("0", "false", "False", "no", "")


def last_error(since=None):
    return C.ros.last_error(since)


def frame_to_base_link(frame):
    """4x4 that takes coordinates in ``frame`` to base_link (base = the pendant/RTDE frame)."""
    frame = frame or C.cell.base_frame
    if frame in (C.cell.base_frame, C.cell.planning_frame):
        return np.eye(4)
    if frame == "base":
        return geom.T_BASELINK_BASE
    if frame == "room":
        return geom.rot_z(-C.cell.room_yaw_rad)
    raise err(400, "bad_frame", f"frame must be {C.cell.base_frame} (default), base (the pendant frame) or room "
              "(robot.room_yaw_deg in the cell config)")


def parse_orientation():
    """qx..qw (base frame quaternion) or roll, pitch, yaw (degrees, sxyz; gripper straight down = 180, 0, 0).
    -> [x, y, z, w] normalised, or None. ValueError on partial / bad input."""
    q = [request.args.get(k) for k in ("qx", "qy", "qz", "qw")]
    e = [request.args.get(k) for k in ("roll", "pitch", "yaw")]
    if any(v is not None for v in q):
        if any(v is None for v in q):
            raise ValueError("quaternion needs all of qx,qy,qz,qw")
        q = [float(v) for v in q]
    elif any(v is not None for v in e):
        if any(v is None for v in e):
            raise ValueError("euler orientation needs all of roll,pitch,yaw (degrees)")
        q = geom.euler_to_quat(*(math.radians(float(v)) for v in e))
    else:
        return None
    if not all(math.isfinite(v) for v in q):
        raise ValueError("orientation must be finite")
    n = math.sqrt(sum(v * v for v in q))
    if n < 1e-6:
        raise ValueError("orientation quaternion has ~zero norm")
    return [v / n for v in q]


def parse_motion_args():
    x, y, z = float(request.args.get("x")), float(request.args.get("y")), float(request.args.get("z"))
    if not all(math.isfinite(v) for v in (x, y, z)):
        raise ValueError("x, y, z must be finite")
    return {"x": x, "y": y, "z": z, "auto_recover": _flag(request.args.get("auto_recover")),
            "max_retries": int(request.args.get("max_retries", "1")),
            "preserve_orientation": _flag(request.args.get("preserve_orientation")),
            "orientation": parse_orientation(), "frame": request.args.get("frame") or C.cell.base_frame}


def parse_max_travel():
    raw = request.args.get("max_joint_travel_deg")
    if raw is None:
        return None
    deg = float(raw)
    if deg < 0:
        raise ValueError("max_joint_travel_deg must be >= 0")
    return math.radians(deg)


SPEED_RANGE = (0.01, 0.5)


def parse_speed(vel_default, acc_default=None, get=None):
    """(2026-11-19) velocity= and acceleration= of every motion endpoint: MoveIt's scaling factors (0.01..0.5 of the
    joint speed and acceleration limits). acc_default None: the acceleration follows the velocity (what the
    Cartesian moves always did). Short moves are acceleration-limited, so velocity alone hardly changes them."""
    get = get or request.args.get
    lo, hi = SPEED_RANGE
    vel = float(get("velocity", vel_default))
    raw = get("acceleration", None)
    acc = float(raw) if raw is not None else (vel if acc_default is None else float(acc_default))
    for k, v in (("velocity", vel), ("acceleration", acc)):
        if not (math.isfinite(v) and lo <= v <= hi):
            raise ValueError(f"{k} must be in {lo}..{hi}")
    return vel, acc


def tcp_pose(q):
    return geom.T_to_pose(C.kin.fk(q))


def target_pose(m):
    """The TCP target of a motion request in base_link: position x,y,z; orientation explicit, kept (current),
    or the canonical 'straight down' [1, 0, 0, 0]."""
    T_fb = frame_to_base_link(m["frame"])
    cur = geom.pose_to_T(tcp_pose(C.motion.current_q()))
    if m["orientation"] is not None:
        R = T_fb[:3, :3] @ geom.quat_to_matrix(m["orientation"])
    elif m["preserve_orientation"]:
        R = cur[:3, :3]
    else:
        R = geom.quat_to_matrix([1.0, 0.0, 0.0, 0.0])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = (T_fb @ np.array([m["x"], m["y"], m["z"], 1.0]))[:3]
    return geom.T_to_pose(T)


def preflight():
    """None, or the 400 response when the arm already sits too close to a joint limit."""
    bad = C.cell.near_limits(C.motion.current_q())
    if bad:
        return jsonify({"error": "joint_near_limit",
                        "msg": "one or more joints are too close to their limits; home the robot or freedrive it first",
                        "joints_near_limit": bad,
                        "hint": "call GET /control/home, /control/nudge_joint, or freedrive the flagged joints away"}), 400
    return None


def motion_response(outcome, extra=None):
    body = {"outcome": outcome["outcome"], "attempts": outcome["attempts"],
            "recovery_triggered": outcome["recovery_triggered"],
            "recovery_succeeded": outcome["recovery_succeeded"] if outcome["recovery_triggered"] else None}
    body.update(extra or {})
    o = outcome["outcome"]
    meta = outcome.get("plan_metadata") or {}
    if meta.get("execute_error"):
        body["execute_error"] = meta["execute_error"]
    if o == "success":
        resp = jsonify({**body, "msg": "Plan 100%"}), 200
    elif o == "stopped":
        body["stop_reason"] = outcome.get("stop_reason", "user /control/stop")
        resp = jsonify({**body, "msg": "motion stopped by user /control/stop"}), 200
    elif o == "stopped_external_force":
        body["stop_reason"] = outcome.get("stop_reason")
        body["hint"] = "the UR made a protective stop (contact / push). GET /recover unlocks it (5 s after the stop)"
        resp = jsonify({**body, "msg": "motion stopped by a protective stop (contact or push); not retrying"}), 200
    elif o == "stopped_user_button":
        body["stop_reason"] = outcome.get("stop_reason")
        body["hint"] = "release the emergency stop / safeguard on the hardware (and confirm on the pendant) before " \
                       "retrying; software cannot clear this state"
        resp = jsonify({**body, "msg": "motion blocked: emergency stop or safeguard stop is active"}), 409
    elif o == "plan_failed":
        body["last_error"] = last_error()
        resp = jsonify({**body, "msg": "Plan not 100%"}), 202
    elif o == "plan_would_violate_limits":
        body["trajectory_violations"] = outcome.get("trajectory_violations", [])
        body["hint"] = "the plan would drive a joint near its limit mid-path; try another target, " \
                       "preserve_orientation=0, or plan_joint_path with planner_id=RRTConnect"
        resp = jsonify({**body, "msg": "plan rejected: would drift a joint past safe margin"}), 409
    elif o == "plan_too_large":
        body["joint_travel_deg"] = {j: round(math.degrees(t), 1) for j, t in outcome.get("joint_travel", {}).items()}
        body["max_joint_travel_deg"] = round(math.degrees(outcome.get("max_joint_travel_rad", 0.0)), 1)
        body["hint"] = "the plan would swing a joint a long way (elbow flip / base spin); move in smaller steps, or " \
                       "pass max_joint_travel_deg=<bigger> (0 disables) if the big move is intended"
        resp = jsonify({**body, "msg": "plan rejected: joint travel too large"}), 409
    elif o == "execute_failed":
        body["last_error"] = last_error()
        resp = jsonify({**body, "msg": "execution failed"}), 500
    elif o == "recovery_failed":
        body["last_error"] = last_error()
        resp = jsonify({**body, "msg": "execute failed and recovery also failed"}), 500
    else:
        resp = jsonify({**body, "msg": "unknown outcome"}), 500
    log.info("motion %s -> HTTP %s outcome=%s attempts=%s from %s", request.full_path, resp[1], o,
             outcome["attempts"], request.remote_addr)
    return resp


# ------------------------------------------------------------------ state

@bp.route("/joints", methods=["GET"])
def get_joints():
    """Current joint state: the 6 arm joints with position (rad, deg), velocity (rad/s), effort (the driver's
    joint currents/torques), the limits and the distance to the nearest limit (closer than joint_limit_margin_rad
    -> motion endpoints refuse with joint_near_limit). "positions" is the plain 6-list in radians. Also the RG6
    driving finger joint (from the gripper model's width table) and gripper_width_m (+ whether it was measured). Lock-free;
    503 until /joint_states arrives."""
    js = C.ros.joint_state(C.cell.arm_joints)
    if js is None:
        return jsonify({"error": "no_joint_state", "msg": "no /joint_states for the arm received yet"}), 503
    joints = []
    for i, n in enumerate(C.cell.arm_joints):
        q, v, e, rx, st = js[n]
        lo, hi = C.cell.limits()[i]
        m = min(q - lo, hi - q)
        joints.append({"name": n, "index": i + 1, "position_rad": q, "position_deg": math.degrees(q),
                       "velocity_rad_s": v, "effort_nm": e, "limit_lo_rad": lo, "limit_hi_rad": hi,
                       "to_limit_rad": m, "to_limit_deg": math.degrees(m)})
    g = C.gripper.state()
    w = g["width_m"]
    newest = max(js[n][3] for n in C.cell.arm_joints)
    return jsonify({
        "positions": [j["position_rad"] for j in joints], "positions_deg": [j["position_deg"] for j in joints],
        "joints": joints,
        "fingers": {} if w is None else C.cell.finger_q(w),
        "gripper_width_m": w, "gripper_width_measured": g["width_measured"],
        "near_limit": [j["name"] for j in joints if j["to_limit_rad"] < C.cell.limit_margin],
        "stamp": max(js[n][4] for n in C.cell.arm_joints), "age_s": round(time.time() - newest, 3)}), 200


@bp.route("/state", methods=["GET"])
def get_state():
    """Current TCP pose (fingertip centre, metres, base_link) + orientation quaternion + rpy_deg (roll/pitch/yaw
    in degrees, sxyz -- the convention the motion endpoints take) + gripper (1 = open, 0 = closed) + joints (6,
    rad). ur_base gives the same pose in the pendant / RTDE "base" frame (base_link turned 180 deg about z).
    GET /joints for velocity, effort and limits."""
    q = C.ros.arm_q()
    if q is None:
        return jsonify({"error": "no_joint_state", "msg": "no /joint_states for the arm received yet"}), 503
    T = C.kin.fk(q)
    p = geom.T_to_pose(T)
    r, pt, y = geom.matrix_to_euler(T)
    Tb = np.linalg.inv(geom.T_BASELINK_BASE) @ T
    w = C.gripper.state()["width_m"]
    return jsonify({
        "position": dict(zip("xyz", p["position"])), "orientation": dict(zip("xyzw", p["orientation"])),
        "gripper": 1 if (w is not None and w > C.cell.open_threshold) else 0, "gripper_width_m": w,
        "object_held": C.gripper.holding,
        "room": {"position": [float(v) for v in (geom.rot_z(C.cell.room_yaw_rad) @ T)[:3, 3]],
                 "yaw_deg": math.degrees(C.cell.room_yaw_rad), "note": "the TCP along the room's axes (robot.room_yaw_deg)"},
        "joints": list(q), "rpy_deg": {"roll": math.degrees(r), "pitch": math.degrees(pt), "yaw": math.degrees(y)},
        "frame_id": C.cell.base_frame, "tcp_link": C.cell.tcp_link,
        "ur_base": {"position": [float(v) for v in Tb[:3, 3]], "orientation": geom.matrix_to_quat(Tb),
                    "note": "the pendant/RTDE 'base' frame; its x and y are base_link's negated"}}), 200


# ------------------------------------------------------------------ gripper

def _gripper_call(width, force, closing, timeout_s, auto_recover, max_retries):
    attempts, rec_trig, rec_ok, res = 0, False, False, None
    while attempts <= max_retries:
        attempts += 1
        res = C.gripper.move(width, force, closing=closing, timeout_s=timeout_s)
        if res["outcome"] in ("success", "stopped", "not_supported"):
            break
        if not auto_recover or attempts > max_retries:
            break
        rec_trig = True
        rec_ok, why = C.motion.recover()
        if not rec_ok:
            res["outcome"] = "recovery_failed"
            res["error"] = f"{res.get('error')}; recovery failed: {why}"
            break
    return res, attempts, rec_trig, rec_ok


def _gripper_body(res, attempts, rec_trig, rec_ok, **extra):
    out = {"outcome": res["outcome"], "success": res["outcome"] == "success", "attempts": attempts,
           "recovery_triggered": rec_trig, "recovery_succeeded": rec_ok if rec_trig else None,
           "error_msg": res.get("error"), "gripper_width_m": res.get("width_m"),
           "width_measured": res.get("width_measured", False), "program": res.get("program"),
           "control_restored": res.get("control_restored"), "elapsed_s": res.get("elapsed_s"),
           "notes": res.get("notes", []), "width_warning": res.get("width_warning"),
           "object_detected": res.get("object_detected")}     # (2026-11-19) the gripper's own detection; null when its program does not report it
    out.update(extra)
    return jsonify(out), OUTCOME_STATUS.get(res["outcome"], 500)


def _gripper_args(defaults):
    a = request.args
    try:
        vals = {k: float(a.get(k, d)) for k, d in defaults.items()}
        if not all(math.isfinite(x) for x in vals.values()):
            raise ValueError("not finite")
        vals["auto_recover"] = _flag(a.get("auto_recover"))
        vals["max_retries"] = int(a.get("max_retries", "1"))
        if vals["max_retries"] < 0:
            raise ValueError("negative")
    except (TypeError, ValueError):
        raise err(400, "bad_request", f"bad gripper params (numbers: {', '.join(defaults)})")
    return vals


@bp.route("/control/gripper_open_force", methods=["GET"])
@with_lock
def gripper_open_force():
    """Open the RG6 to width=<m> (default 0.08): writes width/force into the RTDE registers and plays the open
    program, then hands control back to the driver. Params width, speed (ignored: the RG6 sets its own speed),
    timeout (s, default the config's), auto_recover=1, max_retries=1 (0 while holding an object in transit).
    Outcomes: success, action_timeout (504), action_failed (500), recovery_failed (500), server_unreachable (503)."""
    v = _gripper_args({"width": 0.08, "speed": 0.1, "timeout": C.cell.gripper.get("program_timeout_s", 10.0)})
    res, n, rt, ro = _gripper_call(v["width"], None, False, v["timeout"], v["auto_recover"], v["max_retries"])
    return _gripper_body(res, n, rt, ro, final_width_cmd=min(max(v["width"], 0.0), C.cell.max_width))


@bp.route("/control/gripper_grasp", methods=["GET"])
@with_lock
def gripper_grasp():
    """Force grasp: close the RG6 with force=<N> (RG6: 25..120 N, clamped) towards width=<m> (default 0.0 =
    close until contact). The program is sent (width - eps_in - close_squeeze_m), so the force limit, not the
    position, ends the close. With width feedback (gripper.width_feedback_register): given a width, success = final
    width within [width - eps_in, width + eps_out]; without one, success = the fingers stopped above
    gripper.min_object_width_m. A miss answers 409 outcome=object_missed, success=false, object_held=false. Without
    feedback the program finishing counts as success, but object_held=null: nothing confirmed the object. Add
    require_object=1 to the next motion so it refuses unless object_held is true. Params width, speed (ignored),
    force=20, eps_in=0.005, eps_out=0.005, timeout, auto_recover=1, max_retries=1 (use 0 while transporting a held
    object)."""
    v = _gripper_args({"width": 0.0, "speed": 0.05, "force": 20.0, "eps_in": 0.005, "eps_out": 0.005,
                       "timeout": C.cell.gripper.get("program_timeout_s", 10.0)})
    cmd = max(0.0, v["width"] - v["eps_in"] - float(C.cell.gripper.get("close_squeeze_m", 0.010)))
    res, n, rt, ro = _gripper_call(cmd, v["force"], True, v["timeout"], v["auto_recover"], v["max_retries"])
    C.gripper.holding = None
    if res["outcome"] == "success" and res.get("width_measured"):
        C.gripper.holding, res["outcome"], error = grasp_verdict(
            res["width_m"], v["width"], v["eps_in"], v["eps_out"], float(C.cell.gripper.get("min_object_width_m", 0.003)),
            "width" in request.args)
        if error:
            res["error"] = error
            log.warning("grasp failed: %s", error)
    elif res["outcome"] == "success":
        why = "the width reading was rejected" if res.get("width_warning") else "no width feedback"
        res.setdefault("notes", []).append(f"{why}: the object is NOT confirmed (object_held=null)")
    force = min(max(v["force"], C.gripper.min_force), C.gripper.max_force)
    return _gripper_body(res, n, rt, ro, used_width_cmd=v["width"], program_width_cmd=cmd, force=force,
                         object_held=C.gripper.holding)


def _simple_move(width):
    res = C.gripper.move(width, None, closing=width < (C.gripper.state()["width_m"] or C.cell.max_width))
    return jsonify({"result": res["outcome"] == "success", "outcome": res["outcome"], "width_m": res.get("width_m"),
                    "width_measured": res.get("width_measured", False), "width_warning": res.get("width_warning"),
                    "error": res.get("error")}), 200 if res["outcome"] == "success" else 500


@bp.route("/control/go_to_gripper_state", methods=["GET"])
@with_lock
def go_to_gripper_state():
    """Move the RG6 to width=<m> (0..0.160) with the default force. No grasp check."""
    try:
        w = float(request.args.get("width"))
    except (TypeError, ValueError):
        return jsonify({"error": "No width arg"}), 400
    if not math.isfinite(w):
        return jsonify({"error": "width must be a finite number"}), 400
    return _simple_move(w)


@bp.route("/control/gripper_open", methods=["GET"])
@with_lock
def gripper_open():
    """Open the RG6 fully (its 160 mm stroke). No force feedback."""
    return _simple_move(C.cell.max_width)


@bp.route("/control/gripper_close", methods=["GET"])
@with_lock
def gripper_close():
    """Close the RG6 fully with the default force. No grasp check."""
    return _simple_move(0.0)


@bp.route("/control/gripper_homing", methods=["GET"])
@with_lock
def gripper_homing():
    """The RG6 needs no homing (the Franka hand does); kept for API parity: opens the gripper fully and reports
    the width. Moves the FINGERS only."""
    res = C.gripper.move(C.cell.max_width, None, closing=False)
    ok = res["outcome"] == "success"
    return jsonify({"status": "homed" if ok else "failed", "success": ok, "error_msg": res.get("error"),
                    "gripper_width_m": res.get("width_m"),
                    "note": "RG6: no homing needed; this opened the gripper fully"}), 200 if ok else 500


# ------------------------------------------------------------------ motion

ROTATE_STEP_DEG = 1.0
ROTATE_MAX_DEG = 45.0


def _remember(**kw):
    C.last_motion = kw


def _err_counter():
    base = C.ros.error_count()
    return lambda: C.ros.last_error(base)


def _tcp_drift_mm(traj, start_position):
    """Largest distance (mm) of the TCP from start_position over a plan, from the model."""
    names, order = traj.joint_trajectory.joint_names, C.cell.arm_joints
    worst = 0.0
    for pt in traj.joint_trajectory.points:
        by_name = dict(zip(names, pt.positions))
        p = C.kin.fk([by_name[n] for n in order])[:3, 3]
        worst = max(worst, float(np.linalg.norm(p - np.array(start_position))))
    return worst * 1000.0


def _rotate_waypoints(start, end, deg):
    """Poses every ROTATE_STEP_DEG from start to end: with no translation, one waypoint would give a single joint
    move with no collision checks in between and the TCP drifting off its point."""
    n = max(1, math.ceil(abs(deg) / ROTATE_STEP_DEG))
    q0, q1 = np.array(start["orientation"], float), np.array(end["orientation"], float)
    if np.dot(q0, q1) < 0:
        q1 = -q1
    theta = math.acos(min(1.0, abs(float(np.dot(q0, q1)))))
    out = []
    for i in range(1, n + 1):
        t = i / n
        q = q1 if theta < 1e-9 else (math.sin((1 - t) * theta) * q0 + math.sin(t * theta) * q1) / math.sin(theta)
        out.append({"position": list(end["position"]), "orientation": [float(v) for v in q]})
    return out


def do_cartesian(m, max_travel, velocity=0.05, dry_run=False, waypoints=None, acceleration=None):
    """A straight-line move to m's target, or through ``waypoints``. dry_run only plans and shows it in RViz.
    acceleration None: the velocity's value."""
    rej = preflight()
    if rej:
        return rej
    pose = target_pose(m)
    fraction = {"v": None}
    acceleration = velocity if acceleration is None else acceleration

    def plan_fn():
        traj, frac, code = C.motion.plan_cartesian(waypoints or [pose], vel=velocity, acc=acceleration)
        fraction["v"] = frac
        return traj, frac >= 0.999 and code == 1, {"fraction": frac}

    if dry_run:
        traj, ok, _ = plan_fn()
        if ok:
            C.motion.display(traj)
        limit = C.cell.max_travel_rad if max_travel is None else max_travel
        travel, far = C.motion.too_far(traj, limit) if ok else ({}, [])
        pts = traj.joint_trajectory.points if ok else []
        return jsonify({"outcome": "planned" if ok else "plan_failed", "dry_run": True, "fraction": fraction["v"],
                        "target_pose": pose, "waypoints": len(pts), "velocity": velocity, "acceleration": acceleration,
                        "duration_s": (pts[-1].time_from_start.sec + pts[-1].time_from_start.nanosec * 1e-9) if pts else 0.0,
                        "joint_travel_deg": {k: round(math.degrees(v), 1) for k, v in travel.items()},
                        "would_be_rejected_as_too_large": far,
                        "tcp_drift_from_start_mm": round(_tcp_drift_mm(traj, tcp_pose(C.motion.current_q())["position"]), 3) if ok else None}), 200

    out = C.motion.plan_and_execute(plan_fn, m["auto_recover"], m["max_retries"], max_travel)
    extra = {"fraction": str(fraction["v"]), "target_pose": pose, "velocity": velocity, "acceleration": acceleration}
    if out["outcome"] == "plan_failed":
        extra["moveit_error"] = (f"PARTIAL_PATH (fraction={fraction['v']}, likely unreachable target, a collision on "
                                 "the line, or a joint limit)")
    return motion_response(out, extra)


@bp.route("/control/plan_cartesian_path", methods=["GET"])
@with_lock
def plan_cartesian_path():
    """Straight-line (MoveL) TCP move to ABSOLUTE x,y,z (metres; frame=base_link default, frame=base for the
    pendant frame, or frame=room for the room's axes). Orientation: roll&pitch&yaw (degrees, sxyz; straight down = 180,0,0) or qx&qy&qz&qw;
    else preserve_orientation=1 keeps the current one, 0 resets to straight down. velocity=0.05, acceleration=<the
    velocity> (0.01..0.5 scalings), auto_recover=1, max_retries=1, max_joint_travel_deg=100 (big-swing guard, wrist_3
    exempt; 0 disables). dry_run=1 plans only and shows the plan in RViz. WARNING: moves the arm (unless dry_run=1)."""
    try:
        m = parse_motion_args()
        mt = parse_max_travel()
        vel, acc = parse_speed("0.05")
    except (TypeError, ValueError) as e:
        return jsonify({"error": "bad motion args", "msg": str(e)}), 400
    dry = _flag(request.args.get("dry_run", "0"), False)
    if not dry:
        _remember(kind="cartesian", m=m, max_travel=mt, velocity=vel, acceleration=acc)
    return do_cartesian(m, mt, vel, dry, acceleration=acc)


@bp.route("/control/rotate_tcp", methods=["GET"])
@with_lock
def rotate_tcp():
    """Turn the TCP about one of its axes while its position stays put: axis=x|y|z, deg=<signed, up to 45> (from the
    current orientation), frame=base_link (default, axes of the robot base) | base (pendant frame) | room (robot.room_yaw_deg) | tool (the TCP's own
    axes, which turn with it). velocity=0.05, acceleration=<the velocity>, auto_recover=1, max_retries=1, max_joint_travel_deg=100; dry_run=1 plans
    only, shows the plan in RViz and reports tcp_drift_from_start_mm. WARNING: moves the arm (unless dry_run=1)."""
    try:
        axis = request.args.get("axis", "").lower()
        if axis not in ("x", "y", "z"):
            raise ValueError("axis must be x, y or z")
        deg = float(request.args.get("deg", ""))
        if not math.isfinite(deg) or not 0 < abs(deg) <= ROTATE_MAX_DEG:
            raise ValueError(f"deg must be a non-zero number up to +-{ROTATE_MAX_DEG:g}")
        frame = request.args.get("frame", C.cell.base_frame)
        if frame not in (C.cell.base_frame, "base", "room", "tool"):
            raise ValueError(f"frame must be {C.cell.base_frame}, base, room or tool")
        vel, acc = parse_speed("0.05")
        mt = parse_max_travel()
        retries = int(request.args.get("max_retries", "1"))
    except (TypeError, ValueError) as e:
        return jsonify({"error": "bad rotate args", "msg": str(e)}), 400
    start = tcp_pose(C.motion.current_q())
    R0 = geom.quat_to_matrix(start["orientation"])
    a = math.radians(deg)
    if frame == "base" and axis in ("x", "y"):      # the pendant frame's x and y are base_link's negated
        a = -a
    Rd = geom.euler_to_matrix(*{"x": (a, 0, 0), "y": (0, a, 0), "z": (0, 0, a)}[axis])
    if frame == "room":
        Rz = geom.rot_z(C.cell.room_yaw_rad)[:3, :3]
        Rd = Rz.T @ Rd @ Rz
    R1 = R0 @ Rd if frame == "tool" else Rd @ R0
    x, y, z = start["position"]
    m = {"x": x, "y": y, "z": z, "auto_recover": _flag(request.args.get("auto_recover")), "max_retries": retries,
         "preserve_orientation": False, "orientation": geom.matrix_to_quat(R1), "frame": C.cell.base_frame}
    wps = _rotate_waypoints(start, target_pose(m), deg)
    dry = _flag(request.args.get("dry_run", "0"), False)
    if not dry:
        # /control/resume replans a straight line to the same pose
        _remember(kind="cartesian", m=m, max_travel=mt, velocity=vel, acceleration=acc)
    return do_cartesian(m, mt, vel, dry, wps, acceleration=acc)


def do_joint_path(m, planner_id, max_travel, velocity=0.3, acceleration=0.05):
    rej = preflight()
    if rej:
        return rej
    pose = target_pose(m)

    def plan_fn():
        ok, traj, t, code, meta = C.motion.plan_pose(pose, planner_id, m["preserve_orientation"]
                                                     and m["orientation"] is None, vel=velocity, acc=acceleration)
        return traj, ok, {"planning_time": t, "error_code": code, "planner_id": planner_id, **meta}

    out = C.motion.plan_and_execute(plan_fn, m["auto_recover"], m["max_retries"], max_travel)
    meta = out.get("plan_metadata") or {}
    extra = {"planning_time": str(meta.get("planning_time")), "planner_id": planner_id, "target_pose": pose,
             "velocity": velocity, "acceleration": acceleration}
    if out["outcome"] == "plan_failed":
        extra["moveit_error"] = decode_error(meta.get("error_code"))
    return motion_response(out, extra)


@bp.route("/control/plan_joint_path", methods=["GET"])
@with_lock
def plan_joint_path():
    """Joint-space plan + execute of the TCP to x,y,z (same params as plan_cartesian_path) with planner_id=LIN
    (Pilz straight line, default) or RRTConnect (the target is first solved by IK for the configuration
    nearest the current joints, so the arm keeps its configuration; the least-travel of 3 plans runs).
    velocity=0.3, acceleration=0.05 (0.01..0.5 scalings). WARNING: moves the arm."""
    try:
        m = parse_motion_args()
        pid = request.args.get("planner_id", "LIN")
        if pid in ("RRTConnectkConfigDefault",):
            pid = "RRTConnect"
        if pid not in ("LIN", "RRTConnect"):
            raise ValueError("planner_id must be LIN or RRTConnect")
        mt = parse_max_travel()
        vel, acc = parse_speed("0.3", "0.05")
    except (TypeError, ValueError) as e:
        return jsonify({"error": "bad motion args", "msg": str(e)}), 400
    _remember(kind="joint", m=m, planner_id=pid, max_travel=mt, velocity=vel, acceleration=acc)
    return do_joint_path(m, pid, mt, vel, acc)


def parse_goto(current):
    data = request.get_json(silent=True) if request.method == "POST" else None
    data = data if isinstance(data, dict) else {}
    get = lambda k, d=None: data.get(k, request.args.get(k, d))  # noqa: E731
    unit = str(get("unit") or "rad").lower()
    if unit not in ("rad", "deg"):
        raise ValueError("unit must be rad or deg")
    conv = math.radians if unit == "deg" else float
    n = C.cell.n_joints
    target, given = list(current), False
    raw = get("joints")
    if raw is not None:
        vals = raw if isinstance(raw, list) else [v for v in str(raw).replace("[", "").replace("]", "").split(",")
                                                  if v.strip()]
        if len(vals) != n:
            raise ValueError(f"joints needs exactly {n} values, got {len(vals)}")
        target, given = [conv(float(v)) for v in vals], True
    for i in range(1, n + 1):
        v = get(f"j{i}")
        if v is not None:
            target[i - 1], given = conv(float(v)), True
    if not given:
        raise ValueError(f"give joints=<{n} values> and/or j1..j{n}=<value>")
    if not all(math.isfinite(v) for v in target):
        raise ValueError("joint values must be finite")
    velocity, acceleration = parse_speed("0.2", "0.1", get)    # (2026-11-19) acceleration was always 0.1
    mjt = get("max_joint_travel_deg")
    mt = None if mjt is None else math.radians(float(mjt))
    if mt is not None and mt < 0:
        raise ValueError("max_joint_travel_deg must be >= 0")
    return {"target": target, "unit": unit, "velocity": velocity, "acceleration": acceleration, "max_travel": mt,
            "auto_recover": _flag(get("auto_recover")), "max_retries": int(get("max_retries", "1")),
            "dry_run": _flag(get("dry_run", "0"), False)}


def do_goto(g):
    target = g["target"]
    bad = C.cell.near_limits(target)
    if bad:      # a goal ON a limit plans fine and then never executes
        return jsonify({"error": "target_near_limit", "msg": f"target puts a joint within {C.cell.limit_margin} rad "
                        "of its limit", "joints_near_limit": bad}), 400
    try:
        valid, contacts = C.motion.check_state(target)
    except ApiError as e:
        return jsonify({"error": "validity_check_unavailable", "msg": e.msg}), 503
    if not valid:
        return jsonify({"error": "target_in_collision", "msg": "the target configuration collides with the robot "
                        "itself or the planning scene", "contacts": C.motion.contact_pairs(contacts)}), 400
    if not g["dry_run"]:
        rej = preflight()
        if rej:
            return rej

    def plan_fn():
        ok, traj, t, code, planner = C.motion.plan_joint_goal(target, vel=g["velocity"], acc=g["acceleration"])
        return traj, ok, {"planning_time": t, "error_code": code, "planner_used": planner}

    if g["dry_run"]:
        traj, ok, meta = plan_fn()
        if ok:
            C.motion.display(traj)      # show the plan in RViz without moving
        travel = joint_travel(traj) if ok else {}
        limit = C.cell.max_travel_rad if g["max_travel"] is None else g["max_travel"]
        pts = traj.joint_trajectory.points if ok else []
        body = {"outcome": "planned" if ok else "plan_failed", "dry_run": True, "planner_used": meta["planner_used"],
                "planning_time": meta["planning_time"], "waypoints": len(pts),
                "duration_s": (pts[-1].time_from_start.sec + pts[-1].time_from_start.nanosec * 1e-9) if pts else None,
                "joint_travel_deg": {j: round(math.degrees(t), 1) for j, t in travel.items()},
                "would_be_rejected_as_too_large": [j for j, t in travel.items() if limit and t > limit
                                                   and j not in C.cell.travel_exempt],
                "target_rad": target, "velocity": g["velocity"], "acceleration": g["acceleration"]}
        if not ok:
            body["moveit_error"] = decode_error(meta["error_code"])
        return jsonify(body), 200 if ok else 202
    out = C.motion.plan_and_execute(plan_fn, g["auto_recover"], g["max_retries"], g["max_travel"])
    meta = out.get("plan_metadata") or {}
    extra = {"planner_used": meta.get("planner_used"), "planning_time": str(meta.get("planning_time")),
             "target_rad": target, "velocity": g["velocity"], "acceleration": g["acceleration"]}
    if out["outcome"] == "plan_failed":
        extra["moveit_error"] = decode_error(meta.get("error_code"))
    return motion_response(out, extra)


@bp.route("/control/goto_joints", methods=["GET", "POST"])
def goto_joints():
    """Move to an explicit joint configuration: joints=<6 values> (shoulder_pan .. wrist_3) and/or j1..j6=<value>
    to change single joints from the current pose; unit=rad|deg (default rad); POST JSON {"joints": [...],
    "unit": "deg"} too. Pilz PTP (straight in joint space, every joint monotonic), OMPL RRTConnect as fallback.
    velocity=0.2 (0.01..0.5 scaling of the joint speed limits), acceleration=0.1 (0.01..0.5, of the acceleration limits). dry_run=1 plans only and reports planner,
    duration and per-joint travel. Target must be > joint_limit_margin_rad inside the limits (400
    target_near_limit) and collision-free (400 target_in_collision); big-swing guard max_joint_travel_deg=100
    except wrist_3 (409 plan_too_large; 0 disables); auto_recover=1, max_retries=1; /control/stop and
    /control/resume work. WARNING: moves the arm (unless dry_run=1)."""
    try:
        g = parse_goto(C.motion.current_q())
    except (TypeError, ValueError) as e:
        return jsonify({"error": "bad goto_joints args", "msg": str(e)}), 400
    except ApiError as e:
        return jsonify({"error": e.code, "msg": e.msg}), e.status
    if not C.lock.acquire(blocking=False):
        return busy()
    C.activity = {"what": "Planning" if g["dry_run"] else "Moving arm", "since": time.time()}
    try:
        if not g["dry_run"]:
            _remember(kind="joints", g=g)
        return do_goto(g)
    finally:
        C.activity = None
        C.lock.release()


def _path_traj(q0, pts, vels, acc):
    """(2026-11-27) one RobotTrajectory from q0 through pts, timed by joint_path.time_path"""
    from builtin_interfaces.msg import Duration
    from moveit_msgs.msg import RobotTrajectory
    from trajectory_msgs.msg import JointTrajectoryPoint
    vmax = JP.urdf_velocity_limits(C.ros.urdf, C.cell.arm_joints)
    t, pos, vel, accs = JP.time_path([list(q0)] + [list(p) for p in pts], vels, vmax, acc)
    tr = RobotTrajectory()
    tr.joint_trajectory.joint_names = list(C.cell.arm_joints)
    for k in range(len(t)):
        p = JointTrajectoryPoint()
        p.positions = [float(v) for v in pos[k]]
        p.velocities = [float(v) for v in vel[k]]
        p.accelerations = [float(v) for v in accs[k]]
        sec = int(t[k])
        p.time_from_start = Duration(sec=sec, nanosec=int(round((float(t[k]) - sec) * 1e9)) % 1_000_000_000)
        tr.joint_trajectory.points.append(p)
    return tr, pos


def do_joint_waypoints(g):
    """plan (time the path, check it) and, unless dry_run, execute it as ONE motion"""
    import routes_plan as RPL
    q_now = C.motion.current_q()
    pts, vels = g["points"], g["velocities"]
    exempt = [C.cell.arm_joints.index(n) for n in C.cell.travel_exempt if n in C.cell.arm_joints]
    limit = C.cell.max_travel_rad if g["max_travel"] is None else g["max_travel"]
    for k, (a, b) in enumerate(zip([q_now] + pts[:-1], pts)):
        d = [abs(y - x) for i, (x, y) in enumerate(zip(a, b)) if i not in exempt]
        if limit and max(d) > limit:
            return jsonify({"error": "step_too_large", "msg": f"points[{k}] is {math.degrees(max(d)):.0f} deg from the point before it in one joint "
                            f"(max {math.degrees(limit):.0f}, wrist_3 exempt): split the move", "index": k}), 400
    for k, q in enumerate(pts):
        bad = C.cell.near_limits(q)
        if bad:
            return jsonify({"error": "target_near_limit", "msg": f"points[{k}] puts a joint within {C.cell.limit_margin} rad of its limit",
                            "index": k, "joints_near_limit": bad}), 400
    if not g["dry_run"]:
        rej = preflight()
        if rej:
            return rej
    info = {}

    def plan_fn():
        q0 = C.motion.current_q()          # a retry after a recovery starts where the arm is then
        t0 = time.time()
        traj, pos = _path_traj(q0, pts, vels, g["acceleration"])
        st, _ = RPL._state(q0, g["width"])
        valid, k, contacts, checked = RPL.interp_check([list(p) for p in pos], st, 0.01)
        n = len(traj.joint_trajectory.points)
        info.update(points=n, duration_s=round(_dur(traj.joint_trajectory.points[-1].time_from_start), 3), states_checked=checked,
                    timing_s=round(time.time() - t0, 3))
        if not valid:      # k: the trajectory sample (SAMPLE_DT_S apart) whose segment collides
            info.update(collision_at_s=None if k is None else round(k * JP.SAMPLE_DT_S, 2), contacts=contacts)
        return traj, valid, {"planning_time": info["timing_s"], "error_code": None if valid else "path_in_collision", "planner_used": "joint_waypoints"}

    if g["dry_run"]:
        traj, ok, _meta = plan_fn()
        if ok:
            C.motion.display(traj)
        return jsonify({"outcome": "planned" if ok else "plan_failed", "dry_run": True, "planner_used": "joint_waypoints",
                        "waypoints": len(pts), **info, "joint_travel_deg": {j: round(math.degrees(v), 1) for j, v in joint_travel(traj).items()},
                        "velocity": vels, "acceleration": g["acceleration"]}), 200 if ok else 202
    out = C.motion.plan_and_execute(plan_fn, g["auto_recover"], g["max_retries"], 0.0)   # the step guard above replaces the cumulative one
    extra = {"planner_used": "joint_waypoints", "waypoints": len(pts), **info, "acceleration": g["acceleration"]}
    if out["outcome"] == "plan_failed":
        extra["moveit_error"] = "the timed path collides" if info.get("contacts") is not None else "no path"
    return motion_response(out, extra)


@bp.route("/control/goto_joint_path", methods=["POST"])
def goto_joint_path():
    """(2026-11-27) Move through joint waypoints in ONE motion, without stopping at them: JSON {"points": [[6], ...]
    (rad, from where the arm is), "velocity": 0.2 or one per point (0.01..0.5 of the joint speed limits; point k's
    value is the speed on the way TO it), "acceleration": 0.1 (0.01..0.5), "gripper_width_m" (for the collision
    check, default the gripper's), "dry_run": false, "max_joint_travel_deg": 100 (per step between two points,
    wrist_3 exempt), "auto_recover", "max_retries"}. The path: straight joint lines between the points with each
    corner rounded (at most 0.05 rad from it; first and last point exact), timed within the limits, every sample
    collision-checked (0.01 rad) before it runs. Why: one goto_joints per waypoint stops at every one. /control/stop
    works; /control/resume continues with the points not yet passed. WARNING: moves the arm (unless dry_run)."""
    d = request.get_json(silent=True) or {}
    try:
        raw = d.get("points")
        if not isinstance(raw, list) or not raw:
            raise ValueError("points must be a non-empty list of joint lists")
        if len(raw) > 500:
            raise ValueError("at most 500 points")
        n = C.cell.n_joints
        pts = []
        for i, p in enumerate(raw):
            if not isinstance(p, list) or len(p) != n or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in p):
                raise ValueError(f"points[{i}] must be {n} finite numbers (rad)")
            pts.append([float(v) for v in p])
        lo, hi = SPEED_RANGE
        v = d.get("velocity", 0.2)
        vels = [float(x) for x in v] if isinstance(v, list) else [float(v)] * len(pts)
        if len(vels) != len(pts):
            raise ValueError("velocity: one number, or one per point")
        acc = float(d.get("acceleration", 0.1))
        for k, x in [("velocity", y) for y in vels] + [("acceleration", acc)]:
            if not (math.isfinite(x) and lo <= x <= hi):
                raise ValueError(f"{k} must be in {lo}..{hi}")
        w = d.get("gripper_width_m")
        if w is not None and (isinstance(w, bool) or not isinstance(w, (int, float)) or not 0.0 <= w <= C.cell.max_width):
            raise ValueError(f"gripper_width_m is the total opening, 0..{C.cell.max_width} m")
        mjt = d.get("max_joint_travel_deg")
        mt = None if mjt is None else math.radians(float(mjt))
        if mt is not None and mt < 0:
            raise ValueError("max_joint_travel_deg must be >= 0")
        g = {"points": pts, "velocities": vels, "acceleration": acc, "width": None if w is None else float(w), "max_travel": mt,
             "dry_run": _flag(d.get("dry_run", False), False), "auto_recover": _flag(d.get("auto_recover", True)),
             "max_retries": int(d.get("max_retries", 1))}
    except (TypeError, ValueError) as e:
        return jsonify({"error": "bad goto_joint_path args", "msg": str(e)}), 400
    if not C.lock.acquire(blocking=False):
        return busy()
    C.activity = {"what": "Planning" if g["dry_run"] else "Moving arm", "since": time.time()}
    try:
        if not g["dry_run"]:
            _remember(kind="joint_path", g=g)
        return do_joint_waypoints(g)
    finally:
        C.activity = None
        C.lock.release()


def _rest_of_path(g):
    """resume: the points after the one nearest to where the arm stopped"""
    q = np.array(C.motion.current_q())
    k = int(np.argmin([np.abs(np.array(p) - q).max() for p in g["points"]]))
    k += 1 if np.abs(np.array(g["points"][k]) - q).max() < 0.005 else 0
    k = min(k, len(g["points"]) - 1)
    return dict(g, points=g["points"][k:], velocities=g["velocities"][k:], dry_run=False)


@bp.route("/control/goto_pose", methods=["GET"])
@with_lock
def goto_pose():
    """Move to a pose saved with POST /robot/poses: name=<name>, velocity=0.2, acceleration=0.1 (0.01..0.5),
    max_joint_travel_deg=100 (big-swing guard; 0 disables), auto_recover=1, max_retries=1. Same planner and checks as
    /control/goto_joints. dry_run=1 plans only and shows the plan in RViz. WARNING: moves the arm (unless dry_run=1)."""
    pose = _load_poses().get(request.args.get("name", ""))
    if pose is None:
        raise err(404, "unknown_pose", f"no saved pose named {request.args.get('name', '')!r}; GET /robot/poses lists them")
    try:
        velocity, acceleration = parse_speed("0.2", "0.1")
        g = {"target": [float(v) for v in pose["joints_rad"]], "unit": "rad", "velocity": velocity, "acceleration": acceleration,
             "max_travel": parse_max_travel(), "auto_recover": _flag(request.args.get("auto_recover")),
             "max_retries": int(request.args.get("max_retries", "1")),
             "dry_run": _flag(request.args.get("dry_run", "0"), False)}
    except (TypeError, ValueError) as e:
        return jsonify({"error": "bad goto_pose args", "msg": str(e)}), 400
    if not g["dry_run"]:
        _remember(kind="joints", g=g)
    return do_goto(g)


@bp.route("/control/resume", methods=["GET"])
@with_lock
def resume():
    """Re-issue the last requested motion (same kind, target and settings) from where the arm is now, e.g. after
    a stopped / stopped_external_force outcome. Runs /recover first (unlock a protective stop, give control
    back to the driver)."""
    lm = C.last_motion
    if lm is None:
        return jsonify({"error": "no_motion_to_resume", "msg": "no prior motion request has been issued since "
                        "server start"}), 400
    ok, why = C.motion.recover()
    if not ok:
        return jsonify({"error": "recovery_failed", "msg": why}), 409
    if lm["kind"] == "cartesian":
        return do_cartesian(lm["m"], lm["max_travel"], lm["velocity"], acceleration=lm.get("acceleration"))
    if lm["kind"] == "joint_path":
        return do_joint_waypoints(_rest_of_path(lm["g"]))
    if lm["kind"] == "joint":
        return do_joint_path(lm["m"], lm["planner_id"], lm["max_travel"], lm.get("velocity", 0.3), lm.get("acceleration", 0.05))
    return do_goto(dict(lm["g"], dry_run=False))


@bp.route("/control/nudge_joint", methods=["GET"])
@with_lock
def nudge_joint():
    """Minimal-motion recovery for one joint: joint=1..6, delta=<rad>. Skips the near-limit preflight (this IS
    the tool for a joint stuck near its limit); the goal is clamped 0.01 rad inside the limits."""
    try:
        j, d = int(request.args.get("joint")), float(request.args.get("delta"))
    except (TypeError, ValueError):
        return jsonify({"error": f"missing or bad 'joint' (1..{C.cell.n_joints}) or 'delta' (rad) param"}), 400
    if not 1 <= j <= C.cell.n_joints:
        return jsonify({"error": f"joint must be 1..{C.cell.n_joints}"}), 400
    q = list(C.motion.current_q())
    lo, hi = C.cell.limits()[j - 1]
    q[j - 1] = max(lo + 0.01, min(hi - 0.01, q[j - 1] + d))
    C.motion.clear_stop()
    r = C.motion.move_joints(q, vel=0.15, acc=0.05)
    return jsonify({"status": "nudged" if r["executed"] else "failed", **r, "target_joint": j,
                    "target_value_rad": round(q[j - 1], 4), "last_error": last_error()}), 200 if r["executed"] else 500


@bp.route("/control/home", methods=["GET"])
@with_lock
def home():
    """Joint move to the cell's home pose (cell.yaml robot.home_joints_rad: the recorded eye-in-hand home).
    PTP, RRTConnect as fallback, velocity=0.3, acceleration=0.1 (0.01..0.5 scalings). Not subject to the big-swing
    guard. WARNING: moves the arm."""
    try:
        vel, acc = parse_speed("0.3", "0.1")
    except (TypeError, ValueError) as e:
        return jsonify({"error": "bad home args", "msg": str(e)}), 400
    C.motion.clear_stop()
    r = C.motion.move_joints(C.cell.home_q, vel=vel, acc=acc)
    if r["executed"]:
        return jsonify({"status": "homed", "msg": "arm moved to the home joint pose", "planner_used": r["planner_used"],
                        "velocity": vel, "acceleration": acc,
                        "planning_time": str(r["planning_time"]), "home_rad": C.cell.home_q}), 200
    return jsonify({"status": "failed", "msg": "home motion failed", "planner_tried": ["PTP", "RRTConnect"],
                    "plan_error_codes": r.get("plan_error_codes"), "last_error": last_error()}), 500


def _pose_to_save():
    """The current joints, if they make a usable saved pose: 409 while moving, near a joint limit or in collision."""
    q = C.motion.current_q()
    js = C.ros.joint_state(C.cell.arm_joints)
    speed = max(abs(js[n][1] or 0.0) for n in C.cell.arm_joints)
    if speed > 0.01:
        raise err(409, "arm_moving", f"the arm is moving ({speed:.3f} rad/s); save the pose once it stands still")
    near = C.cell.near_limits(q)
    if near:
        raise err(409, "joint_near_limit", "this pose is too close to a joint limit: " +
                  ", ".join(b["name"] for b in near))
    valid, contacts = C.motion.check_state(q)
    if not valid:
        raise err(409, "in_collision", "this pose collides with the planning scene: " +
                  "; ".join(C.motion.contact_pairs(contacts)))
    return [float(v) for v in q]


POSE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _.-]{0,39}")


def _load_poses():
    """{name: {joints_rad, saved_at}} from the state directory. A damaged file is an error, so saving cannot wipe it."""
    try:
        with open(C.poses_path) as f:
            d = json.load(f)
        if not isinstance(d, dict):
            raise ValueError("not an object")
        return d
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        raise err(500, "poses_file_damaged", f"{C.poses_path} cannot be read: {e}")


def _write_poses(poses):
    tmp = C.poses_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(poses, f, indent=1)
    os.replace(tmp, C.poses_path)


def _pose_entry(name, p):
    q = [float(v) for v in p["joints_rad"]]
    return {"name": name, "joints_rad": q, "joints_deg": [round(math.degrees(v), 2) for v in q],
            "tcp": tcp_pose(q), "saved_at": p.get("saved_at")}


@bp.route("/robot/poses", methods=["GET"])
def poses_list():
    """The saved named poses: {poses: [{name, joints_rad, joints_deg, tcp {position, orientation}, saved_at}]}."""
    return jsonify({"poses": [_pose_entry(n, p) for n, p in sorted(_load_poses().items(), key=lambda kv: kv[0].lower())]}), 200


@bp.route("/robot/poses", methods=["POST"])
@with_lock
def poses_save():
    """Save the arm's CURRENT joints under a name: JSON {"name": "pick 1", "overwrite": false}. Letters, digits, space,
    _ . - (up to 40). Kept across restarts. Does not move the arm. 409 if the name exists without overwrite, or while
    the arm moves, near a joint limit or in collision. Go there with GET /control/goto_pose?name=."""
    d = request.get_json(silent=True)
    name = d.get("name") if isinstance(d, dict) else None
    name = name.strip() if isinstance(name, str) else ""
    if not POSE_NAME.fullmatch(name):
        raise err(400, "bad_name", "name needs 1 to 40 characters: letters, digits, space, _ . - (starting with a letter or digit)")
    poses = _load_poses()
    if name in poses and d.get("overwrite") is not True:
        raise err(409, "pose_exists", f"a pose named {name!r} exists; send overwrite=true to replace it")
    poses[name] = {"joints_rad": _pose_to_save(), "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    _write_poses(poses)
    log.info("pose %r saved: %s", name, poses[name]["joints_rad"])
    return jsonify({"status": "saved", **_pose_entry(name, poses[name])}), 200


@bp.route("/robot/poses/<name>", methods=["DELETE"])
@with_lock
def poses_delete(name):
    """Delete a saved pose. Does not move the arm."""
    poses = _load_poses()
    if name not in poses:
        raise err(404, "unknown_pose", f"no saved pose named {name!r}")
    del poses[name]
    _write_poses(poses)
    return jsonify({"status": "deleted", "name": name}), 200


def _calibration_in_use(kin):
    """Does the running robot description have these values? Joint origins, since mock hardware leaves out the hash."""
    import xml.etree.ElementTree as ET
    joints = {j.get("name"): j for j in ET.fromstring(C.ros.urdf).findall("joint")}
    pairs = (("shoulder_pan_joint", "shoulder"), ("shoulder_lift_joint", "upper_arm"), ("elbow_joint", "forearm"),
             ("wrist_1_joint", "wrist_1"), ("wrist_2_joint", "wrist_2"), ("wrist_3_joint", "wrist_3"))
    for joint, link in pairs:
        j = joints.get(C.cell.prefix + joint)
        origin = j.find("origin") if j is not None else None
        if origin is None:
            return False
        have = [float(v) for v in origin.get("xyz", "0 0 0").split()]
        want = [kin[link][a] for a in "xyz"]
        if max(abs(x - y) for x, y in zip(have, want)) > 1e-6:
            return False
    return True


@bp.route("/robot/calibration", methods=["GET"])
def robot_calibration():
    """The arm's stored factory calibration. {available, file, hash, kinematics {shoulder.. wrist_3: {x, y, z, roll, pitch,
    yaw}, hash}, source {serial, model, polyscope, read_at, calibration_status, checksum, dh}, applied (the running robot
    description uses it), matches_robot (it matches what the controller reports now; null on mock hardware or when the
    controller cannot be reached)}. format=yaml returns the file itself, ready for kinematics_params_file. 404 when none
    is stored: tools/save_calibration.py reads it from the arm."""
    import ur_calibration
    path = C.cell.calibration_file
    if not path or not os.path.exists(path):
        raise err(404, "no_calibration", "no calibration is stored; run tools/save_calibration.py (./run.sh save-calibration)")
    with open(path) as f:
        text = f.read()
    if request.args.get("format") == "yaml":
        return text, 200, {"Content-Type": "application/yaml; charset=utf-8"}
    if request.args.get("format") not in (None, "json"):
        raise err(400, "bad_request", "format must be json or yaml")
    doc = yaml.safe_load(text)
    h = doc["kinematics"]["hash"]
    matches = None
    if not C.mock:
        try:
            matches = ur_calibration.calibration_hash(ur_calibration.read_kinematics(C.cell.robot_ip, timeout_s=3.0)) == h
        except (OSError, TimeoutError) as e:
            log.warning("could not read the controller's calibration: %s", e)
    return jsonify({"available": True, "file": path, "hash": h, "kinematics": doc["kinematics"], "source": doc.get("source"),
                    "applied": _calibration_in_use(doc["kinematics"]), "matches_robot": matches}), 200


def _home_body():
    c = C.cell
    return {"home_rad": c.home_q, "home_deg": [math.degrees(v) for v in c.home_q],
            "source": "saved" if c.home_saved_at else "config", "saved_at": c.home_saved_at,
            "config_home_rad": c.config_home_q}


@bp.route("/robot/home", methods=["GET"])
def home_get():
    """The home pose /control/home goes to: home_rad, home_deg, source (saved | config), saved_at."""
    return jsonify(_home_body()), 200


@bp.route("/robot/home", methods=["POST"])
@with_lock
def home_save():
    """Save the arm's CURRENT joints as the home pose (kept across restarts in the state directory). Does not move
    the arm. Refused (409) while the arm moves, near a joint limit, or in collision with the planning scene."""
    q = _pose_to_save()
    c = C.cell
    saved_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    tmp = C.home_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"joints_rad": [float(v) for v in q], "joint_names": c.arm_joints, "ur_type": c.ur_type,
                   "saved_at": saved_at}, f, indent=1)
    os.replace(tmp, C.home_path)
    c.home_q, c.home_saved_at = [float(v) for v in q], saved_at
    log.info("home pose saved: %s", c.home_q)
    return jsonify(dict(_home_body(), status="saved")), 200


@bp.route("/robot/home", methods=["DELETE"])
@with_lock
def home_reset():
    """Forget the saved home pose and go back to robot.home_joints_rad in the cell config. Does not move the arm."""
    if os.path.exists(C.home_path):
        os.remove(C.home_path)
    C.cell.home_q, C.cell.home_saved_at = list(C.cell.config_home_q), None
    return jsonify(dict(_home_body(), status="reset")), 200


@bp.route("/control/stop", methods=["GET"])
def stop():
    """Stop any ongoing motion (cancels the running trajectory; the arm decelerates) and any running gripper
    program, and suppress the auto-recovery retry: the in-flight request returns outcome=stopped. Lock-free."""
    n = C.motion.stop()
    C.gripper.stop()
    return jsonify({"status": "stopped", "msg": "Robot stopped", "trajectories_cancelled": n}), 200


@bp.route("/recover", methods=["GET", "POST"])
def recover():
    """Clear what software may clear: unlock a protective stop (the controller refuses this in the first 5 s),
    close safety popups, and resend the driver's program when it is not running. Emergency / safeguard stops
    need the hardware. 504 if it did not work within 15 s.
    (2026-11-20) Then MoveIt: goals a Stop left active are cleared (the trajectory controller restarts, no motion) and an
    empty trajectory checks that MoveIt takes goals again; if it does not, the API and the ROS side restart (202,
    ~30-60 s). "moveit" in the answer says what was done. 409 while a motion runs."""
    ok, why = C.motion.recover()
    if not ok:
        return jsonify({"status": "timeout", "error": why or "recovery did not complete within timeout",
                        "safety_mode": SAFETY_NAMES.get(C.motion.safety_mode()),
                        "robot_mode": ROBOT_MODE_NAMES.get(C.motion.robot_mode()),
                        "program_running": C.motion.program_running()}), 504
    if not C.lock.acquire(blocking=False):
        return busy()
    import recover as R
    restarting = False
    try:
        code, m = R.run(os.environ.get("UR_STATE_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "state")))
        restarting = code == 202
    finally:
        if not restarting:                  # a restart keeps the lock: no motion may start before the process exits
            C.lock.release()
    if code == 200:
        return jsonify({"status": "recovered", "msg": "Robot recovered: " + m["msg"], "moveit": m}), 200
    return jsonify({"status": m["outcome"], "msg": m["msg"], "moveit": m}), code


@bp.route("/health", methods=["GET"])
def health():
    """Reachability of move_group, the trajectory action, the driver program, the dashboard and the gripper; the
    motion-lock state; robot / safety mode; the last ROS error. Use when the API feels stuck."""
    from moveit_msgs.action import ExecuteTrajectory
    from moveit_msgs.srv import GetMotionPlan
    js = C.ros.joint_state(C.cell.arm_joints)
    move_server = C.ros.action(ExecuteTrajectory, "/execute_trajectory").wait_for_server(timeout_sec=0.1)
    dash_ok = None
    if C.dash is not None:
        try:
            C.dash.running()
            dash_ok = True
        except Exception:      # noqa: BLE001
            dash_ok = False
    return jsonify({
        "move_server": bool(move_server), "grasp_server": C.gripper.available(), "gripper_backend": C.gripper.backend,
        "gripper_model": C.cell.gripper_model, "gripper_name": C.cell.gripper["name"],
        "planner": C.ros.service_ready(GetMotionPlan, "/plan_kinematic_path"),
        "lock_busy": C.lock.locked(), "activity": activity(), "last_error": last_error(),
        "joint_state_age_s": None if js is None else round(time.time() - max(v[3] for v in js.values()), 3),
        "driver_program_running": C.motion.program_running(), "dashboard": dash_ok, "mock_hardware": C.mock,
        "robot_mode": ROBOT_MODE_NAMES.get(C.motion.robot_mode()),
        "safety_mode": SAFETY_NAMES.get(C.motion.safety_mode()),
    }), 200


# ------------------------------------------------------------------ gripper model (web page selector)

def _model_info(model):
    from gripper_select import ROOT
    with open(os.path.join(ROOT, "config", "grippers", model + ".yaml")) as f:
        gm = yaml.safe_load(f)
    g = C.cell.cfg["gripper"]
    block = g.get(model) if isinstance(g.get(model), dict) else {}
    if C.mock:
        control = "simulated (mock hardware)"
    elif model == "rg6" or block.get("type") == "pendant":
        control = f"pendant program {block.get('close_program') or g.get('close_program')}"
    else:
        control = "none on the real arm (gripper endpoints answer 501)"
    return {"model": model, "name": gm["name"], "control": control, "max_width_m": gm["max_width_m"],
            "min_force_n": gm["min_force_n"], "max_force_n": gm["max_force_n"], "default_force_n": gm["default_force_n"]}


@bp.route("/gripper/models", methods=["GET"])
def gripper_models_get():
    """The gripper models this cell knows (config/grippers/), the one in use and where that choice comes from
    (env UR_GRIPPER | web page | cell config), and whether POST /gripper/model may change it."""
    from gripper_select import gripper_models
    forced = C.cell.gripper_model_source == "env UR_GRIPPER"
    return jsonify({"current": C.cell.gripper_model, "source": C.cell.gripper_model_source, "switchable": not forced,
                    "why_not": "the stack was started with UR_GRIPPER set; restart it without to switch here" if forced else None,
                    "models": [_model_info(m) for m in gripper_models()]}), 200


@bp.route("/gripper/model", methods=["POST"])
@with_lock
def gripper_model_set():
    """Switch the gripper model: body {"model": "rg6" | "robotiq_2f85" | ...}. Saved in state/gripper_model, then the
    API and the ROS side (robot model, MoveIt, TCP, limits) restart with it: about 30-60 s, during which the API does
    not answer. Does not move the arm. 409 while anything runs or when env UR_GRIPPER forces the model."""
    from gripper_select import GRIPPER_SELECTION, gripper_models
    model = str((request.get_json(silent=True) or {}).get("model") or "")
    if model not in gripper_models():
        raise err(400, "unknown_model", f"unknown gripper model {model!r}", hint=f"one of {gripper_models()}")
    if C.cell.gripper_model_source == "env UR_GRIPPER":
        raise err(409, "model_forced", f"the stack was started with UR_GRIPPER={C.cell.gripper_model}",
                   hint="restart it without UR_GRIPPER (./run.sh up) to pick the gripper on the web page")
    if model == C.cell.gripper_model:
        return jsonify({"status": "unchanged", "model": model}), 200
    os.makedirs(os.path.dirname(GRIPPER_SELECTION), exist_ok=True)
    tmp = GRIPPER_SELECTION + ".tmp"
    with open(tmp, "w") as f:
        f.write(model + "\n")
    os.replace(tmp, GRIPPER_SELECTION)
    log.warning("gripper model %s -> %s (web page): restarting the API and the ROS side", C.cell.gripper_model, model)

    def _restart():                      # after the answer is out; Docker (restart: unless-stopped) starts it again
        time.sleep(1.0)
        os._exit(3)
    import threading
    threading.Thread(target=_restart, daemon=True).start()
    return jsonify({"status": "restarting", "model": model, "from": C.cell.gripper_model,
                    "msg": f"switching to {_model_info(model)['name']}: the API is back in about 30-60 s"}), 202


# ------------------------------------------------------------------ demo box (/simulation/*)

_BOX = "box"


@bp.route("/simulation/add_box", methods=["GET"])
def add_box():
    """Add the demo box (75 mm cube) between the fingertips, in the TCP frame."""
    obj = {"id": _BOX, "frame_id": C.cell.tcp_link,
           "pose": {"position": [0.0, 0.0, -0.04], "orientation": [0.0, 0.0, 0.0, 1.0]},
           "shapes": [{"type": "box", "size": [0.075, 0.075, 0.075],
                       "pose": {"position": [0.0, 0.0, 0.0], "orientation": [0.0, 0.0, 0.0, 1.0]}}]}
    C.scene_io.apply([("add", _BOX, obj)], C.core.mesh_cache)
    return jsonify({"status": "success", "msg": "box added on the tool"}), 200


@bp.route("/simulation/remove_box", methods=["GET"])
def remove_box():
    """Remove the demo box (never built-in geometry)."""
    C.scene_io.apply([("remove", _BOX, None)], C.core.mesh_cache)
    return jsonify({"status": "success", "msg": "box removed"}), 200


@bp.route("/simulation/attach_box", methods=["GET"])
def attach_box():
    """Attach the demo box to the hand (collision-checked as part of it)."""
    C.scene_io.apply([("attach", _BOX, {"link": C.cell.hand_link, "touch_links": C.cell.touch_links(C.cell.hand_link)})],
                     C.core.mesh_cache)
    return jsonify({"status": "success", "msg": "box attached on the tool"}), 200


@bp.route("/simulation/detach_box", methods=["GET"])
def detach_box():
    """Detach the demo box (it stays in the world where the hand is)."""
    C.scene_io.apply([("detach", _BOX, {"link": C.cell.hand_link})], C.core.mesh_cache)
    return jsonify({"status": "success", "msg": "box detached"}), 200


# ------------------------------------------------------------------ force

@bp.route("/force", methods=["GET"])
def force():
    """Current end-effector wrench from the UR e-series flange F/T sensor: raw / net force and torque (net = after
    tare or compensation), magnitudes, lever arm (|net torque| / |net force|, ~the CoM offset of a held object),
    frame. Lock-free. 503 until the first wrench arrives."""
    d = C.force.get_force()
    return jsonify(d), 200 if d.get("available") else 503


@bp.route("/force/tare", methods=["GET"])
def force_tare():
    """Snapshot the current raw wrench as the baseline (tare with an empty gripper, then grasp to see the weight)."""
    b = C.force.tare()
    if b is None:
        return jsonify({"status": "no_data", "msg": "no wrench received yet; cannot tare"}), 503
    return jsonify({"status": "tared", "baseline": b}), 200


@bp.route("/force/untare", methods=["GET"])
def force_untare():
    """Clear the software baseline (raw values again)."""
    C.force.untare()
    return jsonify({"status": "untared", "msg": "baseline cleared"}), 200


@bp.route("/force/zero_sensor", methods=["GET"])
def force_zero_sensor():
    """Zero the F/T sensor itself (the driver's zero_ftsensor; UR e-series only). Do it with the gripper empty and
    the arm still. Not in the Franka API (its F_ext cannot be zeroed)."""
    from std_srvs.srv import Trigger
    r = C.ros.call(Trigger, "/io_and_status_controller/zero_ftsensor", Trigger.Request(), timeout_s=5.0)
    return jsonify({"status": "zeroed" if r.success else "failed", "msg": r.message}), 200 if r.success else 500


@bp.route("/force/config", methods=["GET"])
def force_config():
    """RViz arrows: scale (m/N, 0.02), threshold (N, 0.5), max_force (20), torque_scale (m/(N m), 0.15),
    torque_threshold (0.05), max_torque (2.0). MarkerArray on /ur_ee_force."""
    try:
        cfg = C.force.set_config(**{k: request.args.get(k) for k in ("scale", "threshold", "max_force", "torque_scale",
                                                                     "torque_threshold", "max_torque")})
    except (TypeError, ValueError) as e:
        return jsonify({"error": "bad params", "msg": str(e)}), 400
    return jsonify({"status": "updated", "config": cfg}), 200


@bp.route("/force/identify/empty", methods=["GET"])
@with_lock
def identify_empty():
    """Empty-gripper pass of the payload identification: captures the current joints as base, visits 5 wrist
    poses, samples the wrench at each, returns to base. Also installs the per-pose residuals as the compensation
    table. WARNING: moves the wrist. Then grasp the object and call /force/identify/loaded."""
    data = C.payload.record_empty()
    n = C.force.set_calibration(C.payload.calibration())
    return jsonify({"status": "empty_recorded", "calibration_points": n, **data}), 200


@bp.route("/force/identify/loaded", methods=["GET"])
@with_lock
def identify_loaded():
    """Loaded pass: the SAME poses as the empty pass, holding the object. WARNING: moves the wrist."""
    try:
        return jsonify({"status": "loaded_recorded", **C.payload.record_loaded()}), 200
    except ValueError as e:
        return jsonify({"error": "sequence", "msg": str(e)}), 409


@bp.route("/force/identify/compute", methods=["GET"])
def identify_compute():
    """Mass (median |dF| / g) and a rough CoM offset (least squares dtau = r x dF) from the two passes."""
    try:
        return jsonify({"status": "ok", **C.payload.compute()}), 200
    except ValueError as e:
        return jsonify({"error": "incomplete", "msg": str(e)}), 409


@bp.route("/force/identify/reset", methods=["GET"])
def identify_reset():
    """Discard the recorded passes."""
    C.payload.reset()
    return jsonify({"status": "reset"}), 200


@bp.route("/force/compensate", methods=["GET"])
def force_compensate():
    """on=1/0: subtract the residual of the nearest calibrated pose (from /force/identify/empty) instead of the
    tare baseline, so net_force is the true external force at the current pose."""
    on = _flag(request.args.get("on"))
    if not C.force.set_compensation(on):
        return jsonify({"error": "no_calibration", "msg": "run /force/identify/empty first to record an "
                        "empty-gripper calibration"}), 409
    return jsonify({"status": "compensation_on" if on else "compensation_off", "compensated": on}), 200


# ------------------------------------------------------------------ robot model facts (/robot/*)

@bp.route("/robot/tf", methods=["GET"])
def robot_tf():
    """Pose of link `to` in link `from` (robot links, default base_link -> tcp) from the URDF FK, for the
    current joints or joints=q1,...,q6 (rad). {pose:{position, orientation:[qx,qy,qz,qw]}, rpy_deg, from, to,
    joints}. Read-only."""
    src, dst = request.args.get("from", C.cell.base_frame), request.args.get("to", C.cell.tcp_link)
    links = set(C.kin.urdf.links)
    for name, v in (("from", src), ("to", dst)):
        if v not in links:
            raise err(404, "unknown_object", f"{name}={v!r} is not a robot link")
    raw = request.args.get("joints")
    if raw is not None:
        try:
            q = [float(v) for v in raw.split(",")]
        except ValueError:
            raise err(400, "bad_request", f"joints must be {C.cell.n_joints} comma-separated numbers (rad)")
        if len(q) != C.cell.n_joints or not all(math.isfinite(v) for v in q):
            raise err(400, "bad_request", f"joints must be {C.cell.n_joints} finite numbers (rad)")
    else:
        q = C.motion.current_q()
    w = C.gripper.state()["width_m"] or 0.0
    extra = C.cell.finger_q(w)
    root = C.cell.planning_frame
    T = np.linalg.inv(C.kin.urdf.fk(src, C.kin.qdict(q, extra), root)) @ C.kin.urdf.fk(dst, C.kin.qdict(q, extra), root)
    r, p, y = geom.matrix_to_euler(T)
    return jsonify({"from": src, "to": dst, "pose": geom.T_to_pose(T),
                    "rpy_deg": [math.degrees(r), math.degrees(p), math.degrees(y)], "joints": list(q),
                    "stamp": time.time()}), 200


@bp.route("/robot/description", methods=["GET"])
def robot_description():
    """URDF and SRDF as move_group uses them (+ sha256), arm joint limits, planning frame, groups, the TCP link,
    the link names -- for offline FK/IK and frame checks."""
    urdf, srdf = C.ros.urdf or "", C.ros.srdf or ""
    return jsonify({"urdf": urdf, "srdf": srdf, "urdf_sha256": hashlib.sha256(urdf.encode()).hexdigest(),
                    "srdf_sha256": hashlib.sha256(srdf.encode()).hexdigest(),
                    "joint_limits": {n: {"lower": lo, "upper": hi} for n, (lo, hi) in zip(C.cell.arm_joints,
                                                                                         C.cell.limits())},
                    "planning_frame": C.cell.planning_frame, "base_frame": C.cell.base_frame,
                    "groups": {"arm": C.cell.group, "hand": "gripper"}, "ee_link": C.cell.tcp_link,
                    "flange_link": C.cell.flange_link, "links": C.kin.urdf.links}), 200


__all__ = ["bp", "with_lock", "traj_points"]
