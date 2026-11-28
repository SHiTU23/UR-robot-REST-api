"""Time a path through joint waypoints as ONE trajectory that does not stop at the waypoints (2026-11-27).

Why: a client that sends one goto_joints per waypoint (pipeFit's pick: waypoints every 3-5 cm) gets one plan per
waypoint, each starting and ending at rest, plus a dry run and a plan before each; the arm stops at every
waypoint. Here the waypoints are the path, so the arm goes through all of them in one motion.

The path: straight joint-space lines between the waypoints (what a client's collision check between waypoints
covers, e.g. /plan/check_trajectory), each corner rounded by a quadratic Bezier that starts and ends on the two
lines at most BLEND_FRACTION of the shorter line and BLEND_MAX_RAD from the corner. So the path passes within a
small distance of every inner waypoint (exactly through the first and the last) and its tangent is continuous:
no direction change at a finite speed.

The timing: a time-optimal phase-plane profile along the path (forward and backward integration of the path
speed sdot, as TOTG / Pfeiffer-Johanni): every joint within velocity_scaling x its URDF velocity limit (per
segment, so a slow last approach slows down without stopping) and acceleration_scaling x its acceleration limit,
both terms of q'' = q_s'' sdot^2 + q_s' sddot counted. Starts and ends at rest.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import numpy as np

BLEND_FRACTION = 0.4      # a corner's blend reaches at most this far along each of its two lines (fraction of the shorter)
BLEND_MAX_RAD = 0.05      # ... and at most this far (joint space, Euclidean) from the corner
DS_RAD = 0.002            # phase-plane grid along the path (Euclidean joint-space length)
SAMPLE_DT_S = 0.02        # the trajectory's point spacing in time
MAX_ACC_RAD_S2 = 5.0      # every UR joint's acceleration limit in ur_moveit_config/config/joint_limits.yaml (MoveIt's scaling base)
DUP_RAD = 1e-6            # consecutive waypoints closer than this are one


def urdf_velocity_limits(urdf_xml: str, joints) -> list:
    """the <limit velocity=> of each joint (rad/s); 1.0 where the URDF has none"""
    root = ET.fromstring(urdf_xml)
    # only the robot's own <joint>s (children of <robot>): the ros2_control block repeats the names without a <limit>,
    # and taking those gave 1.0 rad/s for every joint (a UR10e's base is 2.094)
    by = {j.get("name"): j for j in root.findall("joint")}
    out = []
    for n in joints:
        lim = by.get(n).find("limit") if by.get(n) is not None else None
        v = float(lim.get("velocity")) if lim is not None and lim.get("velocity") else 1.0
        out.append(v)
    return out


def _clean(points, vel_scale):
    P, V = [np.asarray(points[0], float)], []
    for q, v in zip(points[1:], vel_scale):
        q = np.asarray(q, float)
        if np.linalg.norm(q - P[-1]) < DUP_RAD:
            if V:
                V[-1] = min(V[-1], v)
            continue
        P.append(q)
        V.append(float(v))
    return P, V


def _pieces(P, V):
    """the path as pieces: ("line", a, b, v) and ("bez", a, c, b, v), each with its length"""
    n = len(P) - 1
    L = [float(np.linalg.norm(P[k + 1] - P[k])) for k in range(n)]
    blend = [0.0] * (n + 1)          # the blend length at inner waypoint k (1..n-1)
    for k in range(1, n):
        blend[k] = min(BLEND_FRACTION * min(L[k - 1], L[k]), BLEND_MAX_RAD)
    out = []
    for k in range(n):
        d = (P[k + 1] - P[k]) / L[k]
        a = P[k] + d * blend[k]
        b = P[k + 1] - d * blend[k + 1]
        if np.linalg.norm(b - a) > 1e-12:
            out.append(("line", a, b, V[k]))
        if k + 1 < n and blend[k + 1] > 0:
            d2 = (P[k + 2] - P[k + 1]) / L[k + 1]
            out.append(("bez", P[k + 1] - d * blend[k + 1], P[k + 1], P[k + 1] + d2 * blend[k + 1], min(V[k], V[k + 1])))
    return out


def _sample(pieces, ds):
    """dense samples along the path: q, dq/ds, d2q/ds2 (s = path length), the velocity scale there"""
    Q, D1, D2, VS = [], [], [], []
    for p in pieces:
        if p[0] == "line":
            _, a, b, v = p
            ln = float(np.linalg.norm(b - a))
            m = max(1, int(math.ceil(ln / ds)))
            t = np.linspace(0.0, 1.0, m + 1)[:-1]
            Q += list(a + np.outer(t, b - a))
            D1 += [(b - a) / ln] * m
            D2 += [np.zeros_like(a)] * m
            VS += [v] * m
        else:
            _, a, c, b, v = p
            # quadratic Bezier B(u) = (1-u)^2 a + 2u(1-u) c + u^2 b; its arc length by dense quadrature, then s-derivatives
            u = np.linspace(0.0, 1.0, 401)
            Bu = 2 * np.outer(1 - u, c - a) + 2 * np.outer(u, b - c)            # dB/du
            sp = np.linalg.norm(Bu, axis=1)
            s_u = np.concatenate([[0.0], np.cumsum((sp[1:] + sp[:-1]) / 2 * np.diff(u))])
            ln = float(s_u[-1])
            m = max(1, int(math.ceil(ln / ds)))
            for s in np.linspace(0.0, ln, m + 1)[:-1]:
                uu = float(np.interp(s, s_u, u))
                Bp = 2 * (1 - uu) * (c - a) + 2 * uu * (b - c)
                Bpp = 2 * (a - 2 * c + b)
                n2 = float(Bp @ Bp)
                nn = math.sqrt(n2)
                Q.append((1 - uu) ** 2 * a + 2 * uu * (1 - uu) * c + uu ** 2 * b)
                D1.append(Bp / nn)
                D2.append((Bpp - Bp * (Bp @ Bpp) / n2) / n2)      # d2q/ds2 of an arc-length parametrised curve
                VS.append(v)
    last = pieces[-1]
    end = last[2] if last[0] == "line" else last[3]
    Q.append(end)
    D1.append(D1[-1])
    D2.append(np.zeros_like(end))
    VS.append(VS[-1])
    return np.array(Q), np.array(D1), np.array(D2), np.array(VS)


def _sddot_range(d1, d2, sd2, amax):
    """the bounds on sddot from |d1 sddot + d2 sd2| <= amax per joint"""
    lo, hi = -math.inf, math.inf
    for a1, a2, am in zip(d1, d2, amax):
        r = a2 * sd2
        if abs(a1) < 1e-12:
            continue
        x, y = (-am - r) / a1, (am - r) / a1
        lo, hi = max(lo, min(x, y)), min(hi, max(x, y))
    return lo, hi


def time_path(points, vel_scale, vmax, acc_scale, amax=None, dt=SAMPLE_DT_S, ds=DS_RAD):
    """points: [q0, q1, ...] (q0 = where the arm is); vel_scale: one per segment (q_k -> q_k+1), 0..1 of vmax;
    vmax: the joints' velocity limits (rad/s); acc_scale: 0..1 of amax (MAX_ACC_RAD_S2 each by default).
    -> (times [s], positions [N x n], velocities [N x n], accelerations [N x n]); one point at q0 when nothing moves."""
    if len(vel_scale) != len(points) - 1:
        raise ValueError("vel_scale needs one value per segment")
    P, V = _clean(points, vel_scale)
    nj = len(P[0])
    if len(P) == 1:
        z = np.zeros((1, nj))
        return np.zeros(1), np.array([P[0]]), z, z
    vmax = np.asarray(vmax, float)
    amax = np.full(nj, MAX_ACC_RAD_S2) if amax is None else np.asarray(amax, float)
    amax = amax * float(acc_scale)
    Q, D1, D2, VS = _sample(_pieces(P, V), ds)
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)          # the grid's real spacing
    N = len(Q)
    # the limit curve: velocity limits, and the speed at which sddot = 0 still keeps every joint's acceleration in range
    cap = np.empty(N)
    for i in range(N):
        c = math.inf
        for j in range(nj):
            if abs(D1[i, j]) > 1e-12:
                c = min(c, VS[i] * vmax[j] / abs(D1[i, j]))
            if abs(D2[i, j]) > 1e-12:
                c = min(c, math.sqrt(amax[j] / abs(D2[i, j])))
        cap[i] = c
    sd2 = np.minimum(cap, 1e9) ** 2                            # sdot^2
    sd2[0] = sd2[-1] = 0.0
    for i in range(N - 1):                                      # forward: accelerate as hard as allowed
        _, hi = _sddot_range(D1[i], D2[i], sd2[i], amax)
        sd2[i + 1] = min(sd2[i + 1], sd2[i] + 2 * max(hi, 0.0) * seg[i])
    for i in range(N - 1, 0, -1):                               # backward: brake in time
        lo, _ = _sddot_range(D1[i], D2[i], sd2[i], amax)
        sd2[i - 1] = min(sd2[i - 1], sd2[i] - 2 * min(lo, 0.0) * seg[i - 1])
    sd = np.sqrt(np.maximum(sd2, 0.0))
    t = np.concatenate([[0.0], np.cumsum(2 * seg / np.maximum(sd[1:] + sd[:-1], 1e-9))])
    # resample at dt; positions on the path, velocities = q_s' sdot, accelerations from sddot = d(sdot^2)/2ds
    T = t[-1]
    m = max(1, int(math.ceil(T / dt)))
    tt = np.linspace(0.0, T, m + 1)
    s_grid = np.concatenate([[0.0], np.cumsum(seg)])
    s_t = np.interp(tt, t, s_grid)
    sddot = np.concatenate([np.diff(sd2) / (2 * np.maximum(seg, 1e-12)), [0.0]])
    pos = np.stack([np.interp(s_t, s_grid, Q[:, j]) for j in range(nj)], axis=1)
    # joint velocities / accelerations on the grid, then in time: a value between two grid values (both within the
    # limits), not the path direction of one grid point times the speed of the next (that overshot by 5 %)
    vg = D1 * sd[:, None]
    ag = D2 * sd2[:, None] + D1 * sddot[:, None]
    vel = np.stack([np.interp(tt, t, vg[:, j]) for j in range(nj)], axis=1)
    acc = np.stack([np.interp(tt, t, ag[:, j]) for j in range(nj)], axis=1)
    vel[0] = vel[-1] = 0.0
    acc[-1] = 0.0
    pos[0], pos[-1] = P[0], P[-1]
    return tt, pos, vel, acc
