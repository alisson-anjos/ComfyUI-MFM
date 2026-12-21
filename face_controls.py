"""Named face controls (tongue_out, jaw_open, smile, ...) and head pose controls for the MFM Face Editor.

An expression control is a physical motion of the editor's points on the template head (metres; x towards
the subject's left, y up, z towards the viewer). The direction in GNM's expression space is the smallest
(unit-variance PCA) change that makes that motion while the points it does not name stay put, the same
solve as a drag in the editor. Amount 1.0 is the motion below; the controls add up and scale linearly.

Pose controls move the whole head after GNM, in camera space: move_x / move_y in face sizes, scale, and
yaw / pitch / roll in degrees, around the head's centre.
"""
from __future__ import annotations

import numpy as np

# name -> (description, {handle name: (dx, dy, dz)}, handle names that may move freely)
_MOUTH_FREE = ("mouth corner R", "mouth corner L", "upper lip R", "upper lip mid", "upper lip L",
               "lower lip R", "lower lip mid", "lower lip L", "tongue tip", "tongue top", "cheek R", "cheek L")
EXPRESSION_CONTROLS: dict[str, tuple[str, dict, tuple]] = {
    "jaw_open": ("Opens the mouth by dropping the jaw (1.0 = wide open).",
                 {"chin": (0, -0.025, -0.006), "jaw R": (0, -0.02, -0.004), "jaw L": (0, -0.02, -0.004),
                  "lower lip mid": (0, -0.022, 0), "upper lip mid": (0, 0, 0)}, _MOUTH_FREE),
    "tongue_out": ("Sticks the tongue out of the mouth (1.0 = fully out, over the lower lip).",
                   {"tongue tip": (0, -0.014, 0.035), "tongue top": (0, -0.006, 0.02),
                    "lower lip mid": (0, -0.012, 0), "chin": (0, -0.014, -0.003)}, _MOUTH_FREE),
    "smile": ("Pulls the mouth corners up and out.",
              {"mouth corner L": (0.011, 0.012, -0.006), "mouth corner R": (-0.011, 0.012, -0.006),
               "cheek L": (0.002, 0.006, 0.003), "cheek R": (-0.002, 0.006, 0.003)}, _MOUTH_FREE),
    "frown": ("Pulls the mouth corners down.",
              {"mouth corner L": (0.0, -0.008, 0.0), "mouth corner R": (0.0, -0.008, 0.0)}, _MOUTH_FREE),
    "pucker": ("Pushes the lips forward into a kiss.",
               {"mouth corner L": (-0.008, 0, 0.005), "mouth corner R": (0.008, 0, 0.005),
                "upper lip mid": (0, 0, 0.009), "lower lip mid": (0, 0, 0.009)}, _MOUTH_FREE),
    "mouth_left": ("Moves the mouth to the subject's left (negative: right).",
                   {n: (0.01, 0, 0) for n in ("mouth corner L", "mouth corner R", "upper lip mid",
                                              "lower lip mid")}, _MOUTH_FREE),
    "mouth_stretch": ("Stretches the mouth sideways (corners out, lips thin).",
                      {"mouth corner L": (0.009, 0, -0.002), "mouth corner R": (-0.009, 0, -0.002)}, _MOUTH_FREE),
    "upper_lip_up": ("Raises the upper lip (shows the upper teeth).",
                     {"upper lip L": (0, 0.006, 0.001), "upper lip mid": (0, 0.005, 0.001), "upper lip R": (0, 0.006, 0.001)},
                     _MOUTH_FREE),
    "lower_lip_down": ("Pulls the lower lip down (shows the lower teeth).",
                       {"lower lip L": (0, -0.006, 0.001), "lower lip mid": (0, -0.005, 0.001), "lower lip R": (0, -0.006, 0.001)},
                       _MOUTH_FREE),
    "lips_press": ("Presses the lips together and thins them.",
                   {"upper lip mid": (0, -0.002, -0.001), "lower lip mid": (0, 0.002, -0.001),
                    "upper lip L": (0, -0.002, 0), "upper lip R": (0, -0.002, 0), "lower lip L": (0, 0.002, 0),
                    "lower lip R": (0, 0.002, 0)}, ("cheek R", "cheek L")),
    "funnel": ("Rounds the lips forward and open (an 'oo').",
               {"mouth corner L": (-0.006, 0, 0.004), "mouth corner R": (0.006, 0, 0.004),
                "upper lip mid": (0, 0.003, 0.008), "lower lip mid": (0, -0.004, 0.008)}, _MOUTH_FREE),
    "jaw_side": ("Moves the jaw to the subject's left (negative: right).",
                 {"chin": (0.008, 0, 0), "jaw L": (0.008, 0, 0), "jaw R": (0.008, 0, 0), "lower lip mid": (0.006, 0, 0)},
                 _MOUTH_FREE),
    "jaw_forward": ("Pushes the jaw forward (negative: back).",
                    {"chin": (0, 0, 0.007), "jaw L": (0, 0, 0.006), "jaw R": (0, 0, 0.006), "lower lip mid": (0, 0, 0.006)},
                    _MOUTH_FREE),
    "tongue_side": ("Points the tongue to the subject's left (negative: right).",
                    {"tongue tip": (0.012, 0, 0.004), "tongue top": (0.005, 0, 0)}, _MOUTH_FREE),
    "tongue_up": ("Lifts the tongue tip (negative: down).",
                  {"tongue tip": (0, 0.012, -0.002), "tongue top": (0, 0.005, 0)}, _MOUTH_FREE),
    "tongue_wide": ("Widens and flattens the tongue (negative: narrow).",
                    {"tongue L": (0.004, -0.001, 0), "tongue R": (-0.004, -0.001, 0)}, _MOUTH_FREE),
    "tongue_curl": ("Curls the tongue tip up and back (negative: down and under).",
                    {"tongue tip": (0, 0.008, -0.008), "tongue top": (0, 0.002, 0.002)}, _MOUTH_FREE),
    "cheek_puff": ("Puffs both cheeks out.",
                   {"cheek L": (0.006, 0, 0.003), "cheek R": (-0.006, 0, 0.003)},
                   ("mouth corner R", "mouth corner L", "upper lip mid", "lower lip mid")),
    "cheek_raise": ("Raises the cheeks (the start of a real smile).",
                    {"cheek L": (0, 0.005, 0.001), "cheek R": (0, 0.005, 0.001)},
                    ("lower lid L", "lower lid R", "mouth corner R", "mouth corner L")),
    "nose_wrinkle": ("Wrinkles the nose: nose up, upper lip up.",
                     {"nose tip": (0, 0.002, 0), "upper lip mid": (0, 0.003, 0)}, _MOUTH_FREE + ("cheek R", "cheek L")),
    "blink_L": ("Closes the subject's left eye.", None, ()),
    "blink_R": ("Closes the subject's right eye.", None, ()),
    "squint_L": ("Narrows the subject's left eye from below.", {"lower lid L": (0, 0.003, 0), "cheek L": (0, 0.002, 0)},
                 ("upper lid L",)),
    "squint_R": ("Narrows the subject's right eye from below.", {"lower lid R": (0, 0.003, 0), "cheek R": (0, 0.002, 0)},
                 ("upper lid R",)),
    "eye_wide_L": ("Opens the subject's left eye wide.", {"upper lid L": (0, 0.003, 0)}, ("brow inner L", "brow mid L", "brow outer L")),
    "eye_wide_R": ("Opens the subject's right eye wide.", {"upper lid R": (0, 0.003, 0)}, ("brow inner R", "brow mid R", "brow outer R")),
    "brow_up": ("Raises both brows.",
                {f"brow {p} {s}": (0, 0.008, 0) for p in ("inner", "mid", "outer") for s in "LR"}, ()),
    "brow_down": ("Lowers and knits both brows.",
                  {"brow inner L": (-0.003, -0.006, 0), "brow inner R": (0.003, -0.006, 0),
                   "brow mid L": (0, -0.004, 0), "brow mid R": (0, -0.004, 0)}, ("brow outer L", "brow outer R")),
    "brow_inner_up": ("Raises the inner ends of the brows (worry, sadness).",
                      {"brow inner L": (0, 0.007, 0), "brow inner R": (0, 0.007, 0)},
                      ("brow mid L", "brow mid R")),
    "brow_up_L": ("Raises the subject's left brow.", {f"brow {p} L": (0, 0.008, 0) for p in ("inner", "mid", "outer")}, ()),
    "brow_up_R": ("Raises the subject's right brow.", {f"brow {p} R": (0, 0.008, 0) for p in ("inner", "mid", "outer")}, ()),
    "pupil_size": ("Dilates the pupils (negative: constricts). GNM's own pupil parameter.", "pupils_000", ()),
}

CONTROL_GROUPS = {
    "Mouth": ("jaw_open", "smile", "frown", "pucker", "funnel", "mouth_left", "mouth_stretch", "upper_lip_up",
              "lower_lip_down", "lips_press"),
    "Jaw": ("jaw_side", "jaw_forward"),
    "Tongue": ("tongue_out", "tongue_side", "tongue_up", "tongue_wide", "tongue_curl"),
    "Cheeks & nose": ("cheek_puff", "cheek_raise", "nose_wrinkle"),
    "Eyes": ("blink_L", "blink_R", "squint_L", "squint_R", "eye_wide_L", "eye_wide_R", "pupil_size"),
    "Brows": ("brow_up", "brow_down", "brow_inner_up", "brow_up_L", "brow_up_R"),
}
_SIGNED = {"mouth_left", "jaw_side", "jaw_forward", "tongue_side", "tongue_up", "tongue_wide", "tongue_curl", "pupil_size"}

# GNM's skeleton: offsets of the joint rotations (degrees, in the parent joint's frame) and of the root translation (cm).
# name -> (joints, axis, range, description); axis yaw / pitch / roll or x / y / z for the translation.
JOINT_CONTROLS: dict[str, tuple] = {
    "gaze_x": ((2, 3), "yaw", 35.0, "Both eyes look to the subject's left (negative: right). Degrees."),
    "gaze_y": ((2, 3), "pitch", 30.0, "Both eyes look up (negative: down). Degrees."),
    "eye_L_x": ((2,), "yaw", 35.0, "The subject's left eye only, sideways. Degrees."),
    "eye_L_y": ((2,), "pitch", 30.0, "The subject's left eye only, up / down. Degrees."),
    "eye_R_x": ((3,), "yaw", 35.0, "The subject's right eye only, sideways. Degrees."),
    "eye_R_y": ((3,), "pitch", 30.0, "The subject's right eye only, up / down. Degrees."),
    "head_yaw": ((1,), "yaw", 60.0, "GNM head joint: turns the head on the neck towards the subject's left. Degrees."),
    "head_pitch": ((1,), "pitch", 40.0, "GNM head joint: nods the head up (negative: down). Degrees."),
    "head_roll": ((1,), "roll", 40.0, "GNM head joint: tilts the head towards the subject's left shoulder. Degrees."),
    "neck_yaw": ((0,), "yaw", 60.0, "GNM neck joint (root): turns neck and head. Degrees."),
    "neck_pitch": ((0,), "pitch", 40.0, "GNM neck joint: tilts neck and head up (negative: down). Degrees."),
    "neck_roll": ((0,), "roll", 40.0, "GNM neck joint: tilts neck and head sideways. Degrees."),
    "root_x": ((0,), "x", 10.0, "GNM root translation towards the subject's left. Centimetres."),
    "root_y": ((0,), "y", 10.0, "GNM root translation up. Centimetres."),
    "root_z": ((0,), "z", 20.0, "GNM root translation towards the camera side of the head. Centimetres."),
}
JOINT_GROUPS = {"Gaze": ("gaze_x", "gaze_y", "eye_L_x", "eye_L_y", "eye_R_x", "eye_R_y"),
                "Head joint": ("head_yaw", "head_pitch", "head_roll"),
                "Neck joint": ("neck_yaw", "neck_pitch", "neck_roll"),
                "Root": ("root_x", "root_y", "root_z")}


def joints_at(keys: list[dict], t: int, weight_fn) -> dict:
    """Weighted sum of the keys' joint offsets at frame t."""
    out: dict[str, float] = {}
    for k in keys:
        js = k.get("joints") or {}
        if not js:
            continue
        w = float(weight_fn(k, np.array([t]))[0])
        if w:
            for n, v in js.items():
                if n in JOINT_CONTROLS:
                    out[n] = out.get(n, 0.0) + w * float(v)
    return out


def apply_joints(rotations: np.ndarray, translation: np.ndarray, joints: dict):
    """GNM rotations (J, 3) / translation (3,) with the joint offsets: R_local <- R_offset @ R_local."""
    from .gnm_forward import axis_angle, euler_offset, rotmat

    if not joints or not any(abs(float(v)) > 1e-6 for v in joints.values()):
        return rotations, translation
    rot = np.asarray(rotations, np.float64).reshape(-1, 3).copy()
    tr = np.asarray(translation, np.float64).copy()
    per: dict[int, list] = {}
    for n, v in joints.items():
        js, axis, _, _ = JOINT_CONTROLS[n]
        for j in js:
            per.setdefault(j, [0.0, 0.0, 0.0])
            if axis in ("x", "y", "z"):
                tr["xyz".index(axis)] += float(v) / 100.0
            else:
                per[j][("yaw", "pitch", "roll").index(axis)] += float(v)
    for j, (yw, pt, rl) in per.items():
        if abs(yw) + abs(pt) + abs(rl) > 1e-9:
            rot[j] = axis_angle(euler_offset(yw, pt, rl) @ rotmat(rot[j]))
    return rot.astype(np.float32), tr.astype(np.float32)


POSE_CONTROLS: dict[str, str] = {
    "move_x": "Moves the head right on screen, in face sizes (negative: left).",
    "move_y": "Moves the head down on screen, in face sizes (negative: up).",
    "scale": "Head size on screen: 0.1 = 10% bigger (negative: smaller).",
    "yaw": "Turns the head, degrees (positive: towards the subject's left).",
    "pitch": "Tilts the head, degrees (positive: chin up).",
    "roll": "Rolls the head, degrees (positive: clockwise on screen).",
}


def control_specs() -> list[dict]:
    """Names, kinds, ranges and descriptions: for the editor sliders and the agent's tools."""
    group = {n: g for g, ns in CONTROL_GROUPS.items() for n in ns}
    out = [{"name": n, "kind": "expression", "group": group.get(n, "Other"),
            "min": (-3.0 if n == "pupil_size" else -1.5) if n in _SIGNED else -0.5, "max": 3.0 if n == "pupil_size" else 1.5,
            "description": d} for n, (d, _, _) in EXPRESSION_CONTROLS.items()]
    jgroup = {n: g for g, ns in JOINT_GROUPS.items() for n in ns}
    out += [{"name": n, "kind": "joint", "group": jgroup[n], "min": -r, "max": r, "description": d}
            for n, (_, _, r, d) in JOINT_CONTROLS.items()]
    rng = {"move_x": 0.5, "move_y": 0.5, "scale": 0.5, "yaw": 45.0, "pitch": 30.0, "roll": 30.0}
    out += [{"name": n, "kind": "pose", "group": "Camera offset", "min": -rng[n], "max": rng[n], "description": d}
            for n, d in POSE_CONTROLS.items()]
    return out


def _blink_direction(basis: np.ndarray, template: np.ndarray, groups: dict, side: str) -> np.ndarray:
    """The whole upper lid of one eye comes down onto the lower lid (every lid vertex is a target)."""
    sgn = 1.0 if side == "L" else -1.0
    lid = groups.get("eyelid_keepabove")
    eye = groups.get("left_eye" if side == "L" else "right_eye")
    m = lid & (np.sign(template[:, 0]) == sgn)
    idx = np.where(m)[0]
    cy = float(np.percentile(template[idx, 1], 35))  # where the lids meet when closed
    if eye is not None and eye.any():
        cy = min(cy, float(template[eye, 1].mean()) - 0.001)
    y = template[idx, 1]
    upper = y > cy
    dy = np.where(upper, (cy - y) * 0.95, (cy - y) * 0.6)
    target = np.zeros((len(idx), 3))
    target[:, 1] = dy
    sub = idx[:: max(1, len(idx) // 120)]
    tsub = target[:: max(1, len(idx) // 120)]
    B = basis[:, sub].astype(np.float64)
    E = B.shape[0]
    A = B.transpose(1, 2, 0).reshape(-1, E)
    ww = np.full(A.shape[0], 1.0 / 0.001 ** 2)
    g = A.T @ (ww * tsub.reshape(-1))
    small = np.diag(1.0 / ww) + A @ A.T
    return (g - A.T @ np.linalg.solve(small, A @ g)).astype(np.float32)


def expression_directions(basis: np.ndarray, template: np.ndarray, handles: list[dict],
                          groups: dict | None = None, expression_names: list | None = None) -> dict[str, np.ndarray]:
    """(E,) direction per expression control, from the motions above."""
    names = [h["name"] for h in handles]
    idx = np.array([h["vertex"] for h in handles])
    B = basis[:, idx].astype(np.float64)  # (E, n, 3)
    E = B.shape[0]
    out = {}
    for cname, (_, motion, free) in EXPRESSION_CONTROLS.items():
        if isinstance(motion, str):  # one of GNM's own parameters (by name)
            if expression_names and motion in expression_names:
                d = np.zeros(E, np.float32)
                d[expression_names.index(motion)] = 1.0
                out[cname] = d
            continue
        if motion is None and groups is not None and groups.get("eyelid_keepabove") is not None:
            out[cname] = _blink_direction(basis, template, groups, cname[-1])
            continue
        if motion is None:  # blink without lid groups: centre of the upper lid onto the lower lid
            side = cname[-1]
            up, lo = names.index(f"upper lid {side}"), names.index(f"lower lid {side}")
            gap = template[handles[lo]["vertex"]] - template[handles[up]["vertex"]]
            motion = {f"upper lid {side}": tuple(gap * 0.9), f"lower lid {side}": tuple(-gap * 0.1)}
        target = np.zeros((len(idx), 3))
        w = np.full(len(idx), 1.0 / 0.0015 ** 2)  # unnamed points stay within ~1.5 mm
        for n in free:
            if n in names:
                w[names.index(n)] = 1.0 / 0.02 ** 2
        for n, d in motion.items():
            if n in names:
                target[names.index(n)] = d
                w[names.index(n)] = 1.0 / 0.001 ** 2
        A = B.transpose(1, 2, 0).reshape(-1, E)  # (3n, E)
        ww = np.repeat(w, 3)
        g = A.T @ (ww * target.reshape(-1))
        small = np.diag(1.0 / ww) + A @ A.T  # Woodbury, prior weight 1
        out[cname] = (g - A.T @ np.linalg.solve(small, A @ g)).astype(np.float32)
    return out


def key_controls_delta(key: dict, directions: dict[str, np.ndarray], dim: int) -> np.ndarray:
    d = np.zeros(dim, np.float32)
    for n, v in (key.get("controls") or {}).items():
        if n in directions:
            d += float(v) * directions[n]
    return d


def _rot(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Rotation in OpenCV camera space (x right, y down, z forward)."""
    y, p, r = np.radians([yaw, pitch, roll])
    Ry = np.array([[np.cos(y), 0, -np.sin(y)], [0, 1, 0], [np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), np.sin(p)], [0, -np.sin(p), np.cos(p)]])
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return Rz @ Rx @ Ry


def pose_at(keys: list[dict], t: int, weight_fn) -> dict:
    """Weighted sum of the keys' pose offsets at frame t."""
    out: dict[str, float] = {}
    for k in keys:
        pose = k.get("pose") or {}
        if not pose:
            continue
        w = float(weight_fn(k, np.array([t]))[0])
        if w:
            for n, v in pose.items():
                out[n] = out.get(n, 0.0) + w * float(v)
    return out


def pose_params(verts: np.ndarray, pose: dict, centre_mask: np.ndarray):
    """(R, c, c2): a vertex v moves to (v - c) @ R.T + c2. None when there is no pose offset."""
    if not pose or not any(abs(float(v)) > 1e-6 for v in pose.values()):
        return None
    v = verts[centre_mask].astype(np.float64)
    c = v.mean(0)
    size = float(np.ptp(v[:, 0]))  # head width in metres ~ one face size
    R = _rot(pose.get("yaw", 0.0), pose.get("pitch", 0.0), pose.get("roll", 0.0))
    s = 1.0 + float(pose.get("scale", 0.0))
    z = c[2] / max(s, 0.2)  # bigger on screen = nearer to the camera
    c2 = np.array([c[0] * z / c[2] + float(pose.get("move_x", 0.0)) * size * z / c[2],
                   c[1] * z / c[2] + float(pose.get("move_y", 0.0)) * size * z / c[2], z])
    return R, c, c2


def apply_pose(verts: np.ndarray, pose: dict, centre_mask: np.ndarray) -> np.ndarray:
    """Rigid head offset of one frame's camera-space vertices (V, 3)."""
    pp = pose_params(verts, pose, centre_mask)
    if pp is None:
        return verts
    R, c, c2 = pp
    return ((verts.astype(np.float64) - c) @ R.T + c2).astype(np.float32)
