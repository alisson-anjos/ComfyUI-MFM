"""MFM Face Editor: edit the expressions of a fitted GNM clip by dragging points, frame by frame.

GNM is linear in its 383 expression parameters before skinning. On a frame, the head's skinning is
close to one rigid motion (R, t), so a point moves by R @ basis[:, v] . d when the expressions move by
d. A drag becomes a small least-squares problem: find the smallest change of expression that takes
the dragged point to the cursor while the other points stay where they are.

Edits are keys: an expression offset at a frame, held for `hold` frames and eased in and out. The
offsets of all keys add up. The node writes an npz with the edited expressions, so the final mesh
comes from GNM itself, not from this approximation.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

# --------------------------------------------------------------------------- edits

def parse_edits(text: str) -> list[dict]:
    try:
        data = json.loads(text or "{}")
    except json.JSONDecodeError:
        return []
    keys = data.get("keys", []) if isinstance(data, dict) else []
    return [k for k in keys if isinstance(k, dict) and "frame" in k]


def key_delta(key: dict, dim: int) -> np.ndarray:
    d = np.zeros(dim, np.float32)
    for i, v in (key.get("delta") or {}).items():
        i = int(i)
        if 0 <= i < dim:
            d[i] = float(v)
    return d


def key_weight(key: dict, t: np.ndarray) -> np.ndarray:
    """Weight of a key over frames t: 1 from `frame` to `frame + hold`, smooth ramps of ease_in / ease_out."""
    f = float(key["frame"])
    hold = max(0.0, float(key.get("hold", 0)))
    ein, eout = max(0.0, float(key.get("ease_in", 6))), max(0.0, float(key.get("ease_out", 6)))
    t = np.asarray(t, np.float32)
    w = np.zeros_like(t)
    w[(t >= f) & (t <= f + hold)] = 1.0
    if ein > 0:
        m = (t < f) & (t > f - ein)
        x = 1.0 - (f - t[m]) / ein
        w[m] = x * x * (3 - 2 * x)
    if eout > 0:
        m = (t > f + hold) & (t < f + hold + eout)
        x = 1.0 - (t[m] - f - hold) / eout
        w[m] = x * x * (3 - 2 * x)
    return w * float(key.get("strength", 1.0))


def key_full_delta(key: dict, dim: int, directions: dict | None) -> np.ndarray:
    """A key's expression offset: its drags plus its named controls."""
    d = key_delta(key, dim)
    if directions:
        from .face_controls import key_controls_delta

        d = d + key_controls_delta(key, directions, dim)
    return d


def edits_delta(keys: list[dict], T: int, dim: int, directions: dict | None = None) -> np.ndarray:
    """(T, dim) expression offsets of all keys."""
    out = np.zeros((T, dim), np.float32)
    t = np.arange(T)
    for k in keys:
        out += key_weight(k, t)[:, None] * key_full_delta(k, dim, directions)[None]
    return out


def parse_identity(text: str) -> dict:
    """The clip's shape edit (GNM identity offsets, {index: value}) from the edits JSON."""
    try:
        data = json.loads(text or "{}")
    except json.JSONDecodeError:
        return {}
    ident = data.get("identity") if isinstance(data, dict) else None
    return {str(k): float(v) for k, v in ident.items()} if isinstance(ident, dict) else {}


def identity_vector(ident: dict, dim: int) -> np.ndarray:
    d = np.zeros(dim, np.float32)
    for i, v in (ident or {}).items():
        if 0 <= int(i) < dim:
            d[int(i)] = float(v)
    return d


def edits_signature(keys: list[dict]) -> str:
    return hashlib.blake2b(json.dumps(keys, sort_keys=True).encode(), digest_size=8).hexdigest()


# --------------------------------------------------------------------------- handles

# (name, region): chosen on the template head (metres, y up, z towards the viewer).
def pick_handles(template: np.ndarray, groups: dict[str, np.ndarray]) -> list[dict]:
    V = template

    def grp(*names):
        m = np.zeros(len(V), bool)
        for n in names:
            g = groups.get(n)
            if g is not None:
                m |= g
        return m

    def best(mask, score):
        idx = np.where(mask)[0]
        if not len(idx):
            return None
        return int(idx[np.argmax(score(V[idx]))])

    def near_x(mask, x0, tol):
        return mask & (np.abs(V[:, 0] - x0) < tol)

    out: list[dict] = []

    def add(name, region, v):
        if v is not None:
            out.append({"name": name, "region": region, "vertex": v})

    up, lo = grp("upper_lip"), grp("lower_lip")
    lips = up | lo
    add("mouth corner R", "mouth", best(lips, lambda p: -p[:, 0]))
    add("mouth corner L", "mouth", best(lips, lambda p: p[:, 0]))
    for x0, nm in ((-0.011, "R"), (0.0, "mid"), (0.011, "L")):
        add(f"upper lip {nm}", "mouth", best(near_x(up, x0, 0.003), lambda p: p[:, 1] + 0.5 * p[:, 2]))
        add(f"lower lip {nm}", "mouth", best(near_x(lo, x0, 0.003), lambda p: -p[:, 1] + 0.5 * p[:, 2]))
    add("tongue tip", "tongue", best(grp("tongue_tip"), lambda p: p[:, 2]))
    add("tongue top", "tongue", best(grp("tongue_middle"), lambda p: p[:, 1] + p[:, 2]))
    tongue = grp("tongue")
    if tongue.any():
        zt = V[tongue, 2]
        front = tongue & (V[:, 2] > np.percentile(zt, 60))  # the front half: its edges
        add("tongue L", "tongue", best(front, lambda p: p[:, 0] + 0.3 * p[:, 1]))
        add("tongue R", "tongue", best(front, lambda p: -p[:, 0] + 0.3 * p[:, 1]))
    lt = grp("lower_teeth_and_gums")
    if lt.any():  # the lower teeth follow the jaw: dragging them drags the jaw
        add("lower teeth", "jaw", best(near_x(lt, 0.0, 0.004), lambda p: p[:, 1] + p[:, 2]))
    chin = grp("chin_region")
    add("chin", "jaw", best(near_x(chin, 0.0, 0.004), lambda p: -p[:, 1] + p[:, 2]))
    add("jaw R", "jaw", best(near_x(chin, -0.024, 0.005), lambda p: -p[:, 1]))
    add("jaw L", "jaw", best(near_x(chin, 0.024, 0.005), lambda p: -p[:, 1]))
    for side, sgn in (("R", -1.0), ("L", 1.0)):
        brow = grp("right_brow_region" if sgn < 0 else "left_brow_region")
        xs = V[brow, 0] if brow.any() else np.zeros(1)
        lo_x, hi_x = (xs.max(), xs.min()) if sgn < 0 else (xs.min(), xs.max())
        for frac, nm in ((0.15, "inner"), (0.5, "mid"), (0.85, "outer")):
            x0 = lo_x + (hi_x - lo_x) * frac
            add(f"brow {nm} {side}", "brows", best(near_x(brow, x0, 0.005), lambda p: p[:, 1] + p[:, 2]))
        eye = grp("right_eye" if sgn < 0 else "left_eye")
        cx = float(V[eye, 0].mean()) if eye.any() else sgn * 0.032
        lid = near_x(grp("eyelid_keepabove") & (np.sign(V[:, 0]) == sgn), cx, 0.004)
        add(f"upper lid {side}", "eyes", best(lid, lambda p: p[:, 1]))
        add(f"lower lid {side}", "eyes", best(lid, lambda p: -p[:, 1]))
        cheek = grp("right_cheek_region" if sgn < 0 else "left_cheek_region")
        add(f"cheek {side}", "cheeks", best(cheek, lambda p: p[:, 2]))
    add("nose tip", "nose", best(grp("nose_region"), lambda p: p[:, 2]))
    for side, name in (("L", "left_eye"), ("R", "right_eye")):  # the front of each eyeball: drag = gaze (joints)
        add(f"pupil {side}", "gaze", best(grp(name), lambda p: p[:, 2]))
    return out


# --------------------------------------------------------------------------- session

def _kabsch(a: np.ndarray, b: np.ndarray):
    """R, t with b ~ a @ R.T + t."""
    ca, cb = a.mean(0), b.mean(0)
    h = (a - ca).T @ (b - cb)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return r, cb - ca @ r.T


def _jpeg(img: np.ndarray, quality: int = 88) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


@dataclass
class Session:
    npz: str
    posed: np.ndarray  # (T, V, 3) camera space, unedited
    neutral: np.ndarray  # (V, 3) unposed head, zero expression
    expr: np.ndarray  # (T, E) fitted expressions
    basis: np.ndarray  # (E, V, 3)
    K: np.ndarray
    size: tuple[int, int]
    fps: float
    handles: list[dict]
    rigid_mask: np.ndarray
    render_frame: object  # callable(verts (V,3), background|None, W, H, fx) -> (mesh, overlay)
    frames: np.ndarray | None = None  # (T, h, w, 3) uint8 preview-size video
    directions: dict = field(default_factory=dict)  # named expression controls -> (E,)
    centre_mask: np.ndarray | None = None  # vertices whose centre the head pose turns around
    frames_full: np.ndarray | None = None  # (T, H, W, 3) uint8 video at fit size (agent views)
    triangles: np.ndarray | None = None  # (F, 3) mesh faces, for the editor's 3D view
    vertex_colors: np.ndarray | None = None  # (V, 3) linear RGB 0..1 (the render's color_mode)
    preview_long: int = 640
    gnm: object = None  # gnm_forward.GNMForward: exact preview of any GNM parameter
    identity: np.ndarray | None = None  # (I,) fitted identity
    rotations: np.ndarray | None = None  # (T, J, 3) fitted joint rotations (axis-angle)
    translation: np.ndarray | None = None  # (T, 3)
    extrinsics: np.ndarray | None = None  # (4, 4) world -> camera
    identity_edit: np.ndarray | None = None  # (I,) shape offset of the whole clip (from the edits)
    parts: np.ndarray | None = None  # (V,) uint8: 0 skin, 1 eyes, 2 teeth and gums, 3 tongue (the x-ray view)
    landmarks: list = field(default_factory=list)  # GNM's 729 landmarks: {"vertex", "region"} (drag ids DENSE + j)
    landmark_edges: list = field(default_factory=list)  # their wireframe, pairs of landmark indices
    lock: threading.Lock = field(default_factory=threading.Lock)
    _rigid: dict = field(default_factory=dict)
    _ctl_regions: dict | None = None
    _base: dict = field(default_factory=dict)

    @property
    def T(self) -> int:
        return self.posed.shape[0]

    @property
    def preview_size(self) -> tuple[int, int]:
        W, H = self.size
        s = self.preview_long / max(W, H)
        return max(2, int(round(W * s)) // 2 * 2), max(2, int(round(H * s)) // 2 * 2)

    def rigid(self, t: int):
        r = self._rigid.get(t)
        if r is None:
            m = self.rigid_mask
            canon = self.neutral[m] + np.einsum("e,evc->vc", self.expr[t], self.basis[:, m])
            r = _kabsch(canon.astype(np.float64), self.posed[t, m].astype(np.float64))
            self._rigid[t] = r
        return r

    def pose_at(self, keys: list[dict], t: int) -> dict:
        from .face_controls import pose_at

        return pose_at(keys, t, key_weight)

    def joints_at(self, keys: list[dict], t: int) -> dict:
        from .face_controls import joints_at

        return joints_at(keys, t, key_weight)

    @property
    def exact(self) -> bool:
        return self.gnm is not None and self.rotations is not None

    def params(self, t: int, delta: np.ndarray, joints: dict | None):
        """GNM parameters of frame t with the edits: (identity, expression, rotations, translation)."""
        from .face_controls import apply_joints

        r, tr = apply_joints(self.rotations[t], self.translation[t], joints or {})
        idn = self.identity if self.identity_edit is None else self.identity + self.identity_edit
        return idn, self.expr[t] + delta, r, tr

    def _edited(self, delta, joints) -> bool:
        return bool(np.any(delta) or (joints and any(abs(float(v)) > 1e-6 for v in joints.values()))
                    or (self.identity_edit is not None and np.any(self.identity_edit)))

    def _base_world(self, t: int) -> np.ndarray:
        b = self._base.get(t)
        if b is None:
            b = self.gnm(self.identity, self.expr[t], self.rotations[t], self.translation[t])
            if len(self._base) > 64:
                self._base.pop(next(iter(self._base)))
            self._base[t] = b
        return b

    def verts(self, t: int, delta: np.ndarray, pose: dict | None = None, joints: dict | None = None) -> np.ndarray:
        """Edited camera-space vertices of frame t. With the GNM model loaded this is GNM itself (expressions,
        joints, root, identity); the fitted vertices plus the exact change, so a clean prior keeps its look."""
        v = self.posed[t]
        if self.exact:
            if self._edited(delta, joints):
                new = self.gnm(*self.params(t, delta, joints))
                Rc = self.extrinsics[:3, :3].astype(np.float32)
                v = (v + (new - self._base_world(t)) @ Rc.T).astype(np.float32)
        elif np.any(delta):
            R, _ = self.rigid(t)
            d = np.tensordot(delta, self.basis, axes=(0, 0))  # (V, 3)
            v = (v + d @ R.T.astype(np.float32)).astype(np.float32)
        if pose and self.centre_mask is not None:
            from .face_controls import apply_pose

            v = apply_pose(v, pose, self.centre_mask)
        return v

    def handle_world(self, t: int, idx, delta, joints) -> np.ndarray:
        """Camera-space positions of a few vertices with the edits (before the camera-space pose offset)."""
        idx = np.asarray(idx, np.int64)
        P = self.posed[t, idx].astype(np.float64)
        if self.exact and self._edited(delta, joints):
            Rc = self.extrinsics[:3, :3].astype(np.float64)
            base = self.gnm.points(idx, self.identity, self.expr[t], self.rotations[t], self.translation[t])
            P = P + (self.gnm.points(idx, *self.params(t, delta, joints)) - base) @ Rc.T
        return P

    def project(self, X: np.ndarray) -> np.ndarray:
        K = self.K
        z = np.maximum(X[:, 2], 1e-4)
        return np.stack([K[0, 0] * X[:, 0] / z + K[0, 2], K[1, 1] * X[:, 1] / z + K[1, 2]], 1)

    def handle_points(self, t: int, delta: np.ndarray, pose: dict | None = None, joints: dict | None = None) -> np.ndarray:
        idx = [h["vertex"] for h in self.handles]
        return self.project(self.verts(t, delta, pose, joints)[idx])

    def frame(self, t: int, keys: list[dict], overlay: bool) -> dict:
        t = int(np.clip(t, 0, self.T - 1))
        delta, pose = self.delta_at(keys, t), self.pose_at(keys, t)
        W, H = self.size
        pw, ph = self.preview_size
        s = pw / W
        bg = self.frames[t] if (overlay and self.frames is not None) else None
        v = self.verts(t, delta, pose, self.joints_at(keys, t))
        mesh, over = self.render_frame(v, bg, pw, ph, float(self.K[0, 0]) * s)
        pts = self.project(v[[h["vertex"] for h in self.handles]]) * s
        out = {"t": t, "mesh": _jpeg(over if (overlay and over is not None) else mesh),
               "points": pts.round(2).tolist()}
        if self.frames is not None:
            out["video"] = _jpeg(self.frames[t])
        return out

    def delta_at(self, keys: list[dict], t: int, skip: int | None = None) -> np.ndarray:
        E = self.basis.shape[0]
        d = np.zeros(E, np.float32)
        for i, k in enumerate(keys):
            if i == skip:
                continue
            w = float(key_weight(k, np.array([t]))[0])
            if w:
                d += w * key_full_delta(k, E, self.directions)
        return d

    def solve(self, t: int, keys: list[dict], key_index: int, drags: dict[int, tuple],
              stiffness: float = 1.0, mode: str = "free") -> dict:
        """New delta of keys[key_index] so the dragged handles (preview px, or camera-space metres from the 3D view)
        reach their targets at frame t.

        The expression parameters are unit-variance coefficients, so a plain L2 prior on the change keeps the face
        plausible. Errors are measured in face sizes: the same drag behaves the same on a close-up and on a wide shot.
        Points of related regions (mouth, jaw and tongue; brows and eyes) may follow a dragged point; the others stay
        where they are. GNM is linear in the expressions before skinning, so with the joints of this frame fixed a
        point moves by (its skinning rotation) @ basis . d: exact, not an approximation.

        A drag id below DENSE is a named handle; DENSE + j is GNM landmark j (it joins the solve only while dragged).
        mode "controls" moves the key's named sliders (jaw_open, smile, ...) instead of the free parameters, and
        returns {"controls": {...}}.
        """
        E = self.basis.shape[0]
        key = keys[key_index]
        hs = list(self.handles)
        remap = {}
        for i in sorted(drags):
            if i >= DENSE and 0 <= i - DENSE < len(self.landmarks):
                lm = self.landmarks[i - DENSE]
                remap[i] = len(hs)
                hs.append({"name": f"landmark {i - DENSE}", "region": lm["region"], "vertex": lm["vertex"]})
        drags = {remap.get(i, i): v for i, v in drags.items() if i < len(self.handles) or i in remap}
        ctl_names: list[str] = []
        if mode == "controls":
            # only the sliders that move the dragged part of the face; the others keep their values
            dragged = {hs[i]["region"] for i in drags}
            related_ = set().union(*(_COUPLED.get(r, {r}) for r in dragged)) if dragged else set()
            reach = self.control_regions()
            ctl_names = [n for n in self.directions if reach.get(n, set()) & (related_ | dragged)] \
                if "other" not in dragged else list(self.directions)
            cur = key.get("controls") or {}
            fixed = {n: v for n, v in cur.items() if n in self.directions and n not in ctl_names}
            from .face_controls import key_controls_delta

            base_free = key_delta(key, E) + key_controls_delta({"controls": fixed}, self.directions, E)
            D = np.stack([self.directions[n] for n in ctl_names]).astype(np.float64) if ctl_names else np.zeros((0, E))
            c_prev = np.array([float(cur.get(n, 0.0)) for n in ctl_names])
        w = float(key_weight(key, np.array([t]))[0]) or 1.0
        if mode == "controls":  # u = the sliders' part of the offset; the key's free values stay in the base
            base = self.delta_at(keys, t, skip=key_index) + w * base_free
            u_prev = (w * (c_prev @ D)).astype(np.float64)
        else:
            base = self.delta_at(keys, t, skip=key_index) + w * (key_full_delta(key, E, self.directions) - key_delta(key, E))
            u_prev = (w * key_delta(key, E)).astype(np.float64)
        s = self.preview_size[0] / self.size[0]
        idx = [h["vertex"] for h in hs]
        joints = self.joints_at(keys, t)
        cur_delta = (base + u_prev).astype(np.float32)
        X0 = self.handle_world(t, idx, cur_delta, joints)  # camera space, at u = u_prev
        if self.exact:
            idn, _, r, tr = self.params(t, cur_delta, joints)
            Rv = self.gnm.vertex_rotations(idx, idn, r, tr)  # (n, 3, 3) world
            Rcam = np.einsum("dc,nck->ndk", self.extrinsics[:3, :3].astype(np.float64), Rv)
            Bc = np.einsum("enk,ndk->end", self.basis[:, idx].astype(np.float64), Rcam)
        else:
            R, _ = self.rigid(t)
            Bc = np.einsum("enc,dc->end", self.basis[:, idx].astype(np.float64), R.astype(np.float64))
        pose = self.pose_at(keys, t)
        pp = None
        if pose and self.centre_mask is not None:
            from .face_controls import pose_params

            pp = pose_params(self.verts(t, cur_delta, None, joints), pose, self.centre_mask)
        if pp is not None:  # the head pose is rigid: (v - c) @ Rp.T + c2, so it composes with the solve
            Rp, c, c2 = pp
            X0 = (X0 - c) @ Rp.T + c2
            Bc = np.einsum("end,kd->enk", Bc, Rp)
        cur = self.project(X0)
        face = max(1.0, float(np.ptp(cur[:, 0]) + np.ptp(cur[:, 1])) / 2)  # rough face size in px
        target = cur.copy()
        sigma = np.full(len(idx), 0.01 * face)  # other points: stay put
        drags = {i: v for i, v in drags.items() if hs[i]["region"] != "gaze"}  # gaze: solve_gaze
        related = set().union(*(_COUPLED.get(hs[i]["region"], {hs[i]["region"]}) for i in drags))
        for i, h in enumerate(hs):
            if h["region"] in related:
                sigma[i] = 0.25 * face  # may follow
            if h["region"] == "gaze":
                sigma[i] = 1e3  # the eyeballs move with the eye joints, not with the expressions
        drags3 = {i: v for i, v in drags.items() if len(v) == 3}  # camera-space targets (metres), from the 3D view
        for i, v in drags.items():
            if len(v) == 3:
                sigma[i] = 1e3  # its screen position is free: the 3D rows below hold it
            else:
                target[i] = (v[0] / s, v[1] / s)
                sigma[i] = 0.003 * face
        ww = np.repeat(1.0 / sigma ** 2, 2)
        K = self.K.astype(np.float64)
        u = u_prev.copy()
        if mode == "controls":
            from .face_controls import control_specs

            rng = {c["name"]: (c["min"], c["max"]) for c in control_specs()}
            lo = np.array([rng.get(n, (-1e9, 1e9))[0] for n in ctl_names], np.float64)
            hi = np.array([rng.get(n, (-1e9, 1e9))[1] for n in ctl_names], np.float64)
            c = c_prev.astype(np.float64).copy()
        prior = 1.0 * stiffness
        names = [h["name"] for h in hs]
        # A tongue pulled down on screen comes out of the mouth: its tip goes in front of the lower lip.
        depth = None
        if "tongue tip" in names and "lower lip mid" in names and names.index("tongue tip") in drags \
                and len(drags[names.index("tongue tip")]) == 2:
            depth = (names.index("tongue tip"), names.index("lower lip mid"))
        for _ in range(8 if mode == "controls" else 5):
            X = X0 + np.einsum("e,end->nd", u - u_prev, Bc)
            z = np.maximum(X[:, 2], 1e-4)
            p = np.stack([K[0, 0] * X[:, 0] / z + K[0, 2], K[1, 1] * X[:, 1] / z + K[1, 2]], 1)
            J = np.zeros((len(idx), 2, 3))
            J[:, 0, 0] = K[0, 0] / z
            J[:, 0, 2] = -K[0, 0] * X[:, 0] / z ** 2
            J[:, 1, 1] = K[1, 1] / z
            J[:, 1, 2] = -K[1, 1] * X[:, 1] / z ** 2
            A = np.einsum("nij,enj->nie", J, Bc).reshape(-1, E)
            r = (target - p).reshape(-1)
            rows, wts, res = [A], [ww], [r]
            for i, v in drags3.items():
                rows.append(Bc[:, i, :].T)
                wts.append(np.full(3, 1.0 / 0.0008 ** 2))
                res.append(np.asarray(v, np.float64) - X[i])
            if depth is not None:
                tip, lip = depth
                gap = X[lip, 2] - X[tip, 2]  # > 0: tip nearer to the camera than the lip
                want = 0.012  # metres in front of the lower lip
                if gap < want:
                    rows.append((Bc[:, lip, 2] - Bc[:, tip, 2])[None])
                    wts.append(np.array([1.0 / 0.002 ** 2]))
                    res.append(np.array([want - gap]))
            A_, w_, r_ = np.concatenate(rows), np.concatenate(wts), np.concatenate(res)
            if mode == "controls":
                # the same L2 prior on the expression change, in slider units: c' P c with P = p D D'
                if not len(ctl_names):
                    break
                Ac = A_ @ D.T * w
                # plus a pull of each slider to 0, so a drag uses few sliders (no cancelling pairs)
                # (reweighted, about an L1 pull: sliders that grow pay less, so a few carry the drag)
                pull = 0.3 + 2.0 * 0.05 / (np.abs(c) + 0.05)
                P = prior * w * w * (D @ D.T + np.diag(pull * np.einsum("ce,ce->c", D, D)))
                g = Ac.T @ (w_ * r_) - P @ c
                c = np.clip(c + np.linalg.solve(Ac.T @ (w_[:, None] * Ac) + P + 1e-9 * np.eye(len(c)), g), lo, hi)
                u = w * (c @ D)
                continue
            # (A'WA + pI) du = A'Wr - pu, solved in the constraint space (Woodbury): m x m with m ~ 50, not E x E.
            g = A_.T @ (w_ * r_) - prior * u
            small = prior * np.diag(1.0 / w_) + A_ @ A_.T
            u = u + (g - A_.T @ np.linalg.solve(small, A_ @ g)) / prior
        if mode == "controls":
            new = {n: round(float(v), 3) for n, v in zip(ctl_names, c) if abs(v) > 0.02}
            return {"controls": {**{n: round(float(v), 3) for n, v in fixed.items()}, **new}}
        new = (u / w).astype(np.float32)
        return {str(i): round(float(v), 5) for i, v in enumerate(new) if abs(v) > 1e-5}

    def control_regions(self) -> dict[str, set]:
        """Regions of the named handles each slider really moves (> 30% of its largest handle motion)."""
        if getattr(self, "_ctl_regions", None) is None:
            idx = [h["vertex"] for h in self.handles]
            out = {}
            for n, d in self.directions.items():
                m = np.linalg.norm(np.einsum("e,end->nd", d, self.basis[:, idx]), axis=1)
                top = float(m.max()) if len(m) else 0.0
                out[n] = {h["region"] for h, x in zip(self.handles, m) if top and x > 0.3 * top} - {"gaze"}
            self._ctl_regions = out
        return self._ctl_regions

    def solve_gaze(self, t: int, keys: list[dict], key_index: int, drags: dict[int, tuple], both: bool = True) -> dict:
        """New joint offsets of keys[key_index] so a dragged pupil looks where it was dragged: the eye joints turn
        (both eyes together = gaze_x / gaze_y, or one eye). Gauss-Newton over 2 angles with GNM's exact pupils."""
        from .face_controls import pose_params

        key = keys[key_index]
        w = float(key_weight(key, np.array([t]))[0]) or 1.0
        out = dict(key.get("joints") or {})
        gaze = [(i, v) for i, v in drags.items() if self.handles[i]["region"] == "gaze"]
        if not gaze or not self.exact:
            return out
        i, v = gaze[0]
        side = self.handles[i]["name"][-1]
        nx, ny = ("gaze_x", "gaze_y") if both else (f"eye_{side}_x", f"eye_{side}_y")
        delta = self.delta_at(keys, t)
        joints0 = self.joints_at(keys, t)
        pose = self.pose_at(keys, t)
        pp = pose_params(self.verts(t, delta, None, joints0), pose, self.centre_mask) if pose and self.centre_mask is not None else None
        s = self.preview_size[0] / self.size[0]
        vid = [self.handles[i]["vertex"]]

        def where(ax, ay):
            j = dict(joints0)
            j[nx], j[ny] = ax, ay
            X = self.handle_world(t, vid, delta, j)
            if pp is not None:
                X = (X - pp[1]) @ pp[0].T + pp[2]
            return X[0] if len(v) == 3 else self.project(X)[0] * s

        tgt = np.asarray(v, np.float64)
        a = np.array([joints0.get(nx, 0.0), joints0.get(ny, 0.0)], np.float64)
        a0 = a.copy()
        for _ in range(6):
            f0 = where(*a)
            Jm = np.stack([(where(a[0] + 0.5, a[1]) - f0) / 0.5, (where(a[0], a[1] + 0.5) - f0) / 0.5], 1)
            step, *_ = np.linalg.lstsq(Jm.T @ Jm + 1e-6 * np.eye(2), Jm.T @ (tgt - f0), rcond=None)
            a = a + np.clip(step, -15, 15)
            a[0] = np.clip(a[0], -35, 35)  # the sliders' range: further, the eyeball would turn inside out
            a[1] = np.clip(a[1], -30, 30)
        for n, d in ((nx, a[0] - a0[0]), (ny, a[1] - a0[1])):
            val = float(out.get(n, 0.0)) + d / w
            if abs(val) > 1e-3:
                out[n] = round(val, 3)
            else:
                out.pop(n, None)
        return out


_MOUTH = {"mouth", "jaw", "tongue", "cheeks"}
_COUPLED = {"mouth": _MOUTH, "jaw": _MOUTH, "tongue": _MOUTH, "cheeks": _MOUTH, "brows": {"brows", "eyes"},
            "eyes": {"brows", "eyes"}, "nose": {"nose"}, "gaze": {"gaze"}}


DENSE = 10000  # drag ids of GNM landmarks: DENSE + landmark index

SESSIONS: dict[str, Session] = {}


# --------------------------------------------------------------------------- routes

def register_routes() -> None:
    try:
        from aiohttp import web
        from server import PromptServer
    except Exception:  # not inside ComfyUI (tests)
        return
    routes = PromptServer.instance.routes
    from .face_controls import control_specs

    def _session(request):
        s = SESSIONS.get(request.match_info["nid"])
        if s is None:
            raise web.HTTPNotFound(text="Run the workflow once (Queue) so the editor has the fit and the video.")
        faces = [s, *getattr(s, "other_faces", [])]
        requested = request.query.get("person", "1")
        if requested not in {str(i + 1) for i in range(len(faces))}:
            raise web.HTTPBadRequest(text="Unknown face. Reload the editor.")
        return faces[int(requested) - 1]

    @routes.get("/mfm/editor/{nid}/info")
    async def info(request):
        s = _session(request)
        pw, ph = s.preview_size
        return web.json_response({"frames": s.T, "fps": s.fps, "width": pw, "height": ph,
                                  "has_video": s.frames is not None, "people": getattr(s, "person_count", 1),
                                  "controls": control_specs(),
                                  "exact": s.exact,
                                  "expression_names": list(s.gnm.expression_names) if s.gnm is not None else
                                  [f"expression_{i:03d}" for i in range(s.basis.shape[0])],
                                  "identity_dim": int(s.gnm.identity_dim) if s.gnm is not None else 0,
                                  "edits": getattr(s, "edits_text", ""),
                                  "handles": [{"name": h["name"], "region": h["region"]} for h in s.handles]})

    def _identity(s, body):  # the clip's shape edit travels with each request (the panel owns the edits)
        if s.gnm is not None and "identity" in body:
            v = identity_vector(body.get("identity") or {}, s.gnm.identity_dim)
            s.identity_edit = v if np.any(v) else None

    async def _run(fn):
        import asyncio

        return await asyncio.get_running_loop().run_in_executor(None, fn)

    @routes.post("/mfm/editor/{nid}/frame")
    async def frame(request):
        s = _session(request)
        body = await request.json()
        keys = body.get("keys", [])

        def work():
            with s.lock:
                _identity(s, body)
                return s.frame(int(body.get("t", 0)), keys, bool(body.get("overlay", False)))

        return web.json_response(await _run(work))

    @routes.get("/mfm/editor/{nid}/mesh")
    async def mesh(request):
        """Static mesh for the 3D view: faces, vertex colors (sRGB bytes), handle vertices, camera."""
        s = _session(request)
        col = s.vertex_colors if s.vertex_colors is not None else np.full((s.posed.shape[1], 3), 0.6, np.float32)
        srgb = (np.clip(col, 0, 1) ** (1 / 2.2) * 255).round().astype(np.uint8)
        other_colors = [base64.b64encode((np.clip(face.vertex_colors, 0, 1) ** (1 / 2.2) * 255)
                                         .round().astype(np.uint8).tobytes()).decode()
                        for face in getattr(s, "other_faces", [])]
        return web.json_response({
            "other_colors": other_colors,
            "triangles": base64.b64encode(np.ascontiguousarray(s.triangles, dtype=np.uint32).tobytes()).decode(),
            "colors": base64.b64encode(srgb.tobytes()).decode(),
            "handle_vertices": [int(h["vertex"]) for h in s.handles],
            "landmarks": [{"vertex": int(p["vertex"]), "region": p["region"]} for p in s.landmarks],
            "landmark_edges": s.landmark_edges, "dense": DENSE,
            "parts": base64.b64encode(np.ascontiguousarray(s.parts if s.parts is not None else
                                                           np.zeros(s.posed.shape[1], np.uint8)).tobytes()).decode(),
            "K": np.asarray(s.K, np.float64).tolist(), "size": list(s.size), "vertices": int(s.posed.shape[1])})

    @routes.post("/mfm/editor/{nid}/verts")
    async def verts(request):
        """Edited camera-space vertices of one frame (float32, metres) and, if asked, the video frame."""
        s = _session(request)
        body = await request.json()
        keys = body.get("keys", [])

        def work():
            with s.lock:
                _identity(s, body)
                t = int(np.clip(int(body.get("t", 0)), 0, s.T - 1))
                v = s.verts(t, s.delta_at(keys, t), s.pose_at(keys, t), s.joints_at(keys, t)).astype(np.float32)
                out = {"t": t, "verts": base64.b64encode(np.ascontiguousarray(v).tobytes()).decode()}
                if body.get("video") and s.frames is not None:
                    out["video"] = _jpeg(s.frames[t])
                return out

        return web.json_response(await _run(work))

    @routes.post("/mfm/editor/{nid}/solve")
    async def solve(request):
        s = _session(request)
        body = await request.json()
        keys = body.get("keys", [])
        drags = {int(k): tuple(float(x) for x in v[:3]) for k, v in (body.get("drags") or {}).items()}

        def work():
            with s.lock:
                _identity(s, body)
                t = int(body.get("t", 0))
                ki = int(body["key_index"])
                if any(i < len(s.handles) and s.handles[i]["region"] == "gaze" for i in drags):  # a pupil: eye joints
                    keys[ki]["joints"] = s.solve_gaze(t, keys, ki, drags, both=not body.get("one_eye"))
                elif body.get("mode") == "controls":  # the drag moves the named sliders
                    ctl = s.solve(t, keys, ki, drags, float(body.get("stiffness", 1.0)), mode="controls")["controls"]
                    named = {k: v for k, v in (keys[ki].get("controls") or {}).items() if k not in s.directions}
                    keys[ki]["controls"] = {**named, **ctl}  # head pose sliders are not expression controls: kept
                else:
                    keys[ki]["delta"] = s.solve(t, keys, ki, drags, float(body.get("stiffness", 1.0)))
                if body.get("mesh_view", True):
                    out = s.frame(t, keys, bool(body.get("overlay", False)))
                else:  # the 3D view draws the mesh itself: only the new vertices
                    v = s.verts(t, s.delta_at(keys, t), s.pose_at(keys, t), s.joints_at(keys, t)).astype(np.float32)
                    out = {"t": t, "verts": base64.b64encode(np.ascontiguousarray(v).tobytes()).decode()}
                out["delta"] = keys[ki].get("delta") or {}
                out["controls"] = keys[ki].get("controls") or {}
                out["joints"] = keys[ki].get("joints") or {}
                return out

        return web.json_response(await _run(work))
