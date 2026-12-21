"""Tools an agent (a VLM) uses to fix a fitted face mesh: look at a frame, set named controls, align the mesh to
points a pointing model finds in the video, find the frames that look wrong.

Everything an action changes is a key of the Face Editor (`edits`), so a person can review the agent's work in
the editor and the Face Editor node renders it. The tools describe themselves (`specs`), so the agent loop
does not know anything about meshes.
"""
from __future__ import annotations

import json

import numpy as np

from . import editor
from .face_controls import control_specs

VIEW_SIZE = 448  # long side of one panel shown to the model

# Parts a pointing model is asked for, and the editor point each one moves.
ALIGN_PARTS = {
    "nose tip": "nose tip", "chin": "chin", "left mouth corner": "mouth corner L",
    "right mouth corner": "mouth corner R", "middle of the upper lip": "upper lip mid",
    "middle of the lower lip": "lower lip mid", "tip of the tongue": "tongue tip",
    "left eyebrow middle": "brow mid L", "right eyebrow middle": "brow mid R",
}


def parse_frames(text: str, T: int) -> list[int]:
    """'12, 40-55' -> sorted frames."""
    out: set[int] = set()
    for part in (text or "").replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            try:
                out.update(range(max(0, int(a)), min(T - 1, int(b)) + 1))
            except ValueError:
                continue
        else:
            try:
                if 0 <= int(part) < T:
                    out.add(int(part))
            except ValueError:
                continue
    return sorted(out)


def to_ranges(frames: list[int], gap: int = 3) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for f in sorted(frames):
        if out and f - out[-1][1] <= gap:
            out[-1][1] = f
        else:
            out.append([f, f])
    return [(a, b) for a, b in out]


def _resize(img: np.ndarray, long: int) -> np.ndarray:
    from PIL import Image

    h, w = img.shape[:2]
    s = long / max(h, w)
    return np.asarray(Image.fromarray(img).resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS))


def _label(img: np.ndarray, text: str) -> np.ndarray:
    from PIL import Image, ImageDraw

    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 9 * len(text) + 8, 18], fill=(0, 0, 0))
    d.text((4, 3), text, fill=(255, 255, 0))
    return np.asarray(im)


class FaceTools:
    kind = "mfm_face"

    def __init__(self, session: editor.Session, keys: list[dict], allowed: list[str] | None, allow_pose: bool,
                 marks: list[int]):
        self.s = session
        self.keys = keys
        specs = control_specs()
        self.controls = [c for c in specs if c["kind"] == "expression" and (not allowed or c["name"] in allowed)]
        self.pose = [c for c in specs if c["kind"] == "pose"] if allow_pose else []
        self.marks = marks
        d = np.load(session.npz)
        self.boxes = d["boxes_xyxy"].astype(np.float32) if "boxes_xyxy" in d.files else None
        self.present = d["present"].astype(bool) if "present" in d.files else np.ones(session.T, bool)
        self.lm_w = d["landmarks_weights"].astype(np.float32) if "landmarks_weights" in d.files else None
        self.range: tuple[int, int] | None = None
        self.done = False
        self.summary = ""

    # ------------------------------------------------------------------ state
    def fork(self) -> "FaceTools":
        """A copy with its own keys and marks (the node output is cached and must not change)."""
        import copy

        new = copy.copy(self)
        new.keys = copy.deepcopy(self.keys)
        new.marks = list(self.marks)
        new.range, new.done, new.summary = None, False, ""
        return new

    @property
    def T(self) -> int:
        return self.s.T

    def edits_json(self) -> str:
        return json.dumps({"version": 1, "keys": self.keys, "marks": self.marks})

    def key_at(self, t: int) -> dict | None:
        for k in self.keys:
            if k["frame"] == t:
                return k
        return None

    def state_at(self, t: int) -> dict:
        """Control values acting on frame t (all keys, weighted)."""
        ctl: dict[str, float] = {}
        for k in self.keys:
            w = float(editor.key_weight(k, np.array([t]))[0])
            if not w:
                continue
            for field in ("controls", "pose"):
                for n, v in (k.get(field) or {}).items():
                    ctl[n] = round(ctl.get(n, 0.0) + w * float(v), 3)
        return ctl

    # ------------------------------------------------------------------ geometry
    def _mesh_points(self, t: int) -> np.ndarray:
        return self.s.handle_points(t, self.s.delta_at(self.keys, t), self.s.pose_at(self.keys, t),
                                    self.s.joints_at(self.keys, t))

    def face_box(self, t: int) -> tuple[int, int, int, int]:
        """Crop around the face: the mesh points and the detected face, with margin."""
        W, H = self.s.size
        p = self._mesh_points(t)
        x0, y0 = p.min(0)
        x1, y1 = p.max(0)
        if self.boxes is not None and self.present[t]:
            bx = self.boxes[t]
            x0, y0, x1, y1 = min(x0, bx[0]), min(y0, bx[1]), max(x1, bx[2]), max(y1, bx[3])
        cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * 0.8 + 8
        half = min(half, max(W, H) / 2)
        a, b = int(max(0, cx - half)), int(max(0, cy - half))
        c, d = int(min(W, cx + half)), int(min(H, cy + half))
        return a, b, max(c, a + 8), max(d, b + 8)

    def render(self, t: int) -> tuple[np.ndarray, np.ndarray | None]:
        """(mesh_only, overlay) at fit size with the current keys."""
        W, H = self.s.size
        v = self.s.verts(t, self.s.delta_at(self.keys, t), self.s.pose_at(self.keys, t), self.s.joints_at(self.keys, t))
        bg = self.s.frames_full[t] if self.s.frames_full is not None else None
        return self.s.render_frame(v, bg, W, H, float(self.s.K[0, 0]))

    def view(self, t: int, mode: str = "side_by_side") -> np.ndarray:
        """What the model looks at: the video and the mesh over it, zoomed on the face."""
        t = int(np.clip(t, 0, self.T - 1))
        mesh, over = self.render(t)
        a, b, c, d = self.face_box(t)
        vid = self.s.frames_full[t] if self.s.frames_full is not None else np.zeros_like(mesh)
        crop = lambda im: _resize(np.ascontiguousarray(im[b:d, a:c]), VIEW_SIZE)
        if mode == "overlay":
            return _label(crop(over if over is not None else mesh), f"frame {t}: mesh over video")
        left = _label(crop(vid), f"frame {t}: video")
        right = _label(crop(over if over is not None else mesh), "mesh over video")
        return np.concatenate([left, np.full((left.shape[0], 6, 3), 255, np.uint8), right], axis=1)

    # ------------------------------------------------------------------ finding problems
    def triage(self) -> list[dict]:
        """Cheap per-frame checks: mesh away from the detected face, jumps, low fit confidence, open mouth."""
        T = self.T
        pts = np.stack([self._mesh_points(t) for t in range(T)])  # (T, n, 2)
        mn, mx = pts.min(1), pts.max(1)
        size = np.maximum(1.0, (mx - mn).max(1))
        centre = (mn + mx) / 2
        out = []
        names = [h["name"] for h in self.s.handles]
        lip = None
        if "upper lip mid" in names and "lower lip mid" in names:
            lip = np.linalg.norm(pts[:, names.index("lower lip mid")] - pts[:, names.index("upper lip mid")], axis=1) / size
        vel = np.r_[0.0, np.linalg.norm(np.diff(centre, axis=0), axis=1) / size[1:]]
        med = np.median(vel) + 1e-6
        conf = self.lm_w.mean(1) if self.lm_w is not None else None
        cmed = np.median(conf) if conf is not None else None
        off = np.zeros(T)
        if self.boxes is not None:  # where the mesh sits on the detected face, against the clip's own habit
            bw = np.maximum(1.0, np.maximum(self.boxes[:, 2] - self.boxes[:, 0], self.boxes[:, 3] - self.boxes[:, 1]))
            bc = (self.boxes[:, :2] + self.boxes[:, 2:]) / 2
            rel = (centre - bc) / bw[:, None]
            ratio = np.log(size / bw)
            ok = self.present & np.isfinite(ratio)
            if ok.sum() >= 3:
                rel -= np.median(rel[ok], axis=0)
                ratio -= np.median(ratio[ok])
                off = np.maximum(np.linalg.norm(rel, axis=1) / 0.15, np.abs(ratio) / 0.2)
        for t in range(T):
            if not self.present[t]:
                continue
            reasons, score = [], 0.0
            if off[t] > 1.0:
                reasons.append("mesh away from the detected face")
                score += min(1.0, 0.4 * off[t])
            if vel[t] > 6 * med and vel[t] > 0.08:
                reasons.append("sudden jump")
                score += 0.5
            if conf is not None and conf[t] < 0.6 * cmed:
                reasons.append("low fit confidence")
                score += 0.3
            if lip is not None and lip[t] > 0.12:
                reasons.append("mouth open (check the tongue)")
                score += 0.2
            if reasons:
                out.append({"frame": t, "score": round(score, 3), "reasons": reasons})
        return out

    def mesh_measures(self) -> dict[str, np.ndarray]:
        """Per frame, from the mesh in 3D (edits included): mouth opening (mm, lips apart beyond the closed head's
        own distance between the two lip points), eye openness (0 closed .. 1 like the
        clip's usual), tongue in front of the lower lip (mm, > 0: out)."""
        names = [h["name"] for h in self.s.handles]
        ix = {n: names.index(n) for n in ("upper lip mid", "lower lip mid", "tongue tip", "upper lid L", "lower lid L",
                                          "upper lid R", "lower lid R") if n in names}
        idx = [self.s.handles[i]["vertex"] for i in ix.values()]
        pos = {n: j for j, n in enumerate(ix)}
        T = self.T
        mouth, eyes, tongue = np.zeros(T), np.zeros(T), np.zeros(T)
        for t in range(T):
            X = self.s.handle_world(t, idx, self.s.delta_at(self.keys, t), self.s.joints_at(self.keys, t))
            g = lambda n: X[pos[n]] if n in pos else None
            if g("upper lip mid") is not None and g("lower lip mid") is not None:
                mouth[t] = 1000 * np.linalg.norm(g("upper lip mid") - g("lower lip mid"))
            lids = [np.linalg.norm(g(f"upper lid {s_}") - g(f"lower lid {s_}")) for s_ in "LR"
                    if g(f"upper lid {s_}") is not None and g(f"lower lid {s_}") is not None]
            eyes[t] = float(np.mean(lids)) if lids else 0.0
            if g("tongue tip") is not None and g("lower lip mid") is not None:
                tongue[t] = 1000 * (g("lower lip mid")[2] - g("tongue tip")[2])  # camera z grows away from the camera
        if "upper lip mid" in ix and "lower lip mid" in ix:  # the lip points sit on the lip edges: closed is not 0
            nv = self.s.neutral
            closed = 1000 * np.linalg.norm(nv[self.s.handles[ix["upper lip mid"]]["vertex"]]
                                           - nv[self.s.handles[ix["lower lip mid"]]["vertex"]])
            mouth = np.maximum(0.0, mouth - closed)
        med = np.median(eyes[self.present]) if self.present.any() else np.median(eyes)
        return {"mouth_mm": mouth, "eyes_open": eyes / max(1e-9, med), "tongue_out_mm": tongue}

    def measures_text(self, t: int, m: dict | None = None) -> str:
        m = m or self.mesh_measures()
        tg = m["tongue_out_mm"][t]
        return (f"mouth open {m['mouth_mm'][t]:.0f} mm, eyes {'closed' if m['eyes_open'][t] < 0.35 else 'open'}, "
                f"tongue {'out' if tg > 4 else 'inside'}")

    def real_clip(self, frames: list[int]) -> dict | None:
        """The real video around the face (no mesh), for a model that sees time and points (Molmo-3)."""
        if self.s.frames_full is None:
            return None
        boxes = np.array([self.face_box(t) for t in frames])
        a, b = boxes[:, 0].min(), boxes[:, 1].min()
        c, d = boxes[:, 2].max(), boxes[:, 3].max()
        imgs = [_resize(np.ascontiguousarray(self.s.frames_full[t][b:d, a:c]), VIEW_SIZE) for t in frames]
        return {"frames": np.stack(imgs), "timestamps": np.array(frames, np.float32) / max(1e-3, self.s.fps)}

    def sample(self, frames: list[int], n: int) -> list[int]:
        if len(frames) <= n:
            return list(frames)
        idx = np.linspace(0, len(frames) - 1, n).round().astype(int)
        return [frames[i] for i in idx]

    def contact_sheets(self, frames: list[int], cols: int = 4, rows: int = 3, tile: int = 224) -> list[np.ndarray]:
        sheets = []
        per = cols * rows
        for i in range(0, len(frames), per):
            tiles = []
            for t in frames[i:i + per]:
                img = self.view(t, "overlay")
                tiles.append(_label(_resize(img, tile), f"{t}"))
            while len(tiles) < per:
                tiles.append(np.zeros_like(tiles[0]))
            hh = max(x.shape[0] for x in tiles)
            ww = max(x.shape[1] for x in tiles)
            pad = [np.pad(x, ((0, hh - x.shape[0]), (0, ww - x.shape[1]), (0, 0))) for x in tiles]
            sheets.append(np.concatenate([np.concatenate(pad[r * cols:(r + 1) * cols], axis=1) for r in range(rows)], axis=0))
        return sheets

    def clip(self, frames: list[int]) -> dict:
        """Overlay frames as a video for a model that sees time (Molmo-3). Same crop for all frames."""
        boxes = np.array([self.face_box(t) for t in frames])
        a, b = boxes[:, 0].min(), boxes[:, 1].min()
        c, d = boxes[:, 2].max(), boxes[:, 3].max()
        imgs = []
        for t in frames:
            mesh, over = self.render(t)
            imgs.append(_resize(np.ascontiguousarray((over if over is not None else mesh)[b:d, a:c]), VIEW_SIZE))
        return {"frames": np.stack(imgs), "timestamps": np.array(frames, np.float32) / max(1e-3, self.s.fps)}

    # ------------------------------------------------------------------ tools
    def specs(self, pointer: bool) -> list[dict]:
        ctl = ", ".join(f"{c['name']} [{c['min']}..{c['max']}]: {c['description']}" for c in self.controls)
        pose = ", ".join(f"{c['name']} [{c['min']}..{c['max']}]: {c['description']}" for c in self.pose)
        out = [
            {"name": "look", "args": {"frame": "int"}, "description": "Show another frame of the current span (the video beside the mesh over the video)."},
            {"name": "set", "args": {"frame": "int", "controls": "{name: value}", "pose": "{name: value}"},
             "description": "Set control values on a frame (they replace that frame's earlier values and fade in and "
                            "out over the current span). Expression controls: " + ctl
                            + (". Head pose controls: " + pose if pose else "") + "."},
            {"name": "delete", "args": {"frame": "int"}, "description": "Remove the edit on a frame."},
            {"name": "next", "args": {}, "description": "This span looks right now: go to the next one."},
            {"name": "finish", "args": {"summary": "str"}, "description": "Stop: every span is done."},
        ]
        if pointer:
            out.insert(2, {"name": "align", "args": {"frame": "int", "parts": "[str]"},
                           "description": "Move the mesh onto the real face: finds each part in the video and pulls "
                                          "the mesh's matching point there (fixes a mesh off the head or a mouth "
                                          "that does not match). Parts: " + ", ".join(ALIGN_PARTS) + "."})
        return out

    def span_frames(self) -> tuple[int, int]:
        return self.range if self.range else (0, self.T - 1)

    def _key_for(self, t: int) -> dict:
        k = self.key_at(t)
        if k is None:
            a, b = self.span_frames()
            k = {"frame": int(t), "hold": max(0, b - t), "ease_in": int(max(2, min(12, t - a + 3))),
                 "ease_out": 4, "strength": 1.0, "delta": {}, "controls": {}, "pose": {}}
            self.keys.append(k)
        return k

    def call(self, name: str, args: dict, pointer=None) -> dict:
        """Run a tool. Returns {"text", "frame"?}: the text goes back to the model with a fresh view."""
        a, b = self.span_frames()
        frame = args.get("frame")
        note = ""
        try:
            t = int(np.clip(int(frame), a, b)) if frame is not None else (a + b) // 2
            if frame is not None and t != int(frame):
                note = f" (frame {frame} is outside the span {a}-{b}: used {t})"
        except (TypeError, ValueError):
            t = (a + b) // 2
        res = self._call(name, args, t, pointer)
        res["text"] += note
        return res

    def _call(self, name: str, args: dict, t: int, pointer) -> dict:
        if name == "look":
            return {"text": f"Frame {t}. Controls acting here: {self.state_at(t) or 'none'}.", "frame": t}
        if name == "set":
            k = self._key_for(t)
            names_c = {c["name"]: c for c in self.controls}
            names_p = {c["name"]: c for c in self.pose}
            done, bad = [], []
            for field, allowed in (("controls", names_c), ("pose", names_p)):
                for n, v in (args.get(field) or {}).items():
                    if n not in allowed:
                        bad.append(n)
                        continue
                    c = allowed[n]
                    v = float(np.clip(float(v), c["min"], c["max"]))
                    k.setdefault(field, {})
                    if abs(v) < 1e-4:
                        k[field].pop(n, None)
                    else:
                        k[field][n] = round(v, 3)
                    done.append(f"{n}={v:.2f}")
            msg = f"Set on frame {t}: {', '.join(done) or 'nothing'}."
            if bad:
                msg += f" Unknown or not allowed: {', '.join(bad)}."
            return {"text": msg, "frame": t}
        if name == "delete":
            k = self.key_at(t)
            if k is not None:
                self.keys.remove(k)
            return {"text": f"Removed the edit on frame {t}." if k else f"No edit on frame {t}.", "frame": t}
        if name == "align":
            if pointer is None:
                return {"text": "align needs a pointing model (Molmo-3).", "frame": t}
            return self._align(t, args.get("parts") or ["nose tip", "chin", "left mouth corner", "right mouth corner"], pointer)
        if name == "next":
            return {"text": "next", "frame": t}
        if name == "finish":
            self.done = True
            self.summary = str(args.get("summary", ""))
            return {"text": "finished", "frame": t}
        return {"text": f"Unknown tool {name!r}.", "frame": t}

    def _align(self, t: int, parts: list[str], pointer) -> dict:
        vid = self.s.frames_full[t] if self.s.frames_full is not None else None
        if vid is None:
            return {"text": "No video connected: cannot align.", "frame": t}
        a, b, c, d = self.face_box(t)
        crop = np.ascontiguousarray(vid[b:d, a:c])
        names = [h["name"] for h in self.s.handles]
        drags, found, missing = {}, [], []
        s = self.s.preview_size[0] / self.s.size[0]
        for part in parts:
            handle = ALIGN_PARTS.get(part)
            if handle is None or handle not in names:
                missing.append(part)
                continue
            out = pointer.generate(f"Point to the {part} of the person's face.", images=[crop], max_new_tokens=64)
            pts = [p for p in out.get("points", []) if p.get("image", 0) == 0]
            if not pts:
                missing.append(part)
                continue
            x, y = pts[0]["x"] + a, pts[0]["y"] + b
            drags[names.index(handle)] = (x * s, y * s)
            found.append(f"{part} at ({x:.0f}, {y:.0f})")
        if not drags:
            return {"text": f"Could not find {', '.join(missing)} in the video.", "frame": t}
        k = self._key_for(t)
        ki = self.keys.index(k)
        moved = ""
        rigid = {i: q for i, q in drags.items() if self.s.handles[i]["region"] not in ("tongue",)}
        if self.pose and len(rigid) >= 2:
            moved = self._fit_pose(t, k, {i: (x / s, y / s) for i, (x, y) in rigid.items()})
        # first with the named controls (readable, and the next turns can tune them); the free values only
        # when the controls cannot reach the points
        before = dict(k.get("controls") or {})
        k["controls"] = self.s.solve(t, self.keys, ki, drags, mode="controls")["controls"]
        idx = list(drags)
        tgt = np.array([drags[i] for i in idx], np.float64) / s
        err = float(np.linalg.norm(self._mesh_points(t)[idx] - tgt, axis=1).mean())
        how = "controls " + json.dumps({n: v for n, v in k["controls"].items() if before.get(n) != v})
        if err > 3.0:
            k["delta"] = self.s.solve(t, self.keys, ki, drags)
            err = float(np.linalg.norm(self._mesh_points(t)[idx] - tgt, axis=1).mean())
            how += " + free values"
        msg = "Aligned the mesh to " + "; ".join(found) + f" with {how} (mean error {err:.1f} px)." + moved
        if missing:
            msg += f" Not found: {', '.join(missing)}."
        return {"text": msg, "frame": t}

    def _fit_pose(self, t: int, k: dict, targets: dict[int, tuple[float, float]]) -> str:
        """Head pose of key k (move, scale, roll) so the mesh points land on the targets (fit pixels)."""
        names = ("move_x", "move_y", "scale", "roll")
        eps = np.array([0.01, 0.01, 0.01, 0.5])
        idx = list(targets)
        Q = np.array([targets[i] for i in idx], dtype=np.float64)
        pose = dict(k.get("pose") or {})
        x = np.array([float(pose.get(n, 0.0)) for n in names])

        def pts(xv):
            k["pose"] = {**pose, **{n: float(v) for n, v in zip(names, xv)}}
            return self._mesh_points(t)[idx].astype(np.float64)

        for _ in range(6):
            p0 = pts(x)
            r = (Q - p0).reshape(-1)
            J = np.stack([((pts(x + np.eye(4)[j] * eps[j]) - p0) / eps[j]).reshape(-1) for j in range(4)], 1)
            if len(idx) < 3:  # two points cannot fix the roll and the scale apart from the move: keep it simple
                J[:, 3] = 0
            step = np.linalg.lstsq(J.T @ J + 1e-6 * np.eye(4), J.T @ r, rcond=None)[0]
            x = x + step
            lim = {c["name"]: c for c in self.pose}
            for j, n in enumerate(names):
                if n in lim:
                    x[j] = np.clip(x[j], lim[n]["min"], lim[n]["max"])
            if np.abs(step).max() < 1e-3:
                break
        pts(x)
        k["pose"] = {n: round(float(v), 4) for n, v in k["pose"].items() if abs(float(v)) > 1e-4}
        err = float(np.linalg.norm(Q - self._mesh_points(t)[idx], axis=1).mean())
        return f" Head pose now {k['pose'] or 'unchanged'} (mean error {err:.1f} px)."
