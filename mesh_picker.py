"""MFM Mesh Picker (Super SAM): pick by hand who gets a mesh, on any frames of the video, and extract the meshes.

The panel in the node works like the BFS Video Segment Picker: a strip of frames on top, the chosen frame below with
the people Super SAM finds on it outlined (hover one to see it, click to give it to the active person), points for
anything it missed, and a whole-video scrubber that shows the tracked people (and, after a full run, the meshes).
Up to two people: person 1 = blue mesh = <Picture 1>, person 2 = red mesh = <Picture 2>.

A person can be picked on several frames (once per camera shot, or where they come in): each pick is tracked with
SAM 3.1's memory tracker (from the Super SAM checkpoint) forward and backward until halfway to that person's next
pick, so people may enter and leave at any time. The tracked masks drive the multi-person fit (each face inside its
person's mask; no mesh where the mask is empty).

State: the hidden `selection` widget (JSON):
  {"frames": {"12": {"1": {"selected": ["a2"], "added": [{"id": "p1", "points": [{"x": .4, "y": .3, "label": 1}]}]}}}}
`a<n>` are the Super SAM objects of that frame (left to right), `p<n>` objects made from points. Runs started from the
panel add "run": "load" (frames only) or "track" (tracking, no meshes); a normal workflow run does everything.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
import threading
import time
import uuid
from collections import OrderedDict

import numpy as np
import torch

from . import mfm_render
from .nodes import MFM_GNMExtractMultiPerson, _Progress, _tensor_to_uint8

MAX_PEOPLE = 2
VIEW_SIDE = 1024         # long side of the frames the panel shows and the picker segments / tracks
THUMB_H = 120            # height of the strip / timeline images
TIMELINE_MAX = 400       # at most this many timeline images (evenly spread over a longer video)
SUB = "mfm_meshpick"
PERSON_RGB = [tuple(int(round(255 * c ** (1 / 2.2))) for c in p["skin"]) for p in mfm_render.PERSON_PALETTES[:MAX_PEOPLE]]
_SESSIONS: "OrderedDict[str, dict]" = OrderedDict()
MAX_SESSIONS = 3


# ------------------------------------------------------------------------------------------------------------ state

def _clamp01(v) -> float:
    return min(1.0, max(0.0, float(v)))


def parse_state(text: str | None) -> dict:
    try:
        s = json.loads(text) if text and str(text).strip() else {}
    except (TypeError, ValueError):
        s = {}
    s = s if isinstance(s, dict) else {}
    keys = {str(k + 1) for k in range(MAX_PEOPLE)}
    frames: dict[int, dict] = {}
    for fk, per in (s.get("frames") or {}).items():
        try:
            f = int(fk)
        except (TypeError, ValueError):
            continue
        out = {}
        for pk, v in (per.items() if isinstance(per, dict) else []):
            if str(pk) not in keys or not isinstance(v, dict):
                continue
            added = []
            for e in v.get("added") or []:
                try:
                    pts = [{"x": round(_clamp01(p["x"]), 4), "y": round(_clamp01(p["y"]), 4), "label": 1 if p.get("label", 1) else 0}
                           for p in e.get("points") or []]
                except (KeyError, TypeError, ValueError, AttributeError):
                    continue
                if e.get("id") and any(p["label"] for p in pts):
                    added.append({"id": str(e["id"]), "points": pts})
            out[str(pk)] = {"selected": [str(i) for i in v.get("selected") or []], "added": added}
        frames[f] = out
    run = s.get("run") if s.get("run") in ("load", "track") else "full"
    return {"frames": frames, "run": run}


def picks_of(state: dict, k: int) -> dict[int, list[str]]:
    """{frame: selected object ids} of person k (1-based)."""
    out = {}
    for f, per in state["frames"].items():
        sel = (per.get(str(k)) or {}).get("selected") or []
        if sel:
            out[f] = sel
    return dict(sorted(out.items()))


def added_on(state: dict, f: int) -> dict[str, list]:
    """Point objects added on frame f (by either person: both select from the same objects)."""
    return {e["id"]: e["points"] for per in state["frames"].get(f, {}).values() for e in per["added"]}


# ------------------------------------------------------------------------------------------------------ Super SAM

def _supersam():
    """Super SAM's segment node class and module (from ComfyUI's registry: no import path to guess)."""
    import nodes as comfy_nodes

    cls = comfy_nodes.NODE_CLASS_MAPPINGS.get("H3SuperSAMSegmentAdvanced")
    if cls is None:
        raise RuntimeError("MFM Mesh Picker needs the SuperSAM nodes: https://github.com/alisson-anjos/SuperSAM")
    return cls, sys.modules[cls.__module__]


DEFAULT_MODEL = "supersam_molmo3_4b_int8_convrot.safetensors"
SUPERSAM_URL = "https://huggingface.co/Alissonerdx/SuperSAM/blob/main/unified/supersam_molmo3_4b_int8_convrot.safetensors"
_ENGINES: "OrderedDict[str, dict]" = OrderedDict()   # loaded models, by checkpoint name (kept between runs)


def model_choices() -> list[str]:
    """Super SAM checkpoints first (the default on top), then plain SAM 3.1 ones, from models/checkpoints."""
    import folder_paths

    names = [n for n in folder_paths.get_filename_list("checkpoints") if "sam3" in n.lower() or "supersam" in n.lower()]
    names.sort(key=lambda n: (0 if n.endswith(DEFAULT_MODEL) else 1 if "supersam" in n.lower() else 2, n.lower()))
    return names if any(n.endswith(DEFAULT_MODEL) for n in names) else [DEFAULT_MODEL, *names]


def is_supersam(name: str) -> bool:
    return "supersam" in os.path.basename(name).lower()


def load_engine(name: str) -> dict:
    """{"kind": "supersam", "pipe"} for a Super SAM checkpoint (needs the SuperSAM nodes), else ComfyUI's own SAM 3.1:
    {"kind": "sam31", "model", "clip"}. One model at a time stays loaded."""
    import folder_paths

    if name in _ENGINES:
        _ENGINES.move_to_end(name)
        return _ENGINES[name]
    path = folder_paths.get_full_path("checkpoints", name)
    if path is None:
        hint = f" Download it into models/checkpoints: {SUPERSAM_URL}" if name.endswith(DEFAULT_MODEL) else ""
        raise RuntimeError(f"MFM Mesh Picker: {name} is not in models/checkpoints.{hint}")
    _ENGINES.clear()   # one model in memory
    if is_supersam(name):
        import nodes as comfy_nodes

        loader = comfy_nodes.NODE_CLASS_MAPPINGS.get("H3SuperSAMUnifiedLoader")
        if loader is None:
            raise RuntimeError("MFM Mesh Picker: Super SAM checkpoints need the SuperSAM nodes "
                               "(https://github.com/alisson-anjos/SuperSAM). Without them, pick a SAM 3.1 checkpoint "
                               "(sam3.1_multiplex) in sam_model.")
        eng = {"kind": "supersam", "pipe": loader().load(name, "auto")[0]}
    else:
        import comfy.sd

        out = comfy.sd.load_checkpoint_guess_config(path, output_vae=False, output_clip=True,
                                                    embedding_directory=folder_paths.get_folder_paths("embeddings"))
        if out[0] is None or out[1] is None:
            raise RuntimeError(f"MFM Mesh Picker: {name} is not a SAM 3.1 checkpoint (no model or text encoder in it)")
        eng = {"kind": "sam31", "model": out[0], "clip": out[1]}
    _ENGINES[name] = eng
    return eng


def _frame_tensor(sess: dict, f: int) -> torch.Tensor:
    return torch.from_numpy(sess["frames"][f]).float().div(255.0)[None]


def candidates(sess: dict, f: int) -> list[tuple[float, np.ndarray]]:
    """(score, bool mask at view size) of what Super SAM finds for the prompt on frame f, left to right. Cached."""
    cache = sess["cands"]
    if f in cache:
        return cache[f]
    eng = sess["engine"]
    inst: list = []
    if eng["kind"] == "supersam":
        cls, _ = _supersam()
        with torch.inference_mode():
            cls().segment(super_sam_pipe=eng["pipe"], images=_frame_tensor(sess, f), prompt=sess["prompt"],
                          confidence_threshold=sess["threshold"], isolate_top_instance=False, ref_priority=0.0,
                          offload_after_run=False, temporal_tracking=False, instances=inst)
    else:  # ComfyUI's SAM 3.1: text detection, every instance of each comma-separated prompt
        from comfy_extras.nodes_sam3 import SAM3_Detect

        with torch.inference_mode():
            masks, boxes = SAM3_Detect.execute(model=eng["model"], image=_frame_tensor(sess, f), conditioning=_text_cond(sess),
                                               threshold=sess["threshold"], refine_iterations=2, individual_masks=True).args
        scores = [b.get("score", 1.0) for b in (boxes[0] if boxes else [])]
        inst = [[(scores[i] if i < len(scores) else 1.0, (masks[i] > 0.5).cpu()) for i in range(masks.shape[0])]]
    found: list[tuple[float, np.ndarray]] = []
    for score, m in sorted(inst[0] if inst else [], key=lambda x: -float(x[0])):
        m = m.numpy().astype(bool)
        if m.mean() < 0.002 or any((m & o).sum() > 0.8 * min(m.sum(), o.sum()) for _, o in found):
            continue
        found.append((float(score), m))
    found.sort(key=lambda sm: np.nonzero(sm[1].any(0))[0].mean())
    cache[f] = found
    return found


def _text_cond(sess: dict):
    """SAM 3.1 text conditioning for the prompt; each comma-separated part may find up to 8 objects."""
    if sess.get("cond") is None:
        clip = sess["engine"]["clip"]
        parts = [p.strip() for p in sess["prompt"].split(",") if p.strip()] or ["person"]
        text = ", ".join(p if ":" in p else f"{p}:8" for p in parts)
        sess["cond"] = clip.encode_from_tokens_scheduled(clip.tokenize(text))
    return sess["cond"]


def _sam31(sess: dict):
    """The SAM 3.1 that clicks points and tracks: ComfyUI's own, or the one inside the Super SAM checkpoint."""
    eng = sess["engine"]
    if eng["kind"] == "sam31":
        return eng["model"]
    if sess.get("sam31") is None:
        _, mod = _supersam()
        sess["sam31"] = mod._native_sam31_from_pipe(eng["pipe"])
    return sess["sam31"]


def point_mask(sess: dict, f: int, points: list[dict]) -> np.ndarray:
    """SAM 3.1 mask from keep / exclude points (relative coordinates). Cached."""
    key = (f, json.dumps(points, sort_keys=True))
    if key in sess["points"]:
        return sess["points"][key]
    from comfy_extras.nodes_sam3 import SAM3_Detect

    H, W = sess["frames"].shape[1:3]
    pos = [{"x": p["x"] * W, "y": p["y"] * H} for p in points if p["label"]]
    neg = [{"x": p["x"] * W, "y": p["y"] * H} for p in points if not p["label"]]
    with torch.inference_mode():
        masks = SAM3_Detect.execute(model=_sam31(sess), image=_frame_tensor(sess, f), positive_coords=json.dumps(pos),
                                    negative_coords=json.dumps(neg), threshold=0.3, refine_iterations=2).args[0]
    m = (masks[0].cpu().numpy() > 0.5) if masks.numel() else np.zeros((H, W), bool)
    sess["points"][key] = m
    return m


def frame_objects(sess: dict, f: int, state: dict) -> list[dict]:
    """Every clickable object of frame f: the Super SAM ones (a1, a2, ... left to right) and the point ones."""
    objs = [{"id": f"a{i + 1}", "label": sess["prompt"], "source": "auto", "score": round(s, 3), "mask": m}
            for i, (s, m) in enumerate(candidates(sess, f))]
    for eid, pts in added_on(state, f).items():
        m = point_mask(sess, f, pts)
        if m.sum() >= 16:
            objs.append({"id": eid, "label": "points", "source": "points", "entry": eid, "points": pts, "score": None, "mask": m})
    return objs


def pick_mask(sess: dict, f: int, ids: list[str], state: dict) -> np.ndarray:
    H, W = sess["frames"].shape[1:3]
    out = np.zeros((H, W), bool)
    for o in frame_objects(sess, f, state):
        if o["id"] in ids:
            out |= o["mask"]
    return out


# ------------------------------------------------------------------------------------------------------- tracking

def _track(sess: dict, start: int, mask: np.ndarray, end: int) -> np.ndarray:
    """SAM 3.1 memory tracking of one object from frame `start` to frame `end` (either direction), inclusive."""
    from comfy_extras.nodes_sam3 import SAM3_TrackToMask, SAM3_VideoTrack

    step = 1 if end >= start else -1
    idx = list(range(start, end + step, step))
    if len(idx) == 1:
        return mask[None]
    frames = torch.from_numpy(sess["frames"][idx]).float().div(255.0)
    with torch.inference_mode():
        data = SAM3_VideoTrack.execute(images=frames, model=_sam31(sess), initial_mask=torch.from_numpy(mask)[None].float(),
                                       max_objects=1).args[0]
        out = SAM3_TrackToMask.execute(track_data=data, object_indices="").args[0]
    out = out.float().cpu()
    H, W = mask.shape
    if out.shape[1:] != (H, W):
        out = torch.nn.functional.interpolate(out[:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0]
    return out.numpy() > 0.5


def _track_key(state: dict, k: int) -> str:
    return json.dumps([(f, sorted(ids), [added_on(state, f).get(i) for i in sorted(ids)])
                       for f, ids in picks_of(state, k).items()], sort_keys=True)


def person_track(sess: dict, state: dict, k: int, T: int, status=None) -> np.ndarray:
    """(T, H, W) bool: each pick of person k tracked back and forth until halfway to that person's neighbouring picks.
    Cached by the picks, so a full run after "Track" (or a new pick of the other person) does not track again."""
    key = _track_key(state, k)
    if key in sess["tracks"]:
        return sess["tracks"][key]
    H, W = sess["frames"].shape[1:3]
    out = np.zeros((T, H, W), bool)
    picks = [(f, ids) for f, ids in picks_of(state, k).items() if 0 <= f < T]
    for i, (f, ids) in enumerate(picks):
        if status:
            status(f"person {k}: tracking from frame {f} ({i + 1}/{len(picks)})", i / max(1, len(picks)))
        lo = 0 if i == 0 else (picks[i - 1][0] + f) // 2 + 1
        hi = T - 1 if i == len(picks) - 1 else (f + picks[i + 1][0]) // 2
        m = pick_mask(sess, f, ids, state)
        if not m.any():
            continue
        out[f:hi + 1] = _track(sess, f, m, hi)
        if lo < f:
            out[lo:f + 1] = _track(sess, f, m, lo)[::-1]
    sess["tracks"][key] = out
    while len(sess["tracks"]) > 6:
        sess["tracks"].pop(next(iter(sess["tracks"])))
    return out


def cached_track(sess: dict, state: dict, k: int):
    return sess["tracks"].get(_track_key(state, k)) if picks_of(state, k) else None


# -------------------------------------------------------------------------------------------------------- session

def _video_key(images: torch.Tensor) -> str:
    T = images.shape[0]
    idx = sorted({0, T // 2, T - 1})
    small = torch.nn.functional.interpolate(images[idx][..., :3].movedim(-1, 1).float(), size=(32, 32), mode="area")
    h = hashlib.sha1((small * 255).round().byte().cpu().numpy().tobytes())
    h.update(str(tuple(images.shape)).encode())
    return h.hexdigest()[:16]


def session_for(images: torch.Tensor, engine: dict, prompt: str, threshold: float) -> tuple[str, dict]:
    sid = hashlib.sha1(f"{_video_key(images)}|{id(engine)}|{prompt}|{threshold:.3f}".encode()).hexdigest()[:16]
    sess = _SESSIONS.get(sid)
    if sess is None:
        T, H, W = images.shape[:3]
        sc = min(1.0, VIEW_SIDE / max(H, W))
        size = (max(16, round(W * sc)), max(16, round(H * sc)))
        sess = {"frames": _tensor_to_uint8(images[..., :3], size), "engine": engine, "prompt": prompt, "threshold": threshold,
                "cands": {}, "points": {}, "tracks": {}, "sam31": None, "cond": None, "lock": threading.Lock(), "files": {}}
        _SESSIONS[sid] = sess
        while len(_SESSIONS) > MAX_SESSIONS:
            _SESSIONS.popitem(last=False)
    sess["engine"] = engine
    _SESSIONS.move_to_end(sid)
    return sid, sess


# --------------------------------------------------------------------------------------------------- panel files

def _save(img, prefix: str, ext: str = "jpg") -> dict:
    import folder_paths

    d = os.path.join(folder_paths.get_temp_directory(), SUB)
    os.makedirs(d, exist_ok=True)
    name = f"{prefix}_{uuid.uuid4().hex[:10]}.{ext}"
    if ext == "png":
        img.save(os.path.join(d, name), compress_level=1)
    else:
        img.save(os.path.join(d, name), quality=85)
    return {"filename": name, "subfolder": SUB, "type": "temp"}


def _mask_file(sess: dict, key, m: np.ndarray) -> dict:
    """A mask as a white-on-transparent PNG (the panel colors it, outlines it and hit-tests it). Written once per key."""
    from PIL import Image

    if key not in sess["files"]:
        a = Image.fromarray(m.astype(np.uint8) * 255)
        rgba = Image.new("RGBA", a.size, (255, 255, 255, 0))
        rgba.putalpha(a)
        sess["files"][key] = _save(rgba, "m", "png")
    return sess["files"][key]


def _box(m: np.ndarray) -> list[float]:
    ys, xs = np.nonzero(m)
    if not len(xs):
        return [0, 0, 0, 0]
    H, W = m.shape
    return [round(xs.min() / W, 4), round(ys.min() / H, 4), round((xs.max() + 1 - xs.min()) / W, 4),
            round((ys.max() + 1 - ys.min()) / H, 4)]


def panel_object(sess: dict, f: int, o: dict) -> dict:
    key = ("obj", f, o["id"], json.dumps(o.get("points")))
    return {"id": o["id"], "label": o["label"], "source": o["source"], "entry": o.get("entry"), "score": o["score"],
            "area": round(float(o["mask"].mean()), 5), "box": _box(o["mask"]), "mask": _mask_file(sess, key, o["mask"])}


def frame_view(sess: dict, f: int, state: dict) -> dict:
    """What the panel needs for frame f: the image, its objects and (after tracking) each person's tracked mask."""
    from PIL import Image

    if ("img", f) not in sess["files"]:
        sess["files"][("img", f)] = _save(Image.fromarray(sess["frames"][f]), "f")
    H, W = sess["frames"].shape[1:3]
    tracks = []
    for k in range(1, MAX_PEOPLE + 1):
        tr = cached_track(sess, state, k)
        if tr is not None and f < tr.shape[0] and tr[f].any():
            tracks.append({"person": k, "mask": _mask_file(sess, ("trk", _track_key(state, k), f), tr[f])})
    return {"frame": f, "width": int(W), "height": int(H), "image": sess["files"][("img", f)],
            "objects": [panel_object(sess, f, o) for o in frame_objects(sess, f, state)], "tracks": tracks}


def _small(frames_u8, idx: list[int]) -> list:
    from PIL import Image

    out = []
    for f in idx:
        im = Image.fromarray(frames_u8[f])
        out.append(im.resize((max(1, round(im.width * THUMB_H / im.height)), THUMB_H), Image.BILINEAR))
    return out


def timeline_index(T: int) -> list[int]:
    n = min(T, TIMELINE_MAX)
    return sorted({round(i * (T - 1) / max(1, n - 1)) for i in range(n)})


def strip_files(sess: dict) -> list[dict]:
    """Plain thumbnails of the frames (the strip and the scrubber before tracking), written once per session."""
    if "thumbs" not in sess:
        idx = timeline_index(sess["frames"].shape[0])
        sess["thumbs"] = [{"f": f, **_save(im, "t")} for f, im in zip(idx, _small(sess["frames"], idx))]
    return sess["thumbs"]


def timeline_files(sess: dict, tracks: dict[int, np.ndarray], overlay: torch.Tensor | None) -> list[dict] | None:
    """The whole-video scrubber: the meshes over the video after a full run, else the tracked people tinted."""
    from PIL import Image

    T, H, W = sess["frames"].shape[:3]
    idx = timeline_index(T)
    size = (max(1, round(W * THUMB_H / H)), THUMB_H)
    if overlay is not None and overlay.shape[0] >= T:
        small = _tensor_to_uint8(overlay[idx], size)
        return [{"f": f, **_save(Image.fromarray(small[i]), "o")} for i, f in enumerate(idx)]
    if not tracks:
        return None
    out = []
    for f in idx:
        img = sess["frames"][f].astype(np.float32)
        for k, tr in tracks.items():
            m = tr[f]
            img[m] = img[m] * 0.45 + np.array(PERSON_RGB[k - 1], np.float32) * 0.55
        out.append({"f": f, **_save(Image.fromarray(img.clip(0, 255).astype(np.uint8)).resize(size, Image.BILINEAR), "k")})
    return out


def report(state: dict, tracks: dict[int, np.ndarray], T: int) -> dict:
    """Per person and frame: p = picked there, t = tracked, - = no mask; plus the stretches without a mask between the
    first and the last frame the person is found on (probably lost: worth a pick there)."""
    status, lost = {}, []
    for k in range(1, MAX_PEOPLE + 1):
        picks = picks_of(state, k)
        tr = tracks.get(k)
        seen = tr.reshape(T, -1).any(1) if tr is not None else np.zeros(T, bool)
        status[str(k)] = "".join("p" if f in picks else "t" if seen[f] else "-" for f in range(T))
        if seen.any():
            first, last = int(np.argmax(seen)), int(T - 1 - np.argmax(seen[::-1]))
            f = first
            while f <= last:
                if not seen[f]:
                    g = f
                    while g + 1 <= last and not seen[g + 1]:
                        g += 1
                    lost.append({"person": k, "start": f, "end": g})
                    f = g
                f += 1
    return {"status": status, "lost": lost, "tracked": sorted(tracks)}


# ----------------------------------------------------------------------------------------------------------- node

class _Status:
    """Live status lines for the panel (text, progress, elapsed time) next to the ComfyUI progress bar."""

    def __init__(self, uid):
        self.uid, self.t0 = str(uid), time.time()

    def __call__(self, text: str, progress: float | None = None, log: bool = True) -> None:
        try:
            from server import PromptServer

            PromptServer.instance.send_sync("mfm_meshpick_status", {"node": self.uid, "text": text, "progress": progress,
                                                                     "elapsed": round(time.time() - self.t0, 1), "log": log})
        except Exception:
            pass


class _StatusProgress(_Progress):
    """The extractor's progress, also sent to the panel (at most twice a second)."""

    def __init__(self, status: _Status, lo: float = 0.0, hi: float = 1.0):
        super().__init__(lo, hi)
        self.status, self.last = status, 0.0

    def sub(self, lo: float, hi: float) -> "_StatusProgress":
        child = super().sub(lo, hi)
        child.__class__ = _StatusProgress
        child.status, child.last = self.status, 0.0
        return child

    def __call__(self, frac: float) -> None:
        super().__call__(frac)
        now = time.time()
        if now - self.last > 0.5:
            self.last = now
            self.status("fitting the meshes (GNM)", self.lo + (self.hi - self.lo) * max(0.0, min(1.0, frac)), log=False)


class MFM_MeshPicker:
    """Pick by hand (on any frames) who gets a mesh, track them with Super SAM / SAM 3.1, extract color-coded meshes."""

    CATEGORY = "MFM / FaceMotion"
    FUNCTION = "pick"
    OUTPUT_NODE = True
    RETURN_TYPES = ("IMAGE", "IMAGE", "MFM_PEOPLE", "INT", "MASK", "MASK", "STRING", "FLOAT")
    RETURN_NAMES = ("mesh_only", "mesh_overlay", "people", "people_count", "person_1_mask", "person_2_mask", "report", "fps")

    @classmethod
    def INPUT_TYPES(cls):
        base = MFM_GNMExtractMultiPerson.INPUT_TYPES()
        req = dict(base["required"])
        req.pop("max_people")
        opt = {k: v for k, v in base["optional"].items() if k not in ("person_1_mask", "person_2_mask")}
        return {
            "required": {
                "images": req.pop("images"),
                "fps": req.pop("fps"),
                "sam_model": (model_choices(), {"default": DEFAULT_MODEL, "tooltip": "Finds, clicks and tracks the people. Super SAM (default, needs the SuperSAM nodes): Molmo-3 finds them, its SAM 3.1 tracks. A plain SAM 3.1 checkpoint (sam3.1_multiplex) works with ComfyUI alone. Loaded once and kept."}),
                "prompt": ("STRING", {"default": "person", "tooltip": "What Super SAM outlines to click (any language). Points pick anything else."}),
                "threshold": ("FLOAT", {"default": 0.30, "min": 0.05, "max": 0.95, "step": 0.05, "tooltip": "Super SAM confidence for the clickable objects."}),
                "color_mode": (["per_person", *mfm_render.COLOR_MODES], {"default": "per_person", "tooltip": "per_person: person 1 blue, person 2 red, so the mesh says which person is <Picture 1> / <Picture 2>. Any other mode draws both people in that look (it overrides the Mesh Options color_mode)."}),
                **req,
                "selection": ("STRING", {"default": "{}", "multiline": False}),
            },
            "optional": {
                "super_sam_pipe": ("SUPER_SAM_PIPE", {"tooltip": "Optional: a Super SAM loaded elsewhere in the workflow (shares it, sam_model is ignored)."}),
                **opt,
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    def pick(self, images, fps, sam_model, prompt, threshold, color_mode="per_person", selection="{}", super_sam_pipe=None,
             unique_id=None, **kw):
        status = _Status(unique_id)
        state = parse_state(selection)
        T = int(images.shape[0])
        status("loading the frames", 0.0)
        if super_sam_pipe is not None:
            engine = _ENGINES.setdefault(f"pipe:{id(super_sam_pipe)}", {"kind": "supersam", "pipe": super_sam_pipe})
        else:
            status(f"loading {sam_model}", 0.0)
            engine = load_engine(sam_model)
        sid, sess = session_for(images, engine, str(prompt).strip() or "person", float(threshold))
        people = [k for k in range(1, MAX_PEOPLE + 1) if picks_of(state, k)]
        lines, tracks = [], {}
        with sess["lock"]:
            thumbs = strip_files(sess)
            if state["run"] != "load" and people:
                for n, k in enumerate(people):
                    def sub(text, p, n=n):
                        status(text, 0.05 + 0.3 * (n + (p or 0)) / len(people))
                    tracks[k] = person_track(sess, state, k, T, sub)
            else:
                tracks = {k: tr for k in people if (tr := cached_track(sess, state, k)) is not None}
        for k, tr in tracks.items():
            seen = tr.reshape(T, -1).any(1)
            lines.append(f"person {k} ({mfm_render.PERSON_PALETTES[k - 1]['name']}): picked on frames "
                         f"{sorted(picks_of(state, k))}, found on {int(seen.sum())}/{T} frames")

        empty = torch.zeros((1, 64, 64, 3))
        masks = [torch.from_numpy(tracks[k].astype(np.float32)) for k in people if k in tracks]
        mo = ov = None
        ppl, n = {"npz_paths": [], "colors": [], "present": []}, 0
        if state["run"] == "full":
            if not people:
                lines.append(f"nobody picked: the faces of the first frame (up to {MAX_PEOPLE}), left to right")
            status("fitting the meshes (GNM)", 0.35)
            if color_mode != "per_person":
                kw["render_options"] = {**(kw.get("render_options") or {}), "color_mode": color_mode}
            mo, ov, ppl, n = MFM_GNMExtractMultiPerson().extract(
                images, fps, len(masks) if masks else MAX_PEOPLE, person_masks=masks or None,
                person_colors=color_mode == "per_person", progress=_StatusProgress(status).sub(0.35, 0.97), **kw)
            lines.append(f"{n} mesh(es)")
        else:
            lines.append("frames loaded" if state["run"] == "load" else "people tracked (run the workflow for the meshes)")
        status("making the previews", 0.97, log=False)
        with sess["lock"]:
            timeline = timeline_files(sess, tracks, ov)
        H, W = sess["frames"].shape[1:3]
        ui = {"sid": sid, "count": T, "fps": float(fps), "width": int(W), "height": int(H), "thumbs": thumbs,
              "timeline": timeline, "timeline_kind": "meshes" if ov is not None else "tracks" if timeline else "frames",
              "colors": ["#%02x%02x%02x" % c for c in PERSON_RGB], **report(state, tracks, T)}
        status(lines[-1], 1.0)
        m1 = masks[0] if masks else None
        m2 = masks[1] if len(masks) > 1 else None
        return {"ui": {"mfm_meshpick": [ui]},
                "result": (mo if mo is not None else empty, ov if ov is not None else empty, ppl, n, m1, m2, "\n".join(lines), float(fps))}


def register_routes() -> None:
    try:
        from aiohttp import web
        from server import PromptServer
    except Exception:
        return
    routes = PromptServer.instance.routes

    async def _run(request, work):
        body = await request.json()
        sess = _SESSIONS.get(str(body.get("sid")))
        if sess is None:
            return web.json_response({"error": "These frames are no longer in memory: press ▶ Load frames again."}, status=404)
        f = max(0, min(sess["frames"].shape[0] - 1, int(body.get("frame", 0))))

        def job():
            with sess["lock"]:
                return work(sess, f, body)

        try:
            out = await asyncio.get_running_loop().run_in_executor(None, job)
        except Exception as e:  # shown in the panel
            return web.json_response({"error": f"{type(e).__name__}: {e}"}, status=500)
        return web.json_response(out, status=400 if "error" in out else 200)

    @routes.post("/mfm/meshpick/frame")
    async def frame(request):
        """One frame for the panel ({sid, frame, state}): image, Super SAM objects, point objects, tracked masks."""
        return await _run(request, lambda sess, f, b: frame_view(sess, f, parse_state(json.dumps(b.get("state") or {}))))

    @routes.post("/mfm/meshpick/points")
    async def points(request):
        """An object from keep / exclude points on one frame ({sid, frame, entry: {id, points}})."""
        def work(sess, f, b):
            st = parse_state(json.dumps({"frames": {str(f): {"1": {"added": [b.get("entry") or {}]}}}}))
            add = st["frames"].get(f, {}).get("1", {}).get("added") or []
            if not add:
                return {"error": "Place at least one keep point."}
            objs = [o for o in frame_objects(sess, f, st) if o["id"] == add[0]["id"]]
            if not objs:
                return {"error": "The points gave an empty mask: try other points."}
            return {"objects": [panel_object(sess, f, o) for o in objs]}
        return await _run(request, work)


NODE_CLASS_MAPPINGS = {"MFM_MeshPicker": MFM_MeshPicker}
NODE_DISPLAY_NAME_MAPPINGS = {"MFM_MeshPicker": "MFM Mesh Picker (Super SAM, 2 people)"}
