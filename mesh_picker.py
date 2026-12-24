"""MFM Mesh Picker (Super SAM): pick by hand who gets a mesh, on any frames of the video, and extract the meshes.

The panel in the node works like the BFS Video Segment Picker: a strip of frames on top, the chosen frame below with
the people Super SAM finds on it outlined (hover one to see it, click to give it to the active person), points for
anything it missed, and a whole-video scrubber that shows the tracked people (and, after a full run, the meshes).
Up to two people: person 1 = blue mask = <Picture 1>, person 2 = red mask = <Picture 2>.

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
from pathlib import Path

import numpy as np
import torch

from . import mfm_render
from .nodes import MFM_GNMLandmarks2D, MFM_GNMExtractMultiPerson, _Progress, _tensor_to_uint8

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


# How "Apply tracking" (and a full run) turns the picks into masks, same names as the BFS Video Segment Picker.
SCOPES = ["fill only empty masks", "only this frame", "from active frame onward", "from first selected frame onward",
          "all frames"]


def _parse_entry(e) -> dict | None:
    """One added entry of a frame, like the BFS Segment Picker's: {id, points} (keep / exclude points), {id, text}
    (found by text), {id, strokes} (painted), any of them with remove=True (cut out of the person's mask), or
    {id, target, strokes} (brush edits of the object `target`: painted strokes grow it, erase strokes trim it)."""
    try:
        if not isinstance(e, dict) or not e.get("id"):
            return None
        out: dict = {"id": str(e["id"])[:32]}
        if e.get("remove"):
            out["remove"] = True
        if e.get("text"):
            t = str(e["text"]).strip()[:200]
            return {**out, "text": t} if t else None
        if e.get("strokes"):
            strokes = []
            for st in list(e["strokes"])[:300]:
                pts = [[round(_clamp01(x), 4), round(_clamp01(y), 4)] for x, y in list(st.get("pts") or [])[:4000]]
                if pts:
                    strokes.append({"r": round(min(0.2, max(0.001, float(st.get("r", 0.02)))), 4), "pts": pts,
                                    **({"erase": True} if st.get("erase") else {})})
            if not strokes:
                return None
            if e.get("target"):
                return {"id": out["id"], "target": str(e["target"])[:40], "strokes": strokes}
            return {**out, "strokes": strokes}
        pts = [{"x": round(_clamp01(p["x"]), 4), "y": round(_clamp01(p["y"]), 4), "label": 1 if p.get("label", 1) else 0}
               for p in e.get("points") or []]
        return {**out, "points": pts} if any(p["label"] for p in pts) else None
    except (KeyError, TypeError, ValueError, AttributeError):
        return None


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
            added = [e for e in map(_parse_entry, v.get("added") or []) if e]
            out[str(pk)] = {"selected": [str(i) for i in v.get("selected") or []], "added": added}
        frames[f] = out
    run = s.get("run") if s.get("run") in ("load", "track") else "full"
    scope = s.get("scope") if s.get("scope") in SCOPES else SCOPES[0]
    try:
        active = max(0, int(s.get("active") or 0))
    except (TypeError, ValueError):
        active = 0
    return {"frames": frames, "run": run, "scope": scope, "active": active}


def picks_of(state: dict, k: int) -> dict[int, list[str]]:
    """{frame: selected object ids} of person k (1-based)."""
    out = {}
    for f, per in state["frames"].items():
        sel = (per.get(str(k)) or {}).get("selected") or []
        if sel:
            out[f] = sel
    return dict(sorted(out.items()))


def added_on(state: dict, f: int) -> dict[str, dict]:
    """Entries added on frame f (by either person: both select from the same objects), by id."""
    return {e["id"]: e for per in state["frames"].get(f, {}).values() for e in per["added"]}


def _obj_sig(state: dict, f: int, oid: str):
    """What decides the mask of object oid on frame f: its entry and the brush edits on it (None for a plain auto one;
    a points entry without edits keeps the old signature, so tracks cached by older versions still match)."""
    ent = added_on(state, f)
    e = ent.get(oid.split(".")[0])
    edits = [x["strokes"] for x in ent.values() if x.get("target") == oid]
    if not edits:
        return (e["points"] if set(e) == {"id", "points"} else {k: v for k, v in e.items() if k != "id"}) if e else None
    return [{k: v for k, v in e.items() if k != "id"} if e else None, edits]


# ------------------------------------------------------------------------------------------------------ Super SAM

def _supersam():
    """Super SAM's segment node class and module (from ComfyUI's registry: no import path to guess)."""
    import nodes as comfy_nodes

    cls = comfy_nodes.NODE_CLASS_MAPPINGS.get("H3SuperSAMSegmentAdvanced")
    if cls is None:
        raise RuntimeError("MFM Mesh Picker needs the SuperSAM nodes: https://github.com/alisson-anjos/SuperSAM")
    return cls, sys.modules[cls.__module__]


DEFAULT_MODEL = "sam3.1_multiplex_fp16.safetensors"   # ComfyUI's own SAM 3.1: no other node pack
SAM31_URL = "https://huggingface.co/Comfy-Org/sam3.1/blob/main/checkpoints/sam3.1_multiplex_fp16.safetensors"
SUPERSAM_MODEL = "supersam_molmo3_4b_int8_convrot.safetensors"
SUPERSAM_URL = "https://huggingface.co/Alissonerdx/SuperSAM/blob/main/unified/supersam_molmo3_4b_int8_convrot.safetensors"
_ENGINES: "OrderedDict[str, dict]" = OrderedDict()   # loaded models, by checkpoint name (kept between runs)


def model_choices() -> list[str]:
    """SAM 3.1 (the default) on top, then Super SAM and other SAM checkpoints, from models/checkpoints."""
    import folder_paths

    names = [n for n in folder_paths.get_filename_list("checkpoints") if "sam3" in n.lower() or "supersam" in n.lower()]
    names.sort(key=lambda n: (0 if n.endswith(DEFAULT_MODEL) else 1 if "supersam" in n.lower() else 2, n.lower()))
    if not any(n.endswith(SUPERSAM_MODEL) for n in names):
        names.append(SUPERSAM_MODEL)  # offered even before it is downloaded (the error says where to get it)
    return names if any(n.endswith(DEFAULT_MODEL) for n in names) else [DEFAULT_MODEL, *names]


def _download_checkpoint(url: str, filename: str) -> str:
    """Download a picker model from Hugging Face into models/checkpoints (first use), logging where and how big."""
    import shutil

    import folder_paths

    repo_id, rest = url.split("huggingface.co/", 1)[1].split("/blob/main/", 1)
    repo_id = repo_id.strip("/")
    dest_dir = folder_paths.get_folder_paths("checkpoints")[0]
    dest = os.path.join(dest_dir, filename)
    print(f"[MFM] Mesh Picker: {filename} is not in models/checkpoints; downloading it once from "
          f"https://huggingface.co/{repo_id} into {dest_dir} (several GB, the progress bar follows)", flush=True)
    t0 = time.time()
    try:
        from huggingface_hub import hf_hub_download

        staging = os.path.join(dest_dir, ".mfm_download")
        got = hf_hub_download(repo_id=repo_id, filename=rest, local_dir=staging)
        shutil.move(got, dest)
        shutil.rmtree(staging, ignore_errors=True)
    except Exception as e:
        raise RuntimeError(f"MFM Mesh Picker: could not download {filename} ({e}). "
                           f"Download it by hand into models/checkpoints: {url}") from e
    print(f"[MFM] Mesh Picker: downloaded {filename} ({os.path.getsize(dest) / 2**30:.2f} GB) in "
          f"{time.time() - t0:.0f}s -> {dest}", flush=True)
    return dest


def is_supersam(name: str) -> bool:
    return "supersam" in os.path.basename(name).lower()


def load_engine(name: str) -> dict:
    """{"kind": "supersam", "pipe"} for a Super SAM checkpoint (needs the SuperSAM nodes), else ComfyUI's own SAM 3.1:
    {"kind": "sam31", "model", "clip"}. One model at a time stays loaded."""
    import folder_paths

    if name in _ENGINES:
        _ENGINES.move_to_end(name)
        return _ENGINES[name]
    loader = None
    if is_supersam(name):
        import nodes as comfy_nodes

        loader = comfy_nodes.NODE_CLASS_MAPPINGS.get("H3SuperSAMUnifiedLoader")
        if loader is None:
            raise RuntimeError("MFM Mesh Picker: Super SAM checkpoints need the SuperSAM nodes "
                               "(https://github.com/alisson-anjos/SuperSAM). Without them, pick a SAM 3.1 checkpoint "
                               "(sam3.1_multiplex) in sam_model.")
    path = folder_paths.get_full_path("checkpoints", name)
    if path is None:
        url = SAM31_URL if name.endswith(DEFAULT_MODEL) else SUPERSAM_URL if name.endswith(SUPERSAM_MODEL) else ""
        if not url:
            raise RuntimeError(f"MFM Mesh Picker: {name} is not in models/checkpoints.")
        path = _download_checkpoint(url, os.path.basename(name))
    _ENGINES.clear()   # one model in memory
    if loader is not None:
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


def engine(sess: dict) -> dict:
    """The session's model, loaded only when something needs it (a run with every track cached loads nothing)."""
    if sess.get("ext") is not None:
        return sess["ext"]
    return load_engine(sess["model"])


def unload(sess: dict | None = None) -> None:
    """Free the picker's models from VRAM (and drop the ones it loaded itself). Tracks and outlines stay cached."""
    import gc

    import comfy.model_management as mm

    def off_gpu(pipe: dict, drop: bool) -> None:
        if pipe.get("_native_sam31") is not None:
            patchers.append(pipe["_native_sam31"])
        for v in list(pipe.values()):
            if isinstance(v, torch.nn.Module):
                v.to("cpu")
        if drop:
            pipe.clear()

    patchers = []
    for eng in list(_ENGINES.values()):
        if eng["kind"] == "sam31":
            patchers += [eng["model"], getattr(eng["clip"], "patcher", None)]
        else:  # a Super SAM the picker loaded: off the GPU, then let it go
            off_gpu(eng["pipe"], drop=True)
    for s in list(_SESSIONS.values()):
        if s.get("sam31") is not None:
            patchers.append(s["sam31"])
        s["sam31"] = None
        s["cond"] = None
        ext = s.get("ext")
        if ext is not None:  # a pipe from the workflow: not ours to drop, move it off the GPU
            off_gpu(ext["pipe"], drop=False)
    for p in patchers:
        if p is not None:
            try:
                mm.unload_model_and_clones(p)
            except Exception:
                pass
    _ENGINES.clear()
    gc.collect()
    mm.soft_empty_cache()


def _frame_tensor(sess: dict, f: int) -> torch.Tensor:
    return torch.from_numpy(sess["frames"][f]).float().div(255.0)[None]


def candidates(sess: dict, f: int) -> list[tuple[float, np.ndarray]]:
    """(score, bool mask at view size) of what Super SAM finds for the prompt on frame f, left to right. Cached."""
    cache = sess["cands"]
    if f not in cache:
        cache[f] = _detect(sess, f, sess["prompt"])
    return cache[f]


def text_masks(sess: dict, f: int, text: str) -> list[tuple[float, np.ndarray]]:
    """🔎 Find: what the model finds for another text on frame f (Super SAM: Molmo-3; SAM 3.1: its text prompt). Cached."""
    key = ("text", f, text)
    if key not in sess["points"]:
        sess["points"][key] = _detect(sess, f, text)
    return sess["points"][key]


def _detect(sess: dict, f: int, prompt: str) -> list[tuple[float, np.ndarray]]:
    eng = engine(sess)
    inst: list = []
    if eng["kind"] == "supersam":
        cls, _ = _supersam()
        with torch.inference_mode():
            cls().segment(super_sam_pipe=eng["pipe"], images=_frame_tensor(sess, f), prompt=prompt,
                          confidence_threshold=sess["threshold"], isolate_top_instance=False, ref_priority=0.0,
                          offload_after_run=False, temporal_tracking=False, instances=inst)
    else:  # ComfyUI's SAM 3.1: text detection, every instance of each comma-separated prompt
        from comfy_extras.nodes_sam3 import SAM3_Detect

        with torch.inference_mode():
            masks, boxes = SAM3_Detect.execute(model=eng["model"], image=_frame_tensor(sess, f), conditioning=_text_cond(sess, prompt),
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
    return found


def _text_cond(sess: dict, prompt: str):
    """SAM 3.1 text conditioning for a prompt; each comma-separated part may find up to 8 objects. Cached."""
    conds = sess.setdefault("conds", {})
    if prompt not in conds:
        clip = engine(sess)["clip"]
        parts = [p.strip() for p in prompt.split(",") if p.strip()] or ["person"]
        text = ", ".join(p if ":" in p else f"{p}:8" for p in parts)
        conds[prompt] = clip.encode_from_tokens_scheduled(clip.tokenize(text))
    return conds[prompt]


def _sam31(sess: dict):
    """The SAM 3.1 that clicks points and tracks: ComfyUI's own, or the one inside the Super SAM checkpoint."""
    eng = engine(sess)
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


def stroke_mask(H: int, W: int, strokes: list[dict], base: np.ndarray | None = None) -> np.ndarray:
    """Brush strokes (relative points, radius relative to the width) painted in order on base (or an empty mask):
    a stroke paints, an erase stroke clears."""
    import cv2

    m = base.astype(np.uint8) if base is not None else np.zeros((H, W), np.uint8)
    for st in strokes:
        v, r = 0 if st.get("erase") else 1, max(1, int(round(st["r"] * W)))
        pts = [(int(round(x * (W - 1))), int(round(y * (H - 1)))) for x, y in st["pts"]]
        cv2.circle(m, pts[0], r, v, -1)
        for a, b in zip(pts, pts[1:]):
            cv2.line(m, a, b, v, 2 * r)
            cv2.circle(m, b, r, v, -1)
    return m.astype(bool)


def frame_objects(sess: dict, f: int, state: dict) -> list[dict]:
    """Every clickable object of frame f: the Super SAM ones (a1, a2, ... left to right) and the added ones (points,
    text, painted; remove=True cuts out of the mask), with the brush edits applied to the objects they target."""
    H, W = sess["frames"].shape[1:3]
    objs = [{"id": f"a{i + 1}", "label": sess["prompt"], "source": "auto", "score": round(s, 3), "mask": m}
            for i, (s, m) in enumerate(candidates(sess, f))]
    ent = added_on(state, f)
    for eid, e in ent.items():
        if e.get("target"):
            continue
        cut = bool(e.get("remove"))
        if "points" in e:
            found = [("remove" if cut else "points", None, point_mask(sess, f, e["points"]))]
        elif "text" in e:
            found = [(e["text"], round(sc, 3), m) for sc, m in text_masks(sess, f, e["text"])]
        else:
            found = [("eraser" if cut else "brush", None, stroke_mask(H, W, e["strokes"]))]
        for j, (label, score, m) in enumerate(found):
            if m.sum() >= 16:
                objs.append({"id": eid if j == 0 else f"{eid}.{j + 1}", "label": label, "source": "added", "entry": eid,
                             "remove": cut, "score": score, "mask": m})
    for o in objs:
        edits = [x for x in ent.values() if x.get("target") == o["id"]]
        if edits:
            m = o["mask"]
            for x in edits:
                m = stroke_mask(H, W, x["strokes"], base=m)
            o["mask"], o["edits"] = m, len(edits)
    for o in objs:
        o["sig"] = json.dumps(_obj_sig(state, f, o["id"]), sort_keys=True)
    return objs


def pick_mask(sess: dict, f: int, ids: list[str], state: dict) -> np.ndarray:
    """A person's mask on frame f: the picked objects, minus the picked remove objects."""
    H, W = sess["frames"].shape[1:3]
    out, cut = np.zeros((H, W), bool), np.zeros((H, W), bool)
    for o in frame_objects(sess, f, state):
        if o["id"] in ids:
            if o.get("remove"):
                cut |= o["mask"]
            else:
                out |= o["mask"]
    return out & ~cut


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
    return json.dumps([(f, sorted(ids), [_obj_sig(state, f, i) for i in sorted(ids)])
                       for f, ids in picks_of(state, k).items()], sort_keys=True)


def _track_span(sess: dict, state: dict, picks: list, start: int, end: int, out: np.ndarray, status=None) -> None:
    """Frames start..end of out from the picks inside them: each pick tracked back and forth until halfway to its
    neighbouring picks (the first one back to start, the last one on to end)."""
    out[start:end + 1] = False
    for i, (f, ids) in enumerate(picks):
        if status:
            status(f"tracking from frame {f} ({i + 1}/{len(picks)})", i / max(1, len(picks)))
        lo = start if i == 0 else (picks[i - 1][0] + f) // 2 + 1
        hi = end if i == len(picks) - 1 else (f + picks[i + 1][0]) // 2
        m = pick_mask(sess, f, ids, state)
        if not m.any():
            continue
        out[f:hi + 1] = _track(sess, f, m, hi)
        if lo < f:
            out[lo:f + 1] = _track(sess, f, m, lo)[::-1]


def person_track(sess: dict, state: dict, k: int, T: int, status=None) -> np.ndarray:
    """(T, H, W) bool: every pick of person k tracked through the whole video ("all frames").
    Cached by the picks, so the same picks never track again."""
    key = _track_key(state, k)
    if key in sess["tracks"]:
        return sess["tracks"][key]
    disk = _disk_track(sess, key)
    if disk is not None:
        sess["tracks"][key] = disk
        return disk
    H, W = sess["frames"].shape[1:3]
    out = np.zeros((T, H, W), bool)
    picks = [(f, ids) for f, ids in picks_of(state, k).items() if 0 <= f < T]
    _track_span(sess, state, picks, 0, T - 1, out, status)
    sess["tracks"][key] = out
    _save_track(sess, key, out)
    while len(sess["tracks"]) > 6:
        sess["tracks"].pop(next(iter(sess["tracks"])))
    return out


def _pick_sigs(state: dict, k: int) -> dict[str, str]:
    """{frame: signature of person k's pick there}, to see which picks changed since the last apply."""
    return {str(f): json.dumps([sorted(ids), [_obj_sig(state, f, i) for i in sorted(ids)]], sort_keys=True)
            for f, ids in picks_of(state, k).items()}


def _applied_file(sess: dict, k: int) -> Path:
    return sess["dir"] / f"applied_p{k}.npz"


def applied(sess: dict, k: int):
    """The masks last applied for person k ({"key", "picks", "out"}), also after a ComfyUI restart."""
    a = sess.setdefault("applied", {})
    if k not in a:
        p = _applied_file(sess, k)
        if not p.exists():
            return None
        try:
            os.utime(sess["dir"])
            d = np.load(p)
            out = np.unpackbits(d["bits"], count=int(np.prod(d["shape"]))).reshape(tuple(d["shape"])).astype(bool)
            a[k] = {"key": str(d["key"]), "picks": json.loads(str(d["picks"])), "out": out}
        except Exception:
            return None
    return a[k]


def _store_applied(sess: dict, k: int, key: str, picks: dict, out: np.ndarray) -> None:
    sess.setdefault("applied", {})[k] = {"key": key, "picks": picks, "out": out}
    try:
        sess["dir"].mkdir(parents=True, exist_ok=True)
        p = _applied_file(sess, k)
        tmp = p.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, bits=np.packbits(out.reshape(-1)), shape=np.array(out.shape), key=np.array(key),
                            picks=np.array(json.dumps(picks)))
        os.replace(tmp, p)
        from .nodes import _trim_cache

        _trim_cache(keep=[sess["dir"]])
    except OSError:
        pass


def apply_person(sess: dict, state: dict, k: int, T: int, status=None) -> np.ndarray:
    """Person k's masks after applying the picks with state["scope"], starting from the last applied masks:
    fill only empty masks: changed picks replace their frame and are tracked only into the empty frames next to them;
    only this frame: the open frame only; from active frame onward / from first selected frame onward: tracked again
    from that frame on, earlier frames kept; all frames: tracked again everywhere. Unchanged picks: nothing to do."""
    key, sigs = _track_key(state, k), _pick_sigs(state, k)
    prev = applied(sess, k)
    if prev is not None and prev["key"] == key and prev["out"].shape[0] == T:
        return prev["out"]
    H, W = sess["frames"].shape[1:3]
    picks = [(f, ids) for f, ids in picks_of(state, k).items() if 0 <= f < T]
    scope = state.get("scope", SCOPES[0])
    if prev is None or prev["out"].shape != (T, H, W) or scope == "all frames":
        out = person_track(sess, state, k, T, status).copy()
    else:
        out, old = prev["out"].copy(), prev["picks"]
        if scope == "only this frame":
            a = min(T - 1, state.get("active", 0))
            ids = dict(picks).get(a)
            out[a] = pick_mask(sess, a, ids, state) if ids else False
        elif scope in ("from active frame onward", "from first selected frame onward"):
            start = min(T - 1, state.get("active", 0)) if scope == "from active frame onward" else (picks[0][0] if picks else 0)
            later = [p for p in picks if p[0] >= start]
            if later:
                _track_span(sess, state, later, start, T - 1, out, status)
        else:  # fill only empty masks
            edited = [(f, ids) for f, ids in picks if old.get(str(f)) != sigs[str(f)]]
            for i, (f, ids) in enumerate(edited):
                if status:
                    status(f"frame {f}: applying the pick and filling the empty frames next to it ({i + 1}/{len(edited)})",
                           i / max(1, len(edited)))
                m = pick_mask(sess, f, ids, state)
                if not m.any():
                    continue
                out[f] = m
                hi = lo = f
                while hi + 1 < T and not out[hi + 1].any():
                    hi += 1
                while lo > 0 and not out[lo - 1].any():
                    lo -= 1
                if hi > f:
                    out[f:hi + 1] = _track(sess, f, m, hi)
                if lo < f:
                    out[lo:f + 1] = _track(sess, f, m, lo)[::-1]
    _store_applied(sess, k, key, sigs, out)
    return out


def shown_track(sess: dict, state: dict, k: int):
    """What the panel and a frames-only run show for person k: the last applied masks, else a cached track."""
    if not picks_of(state, k):
        return None
    a = applied(sess, k)
    if a is not None and a["out"].shape[0] == sess["frames"].shape[0]:
        return a["out"]
    return cached_track(sess, state, k)


def cached_track(sess: dict, state: dict, k: int):
    if not picks_of(state, k):
        return None
    key = _track_key(state, k)
    if key not in sess["tracks"]:
        disk = _disk_track(sess, key)
        if disk is None:
            return None
        sess["tracks"][key] = disk
    return sess["tracks"][key]


def _track_file(sess: dict, key: str) -> Path:
    return sess["dir"] / f"track_{hashlib.sha1(key.encode()).hexdigest()[:16]}.npz"


def _disk_track(sess: dict, key: str):
    """A track saved by an earlier run (also after a ComfyUI restart): no segmentation again."""
    p = _track_file(sess, key)
    if not p.exists():
        return None
    try:
        os.utime(sess["dir"])  # recently used: trimmed last
        d = np.load(p)
        return np.unpackbits(d["bits"], count=int(np.prod(d["shape"]))).reshape(tuple(d["shape"])).astype(bool)
    except Exception:
        return None


def _save_track(sess: dict, key: str, out: np.ndarray) -> None:
    try:
        sess["dir"].mkdir(parents=True, exist_ok=True)
        p = _track_file(sess, key)
        tmp = p.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, bits=np.packbits(out.reshape(-1)), shape=np.array(out.shape))
        os.replace(tmp, p)
        for old in sorted(sess["dir"].glob("track_*.npz"), key=lambda q: q.stat().st_mtime)[:-6]:
            old.unlink(missing_ok=True)  # the last 6 tracks of this video, like in memory
        from .nodes import _trim_cache

        _trim_cache(keep=[sess["dir"]])  # the whole MFM cache stays under MFM_CACHE_MAX_GB (2 GB), oldest first
    except OSError:
        pass


# -------------------------------------------------------------------------------------------------------- session

def _video_key(images: torch.Tensor) -> str:
    T = images.shape[0]
    idx = sorted({0, T // 2, T - 1})
    small = torch.nn.functional.interpolate(images[idx][..., :3].movedim(-1, 1).float(), size=(32, 32), mode="area")
    h = hashlib.sha1((small * 255).round().byte().cpu().numpy().tobytes())
    h.update(str(tuple(images.shape)).encode())
    return h.hexdigest()[:16]


def session_for(images: torch.Tensor, model: str, ext: dict | None, prompt: str, threshold: float) -> tuple[str, dict]:
    """The frames, outlines and tracks of one video for one model and prompt. Keyed by the model's name (not the loaded
    object), so unloading the model keeps everything; tracks also live on disk."""
    sid = hashlib.sha1(f"{_video_key(images)}|{model}|{prompt}|{threshold:.3f}".encode()).hexdigest()[:16]
    sess = _SESSIONS.get(sid)
    if sess is None:
        T, H, W = images.shape[:3]
        sc = min(1.0, VIEW_SIDE / max(H, W))
        size = (max(16, round(W * sc)), max(16, round(H * sc)))
        from .nodes import CACHE_DIR

        sess = {"frames": _tensor_to_uint8(images[..., :3], size), "model": model, "ext": ext, "dir": CACHE_DIR / f"meshpick_{sid}",
                "prompt": prompt, "threshold": threshold,
                "cands": {}, "points": {}, "tracks": {}, "sam31": None, "cond": None, "lock": threading.Lock(), "files": {}}
        _SESSIONS[sid] = sess
        while len(_SESSIONS) > MAX_SESSIONS:
            _SESSIONS.popitem(last=False)
    sess["ext"] = ext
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
    key = ("obj", f, o["id"], o.get("sig"))
    return {"id": o["id"], "label": o["label"], "source": o["source"], "entry": o.get("entry"), "score": o["score"],
            "remove": bool(o.get("remove")), "edits": o.get("edits", 0),
            "area": round(float(o["mask"].mean()), 5), "box": _box(o["mask"]), "mask": _mask_file(sess, key, o["mask"])}


def frame_view(sess: dict, f: int, state: dict) -> dict:
    """What the panel needs for frame f: the image, its objects and (after tracking) each person's tracked mask."""
    from PIL import Image

    if ("img", f) not in sess["files"]:
        sess["files"][("img", f)] = _save(Image.fromarray(sess["frames"][f]), "f")
    H, W = sess["frames"].shape[1:3]
    tracks = []
    for k in range(1, MAX_PEOPLE + 1):
        tr = shown_track(sess, state, k)
        if tr is not None and f < tr.shape[0] and tr[f].any():
            tag = hashlib.sha1(tr[f].tobytes()).hexdigest()[:12]
            tracks.append({"person": k, "mask": _mask_file(sess, ("trk", k, f, tag), tr[f])})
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


def _picker_landmarks(group, mode, fps):
    """Reuse the fitted tracks at their working resolution. Never draw missing faces."""
    if mode == "off" or not group.get("npz_paths"):
        return None, ""
    output = None
    tracks = []
    slots = group.get("marker_slots") or range(1, len(group["npz_paths"]) + 1)
    for slot, path in zip(slots, group["npz_paths"]):
        with np.load(path) as data:
            width, height = map(int, data["size"])
            count = group["frame_count"]
            present = data["present"][:count].astype(bool) if "present" in data else np.ones(count, bool)
            xy = data["landmarks_2d"][:count]
            weights = data["landmarks_weights"][:count]
            frames = [dict(xy=np.nan_to_num(points).astype(float).round(3).tolist(),
                           weights=np.nan_to_num(w).astype(float).round(5).tolist()) if seen else None
                      for points, w, seen in zip(xy, weights, present)]
            tracks.append(dict(person=int(slot), frames=frames))
        if mode != "data_only":
            layer = MFM_GNMLandmarks2D().render({"npz_path": path}, mode, 1.8, 1.0)[0][:count]
            layer[torch.from_numpy(~present)] = 0
            if output is None:
                output = layer
            else:
                torch.maximum(output, layer, out=output)
    from .nodes import _cache_root
    root = _cache_root()
    cache = Path(os.environ.get("GNM_CACHE_DIR") or root / "gnm_cache")
    meta = cache / "prediction/v4_0/landmarks/head/edge_xxs/metadata.json"
    payload = dict(schema="gnm_v4_729_v1", width=width, height=height, fps=float(fps),
                   frame_count=int(group["frame_count"]), coordinates="pixel_xy_top_left", people=tracks)
    if meta.is_file():
        tasks = json.loads(meta.read_text(encoding="utf-8"))["signatures"][0]["tasks"]
        lm = next((t["landmarks"] for t in tasks if "landmarks" in t), {})
        if len(lm.get("landmark_indices", [])) == 729:
            payload["landmark_indices"] = lm["landmark_indices"]
            payload["edges"] = [[e["first"], e["second"]] for e in lm.get("connectivity", [])]
    if not payload.get("edges") and (root / "connectivity_729.npy").is_file():
        payload["edges"] = np.load(root / "connectivity_729.npy").tolist()
    return output, json.dumps(payload, separators=(",", ":"), allow_nan=False)


class MFM_MeshPicker:
    """Pick by hand (on any frames) who gets a mesh, track them with Super SAM / SAM 3.1, render meshes in the selected color mode."""

    CATEGORY = "MFM / FaceMotion"
    FUNCTION = "pick"
    OUTPUT_NODE = True
    RETURN_TYPES = ("IMAGE", "IMAGE", "MFM_PEOPLE", "INT", "MASK", "MASK", "STRING", "FLOAT", "IMAGE", "STRING")
    RETURN_NAMES = ("mesh_only", "mesh_overlay", "people", "people_count", "person_1_mask", "person_2_mask", "report", "fps", "landmarks_image", "landmarks_json")

    @classmethod
    def INPUT_TYPES(cls):
        base = MFM_GNMExtractMultiPerson.INPUT_TYPES()
        req = dict(base["required"])
        req.pop("max_people")
        opt = {k: v for k, v in base["optional"].items() if k not in ("person_1_mask", "person_2_mask", "body_mode", "hands_mode", "landmark_model", "gmr_expression_init", "backend")}
        return {
            "required": {
                "images": req.pop("images"),
                "fps": req.pop("fps"),
                "sam_model": (model_choices(), {"default": DEFAULT_MODEL, "tooltip": "Finds, clicks and tracks the people. sam3.1_multiplex (default): ComfyUI's own SAM 3.1, no other node pack. Super SAM (supersam_molmo3_4b_int8_convrot, needs the SuperSAM nodes): Molmo-3 finds the people, better in hard scenes (crowds, small or covered faces, a described person)."}),
                "prompt": ("STRING", {"default": "person", "tooltip": "What Super SAM outlines to click (any language). Points pick anything else."}),
                "threshold": ("FLOAT", {"default": 0.30, "min": 0.05, "max": 0.95, "step": 0.05, "tooltip": "Super SAM confidence for the clickable objects."}),
                "color_mode": (["per_person", *mfm_render.COLOR_MODES], {"default": "per_person", "tooltip": "The look of the meshes (it overrides the Mesh Options color_mode). gnm_studio: all faces in studio blue for Face Motion V3 512. per_person: the look of the multi-person training guides, each person in its own soft palette (blue, red, green, gold) under a soft key light."}),
                "person_colors": ("BOOLEAN", {"default": True, "tooltip": "Tint silky_blue or flat_gray by person. gnm_studio always renders every face in the same studio blue. Choose per_person for blue and red."}),
                **req,
                "selection": ("STRING", {"default": "{}", "multiline": False}),
            },
            "optional": {
                "unload_model": ("BOOLEAN", {"default": True, "tooltip": "SAM 3.1 / Super SAM only (finding and tracking the people). Free the picker's model from VRAM after a normal run (Load frames and Track keep it, for clicking). Tracks are cached (also on disk), so running the workflow again does not segment again."}),
                "super_sam_pipe": ("SUPER_SAM_PIPE", {"tooltip": "Optional: a Super SAM loaded elsewhere in the workflow (shares it, sam_model is ignored)."}),
                **opt,
                "mesh_background": (["black", "white", "gray"], {"default": "black", "tooltip": "Background of mesh_only. Keep black for Face Motion V3 512. The overlay and merged tracks keep their own backgrounds."}),
                "identity_marker": (["off", "edge", "numbering"], {"tooltip": "Experimental mesh_only markers by Picker slot. Edge uses yellow for 1 and red for 2. Numbering draws 1 or 2 high on the head. Off keeps the V3 512 training look."}),
                "landmarks_2d": (["off", "google_wireframe_green", "wireframe_confidence_turbo", "data_only"], {"tooltip": "Export 729 points and weights per visible face and frame in working-resolution pixels. Green and TURBO also render all tracked faces on black. Off skips both outputs."}),
                "max_people": ("INT", {"default": 1, "min": 1, "max": MAX_PEOPLE, "tooltip": "Maximum people to segment and mesh (1 or 2). Wire MFM Reference Pictures' count here so 1-person runs never auto-detect a background face; when nobody is picked, finds up to this many faces on the first frame."}),
                "body_mode": (["head_only", "gnm_body", "mhr_merge"], {"default": "head_only", "tooltip": "head_only: GNM Head only (unless mhr_pose_data is connected). gnm_body: 100% unified GNM v4 Body + Face fitted in PyTorch (auto-runs SAM 3D Body if mhr_pose_data is not connected; zero neck seam). mhr_merge: legacy MHR body + GNM head cut merge."}),
                "hands_mode": (["full", "auto", "relaxed_down"], {"default": "full", "tooltip": "GNM Body hand/arm handling. full (default): tracks both arms and hands with anatomical finger limits and 2-stage palm/finger alignment. auto: relaxes arms straight down when elbows/hands are off-screen or hugging the bottom border (prevents phantom hands in bust/podcast close-ups). relaxed_down: always keeps arms relaxed straight down at sides for clean head+shoulders+chest close-ups."}),
                "landmark_model": (["edge_xxs", "vit_large"], {"default": "edge_xxs", "tooltip": "GLR 729-landmark model. edge_xxs (~33 MB, default): fast. vit_large (~1.6 GB, auto-downloaded on first use): Google's high-accuracy model, much stronger on the 66 intraoral tongue landmarks, wide mouths, eyelids, and profiles."}),
                "gmr_expression_init": ("BOOLEAN", {"default": False, "tooltip": "OFF (default): fast 3-keyframe GMR identity warm start. ON: runs Google's GMR ViT-Large per frame to initialize all 383 expression dims (including the 32 tongue-out coefficients) and eye gaze before fitting — unlocks sticking tongue out and extreme mouth shapes past lip/teeth collision barriers (slower on CPU)."}),
                "backend": (["pytorch", "jax"], {"default": "pytorch", "tooltip": "pytorch (default): runs 100% natively in ComfyUI's PyTorch + ai-edge-litert (no separate venv). jax: legacy separate ~/.venvs/gnm_v4 subprocess worker."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    def pick(self, images, fps, sam_model, prompt, threshold, color_mode="per_person", person_colors=True, selection="{}",
             unload_model=True, super_sam_pipe=None, mesh_background="black", identity_marker="off", landmarks_2d="off",
             max_people=1, body_mode="head_only", hands_mode="full", landmark_model="edge_xxs", gmr_expression_init=False,
             backend="pytorch", unique_id=None, **kw):
        status = _Status(unique_id)
        state = parse_state(selection)
        T = int(images.shape[0])
        status("loading the frames", 0.0)
        ext = {"kind": "supersam", "pipe": super_sam_pipe} if super_sam_pipe is not None else None
        model = "super_sam_pipe" if ext is not None else sam_model
        sid, sess = session_for(images, model, ext, str(prompt).strip() or "person", float(threshold))
        limit = max(1, min(MAX_PEOPLE, int(max_people)))
        people = [k for k in range(1, limit + 1) if picks_of(state, k)]
        lines, tracks = [], {}
        with sess["lock"]:
            thumbs = strip_files(sess)
            if state["run"] != "load" and people:
                for n, k in enumerate(people):
                    def sub(text, p, n=n):
                        status(text, 0.05 + 0.3 * (n + (p or 0)) / len(people))
                    tracks[k] = apply_person(sess, state, k, T, sub)
            else:
                tracks = {k: tr for k in people if (tr := shown_track(sess, state, k)) is not None}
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
                lines.append(f"nobody picked: the faces of the first frame (up to {limit}), left to right")
            status("fitting the meshes (GNM)", 0.35)
            # The picker owns the look, including when Mesh Options supplies a different mode.
            kw["render_options"] = {**(kw.get("render_options") or {}),
                                    "color_mode": color_mode, "mesh_background": mesh_background,
                                    "identity_marker": identity_marker,
                                    "marker_slots": tuple(k for k in people if k in tracks)}
            mo, ov, ppl, n = MFM_GNMExtractMultiPerson().extract(
                images, fps, len(masks) if masks else limit, person_masks=masks or None,
                person_colors=color_mode == "per_person", person_hues=bool(person_colors) and color_mode in ("silky_blue", "flat_gray"),
                body_mode=body_mode, hands_mode=hands_mode, landmark_model=landmark_model,
                gmr_expression_init=bool(gmr_expression_init), backend=str(backend),
                progress=_StatusProgress(status).sub(0.35, 0.97), **kw)
            # A picker canvas is local to mesh_only, not part of the track data.
            if ppl.get("render_options"):
                ppl["render_options"].pop("mesh_background", None)
                ppl["identity_marker"] = ppl["render_options"].pop("identity_marker", "off")
                ppl["marker_slots"] = ppl["render_options"].pop("marker_slots", ()) or tuple(range(1, n + 1))
            lines.append(f"{n} mesh(es)")
            if unload_model:
                unload()
        else:
            lines.append("frames loaded" if state["run"] == "load" else "people tracked (run the workflow for the meshes)")
        lm_image, lm_json = _picker_landmarks(ppl, landmarks_2d, fps)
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
                "result": (mo if mo is not None else empty, ov if ov is not None else empty, ppl, n, m1, m2, "\n".join(lines), float(fps), lm_image, lm_json)}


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

    @routes.post("/mfm/meshpick/add")
    async def add(request):
        """The open frame again after an entry was added or edited ({sid, frame, state, entry: id}): the state already
        holds the entry; an error if it found nothing."""
        def work(sess, f, b):
            st = parse_state(json.dumps(b.get("state") or {}))
            eid = str(b.get("entry") or "")
            e = added_on(st, f).get(eid)
            if e is None:
                return {"error": "Nothing to add: place a keep point, type a text or paint first."}
            view = frame_view(sess, f, st)
            if not e.get("target") and not any(o.get("entry") == eid for o in view["objects"]):
                return {"error": f"Nothing found for “{e['text']}”: try other words or a lower threshold." if "text" in e
                        else "The painted area is empty." if "strokes" in e else "The points gave an empty mask: try other points."}
            return view
        return await _run(request, work)


NODE_CLASS_MAPPINGS = {"MFM_MeshPicker": MFM_MeshPicker}
NODE_DISPLAY_NAME_MAPPINGS = {"MFM_MeshPicker": "MFM Mesh Picker (Super SAM, 2 people)"}
