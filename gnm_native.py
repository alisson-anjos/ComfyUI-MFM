"""Native in-process GNM v4 runner for ComfyUI-MFM (PyTorch + ai-edge-litert).

Replaces the separate `~/.venvs/gnm_v4` JAX subprocess worker. Exposes the
same `run(cmd_args, keep_models_loaded, progress)`, `stop()`, `alive()` API as
`GNMWorker` and writes the exact same `.npz` / `.npy` artifacts.
"""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import gc
import json
import logging
import os
from pathlib import Path
import threading
import time

import cv2
import numpy as np
import torch

from . import gnm_face_torch as gft
from . import gnm_predictors as gp

log = logging.getLogger("ComfyUI-MFM")

PERSON_COLORS = ("blue", "red", "green", "gold")
_SKULL_GROUPS = (
    "forehead_region",
    "left_temple_region",
    "right_temple_region",
    "nose_region",
    "ears",
    "left_orbital_region",
    "right_orbital_region",
    "middle_brow_region",
)


def _num_threads() -> int:
    return max(1, os.cpu_count() or 4)


def _comfy_mm():
    try:
        import comfy.model_management as mm

        return mm
    except Exception:
        return None


def _check_interrupted() -> None:
    mm = _comfy_mm()
    if mm is not None:
        mm.throw_exception_if_processing_interrupted()


def _select_device(cpu_only: bool = False) -> torch.device:
    if cpu_only:
        return torch.device("cpu")
    mm = _comfy_mm()
    if mm is not None:
        try:
            dev = mm.get_torch_device()
            if dev.type in ("cuda", "cpu"):
                return dev
        except Exception:
            pass
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------
# Shared geometry / identity / multi-person helpers (parity with gnm_worker)
# --------------------------------------------------------------------------

def _render_identity(identity: np.ndarray, mode: str, std: float, seed: int, donor_npz: str = "") -> np.ndarray:
    if mode in ("clean_prior", "prior_swapped_mesh"):
        rng = np.random.default_rng(seed)
        return rng.normal(0.0, std, size=identity.shape).astype(np.float32)
    if mode == "donor_npz" and donor_npz and os.path.exists(donor_npz):
        return np.load(donor_npz)["identity"].astype(np.float32)
    return identity


def _kabsch(a: np.ndarray, b: np.ndarray):
    ca, cb = a.mean(0), b.mean(0)
    h = (a - ca).T @ (b - cb)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return r, ca, cb


def _group_mask(head: gft.GNMHeadTorch, names) -> np.ndarray:
    m = np.zeros(head.num_vertices, dtype=bool)
    avail = set(head.vertex_group_names)
    for n in names:
        if n in avail:
            m |= head.vertex_group_mask(n)
    return m


def _size_match(head: gft.GNMHeadTorch, identity: np.ndarray, render_id: np.ndarray):
    zero_e = np.zeros((1, head.expression_dim), np.float32)
    zero_r = np.zeros((1, head.num_joints, 3), np.float32)
    zero_t = np.zeros((1, 3), np.float32)
    eye = np.eye(4, dtype=np.float32)
    n_o = head.posed_vertices_cam(identity, zero_e, zero_r, zero_t, eye)[0].astype(np.float64)
    n_p = head.posed_vertices_cam(render_id, zero_e, zero_r, zero_t, eye)[0].astype(np.float64)
    face = _group_mask(head, ("hockey_mask",))
    if not face.any():
        face = np.ones(n_o.shape[0], dtype=bool)
    lo_o, hi_o = n_o[face].min(0), n_o[face].max(0)
    lo_p, hi_p = n_p[face].min(0), n_p[face].max(0)
    S = (hi_o - lo_o) / np.maximum(hi_p - lo_p, 1e-6)
    c = (lo_p + hi_p) / 2
    d = (lo_o + hi_o) / 2 - c
    return S, c, d, n_p


def _render_vertices(
    head: gft.GNMHeadTorch,
    identity: np.ndarray,
    mode: str,
    std: float,
    seed: int,
    donor_npz: str,
    expression: np.ndarray,
    rotations: np.ndarray,
    translation: np.ndarray,
    extrinsics: np.ndarray,
    identity_edit: np.ndarray | None = None,
) -> np.ndarray:
    render_id = _render_identity(identity, mode, std, seed, donor_npz)
    if identity_edit is not None:
        render_id = (render_id + identity_edit).astype(np.float32)
        if mode not in ("clean_prior", "prior_swapped_mesh"):
            identity = render_id
    verts = head.posed_vertices_cam(render_id, expression, rotations, translation, extrinsics)
    if mode not in ("clean_prior", "prior_swapped_mesh"):
        return verts
    fitted = head.posed_vertices_cam(identity, expression, rotations, translation, extrinsics)
    _, _, _, n_p = _size_match(head, identity, render_id)
    face = _group_mask(head, ("hockey_mask",))
    rigid = _group_mask(head, _SKULL_GROUPS)
    if not face.any():
        face = np.ones(n_p.shape[0], dtype=bool)
    if not rigid.any():
        rigid = np.ones(n_p.shape[0], dtype=bool)
    out = np.empty_like(verts)
    for t in range(verts.shape[0]):
        p = verts[t].astype(np.float64)
        r, ca, cb = _kabsch(n_p[rigid], p[rigid])
        lp = (p - cb) @ r + ca
        lo = (fitted[t, face].astype(np.float64) - cb) @ r + ca
        lo_p, hi_p = lp[face].min(0), lp[face].max(0)
        lo_o, hi_o = lo.min(0), lo.max(0)
        S = (hi_o - lo_o) / np.maximum(hi_p - lo_p, 1e-6)
        c = (lo_p + hi_p) / 2
        d = (lo_o + hi_o) / 2 - c
        out[t] = p + (((lp - c) * (S - 1.0) + d) @ r.T)
    return out.astype(np.float32)


def _face_track(lm: np.ndarray, wts: np.ndarray, sigma: float = 1.5):
    w = np.clip(wts.astype(np.float64), 0.0, None) + 1e-6
    c = (lm * w[..., None]).sum(1) / w.sum(1, keepdims=True)
    s = np.sqrt((((lm - c[:, None]) ** 2).sum(-1) * w).sum(1) / w.sum(1))
    if lm.shape[0] > 2 and sigma > 0:
        x = np.arange(-3, 4)
        g = np.exp(-0.5 * (x / sigma) ** 2)
        g /= g.sum()
        pad = lambda a: np.pad(a, [(3, 3)] + [(0, 0)] * (a.ndim - 1), mode="edge")
        c = np.stack([np.convolve(pad(c[:, i]), g, mode="valid") for i in range(2)], 1)
        s = np.convolve(pad(s), g, mode="valid")
    return c, s


def _centre(b: gp.BoundingBox):
    return 0.5 * (b.left + b.right), 0.5 * (b.top + b.bottom)


def _discover_people(frame: np.ndarray, lm: gp.LandmarkModel, max_people: int, min_conf: float = 0.90) -> list[gp.BoundingBox]:
    H, W = frame.shape[:2]
    det = gp.IterativeDetector(model=lm, max_prediction_steps=3)
    probe = frame.copy()
    fill = tuple(int(c) for c in probe.mean(axis=(0, 1)))
    found: list[gp.BoundingBox] = []
    for _ in range(max_people):
        boxes = det.predict_from_image(probe)
        if not boxes:
            break
        b = boxes[0]
        if b.confidence < min_conf or b.width < 28 or b.height < 28:
            break
        cx, cy = _centre(b)
        if any(((cx - _centre(f)[0]) ** 2 + (cy - _centre(f)[1]) ** 2) ** 0.5 < 0.85 * max(b.width, f.width, b.height, f.height) for f in found):
            break
        found.append(b)
        hw, hh = 1.15 * b.width, 1.25 * b.height
        probe[max(0, int(cy - hh)) : min(H, int(cy + hh)), max(0, int(cx - hw)) : min(W, int(cx + hw))] = fill
    found.sort(key=lambda b: 0.5 * (b.left + b.right))
    return found


def _shot_starts(frames: np.ndarray, num_real: int, threshold: float = 0.5) -> list[int]:
    step = max(1, min(frames.shape[1], frames.shape[2]) // 48)
    hists = []
    for f in frames[:num_real]:
        q = (f[::step, ::step] // 64).reshape(-1, 3).astype(np.int32)
        h = np.bincount(q[:, 0] * 16 + q[:, 1] * 4 + q[:, 2], minlength=64).astype(np.float32)
        hists.append(h / max(h.sum(), 1.0))
    dist = lambda a, b: 0.5 * float(np.abs(hists[a] - hists[b]).sum())
    starts, i = [], 1
    while i < len(hists):
        if dist(i, i - 1) > threshold:
            back = next((j for j in range(i + 1, min(len(hists), i + 9)) if dist(j, i - 1) < 0.6 * threshold), None)
            if back is not None:
                i = back + 1
                continue
            if not starts or i - starts[-1] >= 8:
                starts.append(i)
        i += 1
    return starts


def _appearance(frame: np.ndarray, box: gp.BoundingBox) -> np.ndarray:
    H, W = frame.shape[:2]
    cx, cy = _centre(box)
    hw, hh = 0.3 * box.width, 0.3 * box.height
    crop = frame[max(0, int(cy - hh)) : min(H, int(cy + hh)), max(0, int(cx - hw)) : min(W, int(cx + hw))]
    if crop.size == 0:
        return np.full(64, 1 / 64, np.float32)
    q = (crop // 64).reshape(-1, 3).astype(np.int32)
    h = np.bincount(q[:, 0] * 16 + q[:, 1] * 4 + q[:, 2], minlength=64).astype(np.float32)
    return h / max(h.sum(), 1.0)


def _mask_cover(mask: np.ndarray | None, box: gp.BoundingBox) -> float:
    if mask is None:
        return 1.0
    H, W = mask.shape
    x0, x1 = max(0, int(box.left)), min(W, int(box.right) + 1)
    y0, y1 = max(0, int(box.top)), min(H, int(box.bottom) + 1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return float(mask[y0:y1, x0:x1].mean())


def _find_seeds(frames: np.ndarray, lm: gp.LandmarkModel, max_people: int, num_real: int, masks: np.ndarray | None):
    if masks is None:
        for fi in range(0, num_real, 2):
            found = _discover_people(frames[fi], lm, max_people)
            if found:
                return [(fi, b) for b in found]
        return []
    seeds = []
    for p in range(masks.shape[0]):
        seed = None
        for fi in range(0, num_real, 2):
            if masks[p, fi].mean() < 0.0005:
                continue
            cands = [b for b in _discover_people(frames[fi], lm, 4, min_conf=0.80) if _mask_cover(masks[p, fi], b) >= 0.25]
            if cands:
                seed = (fi, max(cands, key=lambda b: _mask_cover(masks[p, fi], b)))
                break
        if seed is None:
            raise ValueError(f"MFM: no face found inside person_{p + 1}_mask.")
        seeds.append(seed)
    return seeds


def _track_people(
    frames: np.ndarray,
    seeds: list,
    lm: gp.LandmarkModel,
    num_real: int,
    on_progress=None,
    masks: np.ndarray | None = None,
    shot_starts=(),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (xyxy (P, T, 4), conf (P, T), present (P, T))."""
    T, H, W = frames.shape[:3]
    P = len(seeds)
    img_rect = gp.Rectangle.from_image(frames[0])
    fill = np.array(frames[0].mean(axis=(0, 1)), dtype=np.uint8)
    xyxy = np.full((P, T, 4), np.nan, np.float32)
    conf = np.zeros((P, T), np.float32)
    present = np.zeros((P, T), bool)
    cur: list[gp.BoundingBox | None] = [None] * P
    last: list[gp.BoundingBox] = [b for _, b in seeds]
    sig = [_appearance(frames[f], b) for f, b in seeds]
    starts = set(shot_starts)

    for fi in range(T):
        if fi >= num_real:
            for p in range(P):
                xyxy[p, fi] = last[p].xyxy
                conf[p, fi] = conf[p, num_real - 1]
                present[p, fi] = present[p, num_real - 1]
            continue
        if fi % 8 == 0:
            _check_interrupted()
        frame = frames[fi]
        if fi in starts:
            cur = [None] * P
        for p in range(P):
            if seeds[p][0] == fi:
                cur[p] = seeds[p][1]
        nxt: list[gp.BoundingBox | None] = [None] * P
        for p in range(P):
            if cur[p] is None:
                continue
            mk = None if masks is None else masks[p, fi]
            if mk is not None and mk.mean() < 0.0005:
                continue
            work = frame
            others = [q for q in range(P) if q != p and cur[q] is not None]
            if others:
                work = frame.copy()
                for q in others:
                    qx, qy = _centre(cur[q])
                    hw, hh = 0.42 * cur[q].width, 0.46 * cur[q].height
                    work[max(0, int(qy - hh)) : min(H, int(qy + hh)), max(0, int(qx - hw)) : min(W, int(qx + hw))] = fill
            pred = lm.predict_from_rois([work], [lm.roi_from_box(cur[p])], refinement_steps=1)
            assert pred.normalized_sigmas is not None
            nb = gp.extract_tight_box(
                image_coordinates=pred.image_coordinates[0],
                normalized_sigmas=pred.normalized_sigmas[0],
                image_rectangle=img_rect,
                crop_to_image=lm.crop_to_image,
            )
            if nb is None or nb.confidence < 0.40 or _mask_cover(mk, nb) < 0.25:
                continue
            (x0, y0), (x1, y1) = _centre(cur[p]), _centre(nb)
            jump = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
            collides = any(
                ((x1 - _centre(cur[q])[0]) ** 2 + (y1 - _centre(cur[q])[1]) ** 2) ** 0.5
                < 0.55 * max(cur[p].width, cur[q].width)
                for q in others
            )
            if not collides and jump < 0.50 * max(cur[p].width, cur[p].height, 40.0):
                nxt[p] = nb

        lost = [p for p in range(P) if nxt[p] is None and seeds[p][0] <= fi]
        if lost:
            taken = [nxt[q] for q in range(P) if nxt[q] is not None]
            cands = [
                b for b in _discover_people(frame, lm, P + 2, min_conf=0.90)
                if all(((_centre(b)[0] - _centre(t)[0]) ** 2 + (_centre(b)[1] - _centre(t)[1]) ** 2) ** 0.5 > 0.55 * max(b.width, t.width) for t in taken)
            ]
            pairs = []
            for p in lost:
                mk = None if masks is None else masks[p, fi]
                for ci, b in enumerate(cands):
                    if mk is not None:
                        score = _mask_cover(mk, b)
                        if score < 0.25:
                            continue
                    elif P == 1:
                        score = b.width * b.height
                    else:
                        score = float(np.sqrt(sig[p] * _appearance(frame, b)).sum())
                        if score < 0.5:
                            continue
                    pairs.append((score, p, ci))
            used_p, used_c = set(), set()
            for _, p, ci in sorted(pairs, reverse=True):
                if p in used_p or ci in used_c:
                    continue
                nxt[p] = cands[ci]
                used_p.add(p)
                used_c.add(ci)

        for p in range(P):
            if nxt[p] is not None:
                last[p] = nxt[p]
                present[p, fi] = True
                xyxy[p, fi] = nxt[p].xyxy
                conf[p, fi] = float(nxt[p].confidence)
                if masks is None and P > 1:
                    sig[p] = 0.95 * sig[p] + 0.05 * _appearance(frame, nxt[p])
            else:
                xyxy[p, fi] = last[p].xyxy
                conf[p, fi] = 0.0
        cur = nxt
        if on_progress and fi % 8 == 0:
            on_progress(fi / max(1, num_real))
    return xyxy, conf, present


def _runs(flags: np.ndarray, value: bool, lo: int, hi: int):
    out, i = [], lo
    while i < hi:
        if flags[i] == value:
            j = i
            while j < hi and flags[j] == value:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def _clean_presence(seen: np.ndarray, shot_starts, num_real: int, min_run: int = 6, max_gap: int = 4, conf: np.ndarray | None = None, min_median_conf: float = 0.85):
    evidence = seen.copy()
    drawn = seen.copy()
    bounds = [0, *sorted(s for s in shot_starts if 0 < s < num_real), num_real]
    for p in range(seen.shape[0]):
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            for a, b in _runs(evidence[p], True, lo, hi):
                weak = conf is not None and float(np.median(conf[p, a:b])) < min_median_conf
                if b - a < min_run or weak:
                    evidence[p, a:b] = False
            drawn[p, lo:hi] = evidence[p, lo:hi]
            for a, b in _runs(drawn[p], False, lo, hi):
                if a > lo and b < hi and b - a <= max_gap:
                    drawn[p, a:b] = True
    return evidence, drawn


def _gmr_rois_from_landmarks(gmr: gp.GMRModel, lm_pts: np.ndarray, lm_w: np.ndarray, lm_mask: np.ndarray, W: int, H: int):
    indices: list[int] = []
    rois: list[gp.ROI] = []
    for f in range(lm_pts.shape[0]):
        pts = lm_pts[f]
        w = lm_w[f]
        m = lm_mask[f]
        in_f = (
            m & np.all(np.isfinite(pts), axis=-1) & np.isfinite(w) & (w > 0.0)
            & (pts[:, 0] >= 0.0) & (pts[:, 0] < float(W))
            & (pts[:, 1] >= 0.0) & (pts[:, 1] < float(H))
        )
        if not np.any(in_f):
            continue
        if gp.Rectangle.from_points(pts[in_f]).is_empty:
            continue
        roi = gmr.roi_from_points(pts, weights=w, mask=in_f)
        if not roi.source_rectangle.is_empty:
            indices.append(f)
            rois.append(roi)
    return indices, rois


def _warmstart_gmr(
    gmr: gp.GMRModel,
    frames: np.ndarray,
    lm_pts: np.ndarray,
    lm_w: np.ndarray,
    lm_mask: np.ndarray,
    W: int,
    H: int,
    full_expr: bool,
    expr_dim: int,
    num_joints: int,
    n_keys: int = 3,
    batch_size: int = 32,
    on_progress=None,
):
    T = frames.shape[0]
    active_idx, active_rois = _gmr_rois_from_landmarks(gmr, lm_pts, lm_w, lm_mask, W, H)
    init_id = np.zeros((253,), dtype=np.float32)
    init_expr = np.zeros((T, expr_dim), dtype=np.float32)
    init_rot = np.zeros((T, num_joints, 3), dtype=np.float32)
    if not active_rois:
        return init_id, init_expr, init_rot

    K = np.array([[float(max(W, H)), 0.0, W / 2.0], [0.0, float(max(W, H)), H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    if not full_expr:
        pick = sorted(set(np.linspace(0, len(active_rois) - 1, min(n_keys, len(active_rois)), dtype=int).tolist()))
        sel_idx = [active_idx[i] for i in pick]
        sel_rois = [active_rois[i] for i in pick]
        sel_imgs = [frames[f] for f in sel_idx]
        sel_k = gp.crop_intrinsics(np.broadcast_to(K, (len(sel_idx), 3, 3)), sel_rois)
        pred = gmr.predict_from_rois(sel_imgs, sel_rois, camera_to_image=sel_k)
        pid = pred.identity.astype(np.float32)
        rms = np.sqrt(np.mean(pid ** 2, axis=-1, keepdims=True))
        pid = pid * np.minimum(1.0, 1.5 / np.maximum(rms, 1e-8))
        return pid.mean(axis=0).astype(np.float32), init_expr, init_rot

    ids_c, expr_c, rot_c = [], [], []
    total = len(active_rois)
    for s in range(0, total, batch_size):
        _check_interrupted()
        e = min(total, s + batch_size)
        c_idx = active_idx[s:e]
        c_rois = active_rois[s:e]
        c_imgs = [frames[f] for f in c_idx]
        c_k = gp.crop_intrinsics(np.broadcast_to(K, (len(c_idx), 3, 3)), c_rois)
        pred = gmr.predict_from_rois(c_imgs, c_rois, camera_to_image=c_k)
        ids_c.append(pred.identity.astype(np.float32))
        expr_c.append(pred.expression.astype(np.float32))
        rot_c.append(pred.rotations.astype(np.float32))
        if on_progress:
            on_progress(e / max(1, total))

    pid = np.concatenate(ids_c, axis=0)
    pexpr = np.concatenate(expr_c, axis=0)
    prot = np.concatenate(rot_c, axis=0)
    rms = np.sqrt(np.mean(pid ** 2, axis=-1, keepdims=True))
    pid = pid * np.minimum(1.0, 1.5 / np.maximum(rms, 1e-8))
    init_id = pid.mean(axis=0).astype(np.float32)
    for i, f in enumerate(active_idx):
        init_expr[f] = pexpr[i]
        if num_joints > 2:
            init_rot[f, 2:, :] = prot[i, 2:, :]
    return init_id, init_expr, init_rot


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("extract")
    pe.add_argument("--frames_npy", required=True)
    pe.add_argument("--out_npz", required=True)
    pe.add_argument("--out_verts", required=True)
    pe.add_argument("--fps", type=float, default=24.0)
    pe.add_argument("--render_mode", default="mesh_only")
    pe.add_argument("--prior_std", type=float, default=0.80)
    pe.add_argument("--prior_seed", type=int, default=42)
    pe.add_argument("--cal_steps", type=int, default=150)
    pe.add_argument("--temp_steps", type=int, default=200)
    pe.add_argument("--max_width", type=int, default=768)
    pe.add_argument("--fast_landmarks", action="store_true")
    pe.add_argument("--expr_freedom", type=float, default=1.0)
    pe.add_argument("--smoothing", type=float, default=1.0)
    pe.add_argument("--identity_rigidity", type=float, default=1.0)
    pe.add_argument("--track_refinement", type=int, default=2)
    pe.add_argument("--temporal_chunk", type=int, default=0)
    pe.add_argument("--landmark_model", default="edge_xxs", choices=["edge_xxs", "vit_large"])
    pe.add_argument("--gmr_expression_init", action="store_true")

    px = sub.add_parser("extract_multi")
    px.add_argument("--frames_npy", required=True)
    px.add_argument("--out_dir", required=True)
    px.add_argument("--fps", type=float, default=24.0)
    px.add_argument("--max_people", type=int, default=2)
    px.add_argument("--cal_steps", type=int, default=150)
    px.add_argument("--temp_steps", type=int, default=200)
    px.add_argument("--fast_landmarks", action="store_true")
    px.add_argument("--expr_freedom", type=float, default=1.0)
    px.add_argument("--smoothing", type=float, default=1.0)
    px.add_argument("--identity_rigidity", type=float, default=1.0)
    px.add_argument("--masks_npy", default="")
    px.add_argument("--shot_cuts", action="store_true")
    px.add_argument("--landmark_model", default="edge_xxs", choices=["edge_xxs", "vit_large"])
    px.add_argument("--gmr_expression_init", action="store_true")

    pr = sub.add_parser("rerender")
    pr.add_argument("--in_npz", required=True)
    pr.add_argument("--out_verts", required=True)
    pr.add_argument("--identity_mode", default="clean_prior")
    pr.add_argument("--prior_std", type=float, default=0.80)
    pr.add_argument("--prior_seed", type=int, default=42)
    pr.add_argument("--donor_npz", default="")
    pr.add_argument("--expression_scale", type=float, default=1.0)
    pr.add_argument("--expr_delta_npy", default="")

    pp = sub.add_parser("editor_prep")
    pp.add_argument("--in_npz", required=True)
    pp.add_argument("--out_neutral", required=True)
    pp.add_argument("--identity_mode", default="original")
    pp.add_argument("--prior_std", type=float, default=0.80)
    pp.add_argument("--prior_seed", type=int, default=42)
    pp.add_argument("--donor_npz", default="")

    pl = sub.add_parser("landmarks")
    pl.add_argument("--in_npz", required=True)
    pl.add_argument("--bg_npy", default="")
    pl.add_argument("--out_npy", required=True)
    pl.add_argument("--style", default="wireframe_confidence_turbo")
    pl.add_argument("--circle_radius", type=float, default=1.8)
    pl.add_argument("--line_thickness", type=float, default=1.0)

    pt = sub.add_parser("retarget")
    pt.add_argument("--ref_npz", required=True)
    pt.add_argument("--drive_npz", required=True)
    pt.add_argument("--out_verts", required=True)
    pt.add_argument("--ref_frame", type=int, default=0)
    pt.add_argument("--expression", default="blend", choices=["blend", "relative", "absolute", "reference"])
    pt.add_argument("--expression_scale", type=float, default=1.0)
    pt.add_argument("--eyes", default="blend", choices=["blend", "relative", "absolute", "reference"])
    pt.add_argument("--head_motion", default="relative", choices=["absolute", "relative", "off"])
    pt.add_argument("--blend_frames", type=int, default=12)
    pt.add_argument("--translation_scale", type=float, default=1.0)
    pt.add_argument("--identity_mode", default="original")
    pt.add_argument("--prior_std", type=float, default=0.80)
    pt.add_argument("--prior_seed", type=int, default=42)
    pt.add_argument("--donor_npz", default="")
    return p


# --------------------------------------------------------------------------
# NativeGNMRunner
# --------------------------------------------------------------------------

class NativeGNMRunner:
    """In-process PyTorch + LiteRT runner matching GNMWorker's interface."""

    def __init__(self, cache_root_fn):
        self._cache_root_fn = cache_root_fn
        self._lock = threading.Lock()
        self._models: dict = {}
        self.cpu_only = False
        self.backend = "native-torch"

    def alive(self) -> bool:
        return bool(self._models)

    def stop(self) -> None:
        with self._lock:
            self._clear_models()

    def _clear_models(self) -> None:
        for k, v in list(self._models.items()):
            if k == "lm_models":
                for m in v:
                    try:
                        m.close()
                    except Exception:
                        pass
            elif k in ("gmr_model", "lm_vit_large"):
                try:
                    v.close()
                except Exception:
                    pass
        self._models.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _ensure_head(self, device: torch.device) -> tuple[gft.GNMHeadTorch, gft.FaceLossTorch]:
        root = self._cache_root_fn()
        cur = self._models.get("head")
        if cur is not None and cur.device_obj == device:
            return cur, self._models["losses"]
        head_npz = gp.ensure_gnm_head(root)
        with torch.inference_mode(False):
            head = gft.GNMHeadTorch(head_npz, device=device)
            head.write_topology(root)
            losses = gft.FaceLossTorch(head, include_anatomical=True)
        self._models["head"] = head
        self._models["losses"] = losses
        return head, losses

    def _ensure_predictors(self, landmark_preset: str = "edge_xxs"):
        root = self._cache_root_fn()
        if "lm_models" not in self._models:
            n_inst = max(1, min(8, _num_threads() // 4))
            per = max(1, _num_threads() // n_inst)
            lms = [gp.LandmarkModel.from_cache("edge_xxs", cache_root=root, num_threads=per) for _ in range(n_inst)]
            self._models["lm_models"] = lms
            conn_file = root / "connectivity_729.npy"
            if not conn_file.exists() and lms[0].connectivity is not None:
                np.save(conn_file, lms[0].connectivity)
        if "gmr_model" not in self._models:
            self._models["gmr_model"] = gp.GMRModel.from_cache(
                cache_root=root,
                signature="inference_with_camera_to_image",
                num_threads=min(16, _num_threads()),
            )
        if landmark_preset == "vit_large" and "lm_vit_large" not in self._models:
            self._models["lm_vit_large"] = gp.LandmarkModel.from_cache(
                "vit_large", cache_root=root, num_threads=min(16, _num_threads())
            )
        return self._models

    def _dense_model(self, pool: futures.ThreadPoolExecutor, preset: str):
        if preset == "vit_large" and "lm_vit_large" in self._models:
            return self._models["lm_vit_large"]
        return gp.ParallelLandmarkModel(self._models["lm_models"], pool)

    def _connectivity(self) -> np.ndarray | None:
        root = self._cache_root_fn()
        conn_file = root / "connectivity_729.npy"
        if conn_file.exists():
            return np.load(conn_file)
        meta = gp.load_landmark_metadata("edge_xxs", root)
        tasks = meta["signatures"][0]["tasks"]
        lm = next((t["landmarks"] for t in tasks if "landmarks" in t), {})
        conn_raw = lm.get("connectivity", [])
        if not conn_raw:
            return None
        conn = np.asarray([[c["first"], c["second"]] for c in conn_raw], dtype=np.int32)
        np.save(conn_file, conn)
        return conn

    def run(self, cmd_args: list[str], keep_models_loaded: bool, progress=None) -> None:
        parsed = _build_parser().parse_args(cmd_args)
        with self._lock:
            dev = _select_device(self.cpu_only)
            self.backend = f"native-{dev.type}"
            try:
                try:
                    self._dispatch(parsed, dev, progress)
                except torch.OutOfMemoryError:
                    if self.cpu_only or dev.type == "cpu":
                        raise
                    log.warning("[MFM] CUDA out of memory in native GNM fitter; retrying on CPU.")
                    self._clear_models()
                    self.cpu_only = True
                    try:
                        self._dispatch(parsed, torch.device("cpu"), progress)
                    finally:
                        self.cpu_only = False
                        self._clear_models()
            finally:
                if not keep_models_loaded:
                    self._clear_models()

    def _dispatch(self, args, dev: torch.device, progress) -> None:
        fn = {
            "extract": self._cmd_extract,
            "extract_multi": self._cmd_extract_multi,
            "rerender": self._cmd_rerender,
            "retarget": self._cmd_retarget,
            "editor_prep": self._cmd_editor_prep,
            "landmarks": self._cmd_landmarks,
        }[args.cmd]
        fn(args, dev, progress)

    def _fit_and_save(
        self,
        head: gft.GNMHeadTorch,
        losses: gft.FaceLossTorch,
        gmr: gp.GMRModel,
        frames_work: np.ndarray,
        lm_pts: np.ndarray,
        lm_w: np.ndarray,
        lm_mask: np.ndarray,
        lm_indices: np.ndarray,
        boxes_xyxy: np.ndarray,
        args,
        W_s: int,
        H_s: int,
        fps: float,
        out_npz: Path | str,
        times: dict,
        span=(0.40, 0.90),
        progress=None,
        extra: dict | None = None,
    ) -> dict:
        a, b = span
        t = time.time()
        use_gmr_expr = bool(getattr(args, "gmr_expression_init", False))
        gmr_end = a + (0.12 if use_gmr_expr else 0.05) * (b - a)
        init_id, init_expr, init_rot = _warmstart_gmr(
            gmr, frames_work, lm_pts, lm_w, lm_mask, W_s, H_s,
            full_expr=use_gmr_expr, expr_dim=head.expression_dim, num_joints=head.num_joints,
            on_progress=(lambda f: progress(a + (gmr_end - a) * f)) if progress else None,
        )
        times["gmr"] = times.get("gmr", 0.0) + time.time() - t

        t = time.time()
        K_init = np.array([[float(max(W_s, H_s)), 0.0, W_s / 2.0], [0.0, float(max(W_s, H_s)), H_s / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        init_rot, init_trans = gft.solve_pnp_sequence(
            head, init_id, init_expr, init_rot, lm_pts, lm_w, lm_indices, (W_s, H_s), K_init
        )
        times["pnp"] = times.get("pnp", 0.0) + time.time() - t

        t = time.time()
        f0 = a + (0.18 if use_gmr_expr else 0.12) * (b - a)
        fit_res = gft.fit_face_sequence(
            head, losses,
            landmarks_2d=lm_pts, landmarks_weights=lm_w, landmark_indices=lm_indices,
            image_size=(W_s, H_s),
            init_identity=init_id, init_expression=init_expr,
            init_rotations=init_rot, init_translation=init_trans,
            cal_steps=args.cal_steps, temp_steps=args.temp_steps,
            expr_freedom=args.expr_freedom, smoothing=args.smoothing,
            identity_rigidity=args.identity_rigidity,
            temporal_chunk=getattr(args, "temporal_chunk", 0),
            on_progress=(lambda f: progress(f0 + (b - f0) * f)) if progress else None,
            check_interrupted=_check_interrupted,
        )
        times["fit"] = times.get("fit", 0.0) + time.time() - t

        out = dict(
            identity=fit_res["identity"],
            expression_pca=fit_res["expression_pca"],
            rotations=fit_res["rotations"],
            translation=fit_res["translation"],
            extrinsics=fit_res["extrinsics"],
            intrinsics=fit_res["intrinsics"],
            landmarks_2d=lm_pts.astype(np.float32),
            landmarks_weights=lm_w.astype(np.float32),
            boxes_xyxy=boxes_xyxy.astype(np.float32),
            fps=np.array([fps], dtype=np.float32),
            size=np.array([W_s, H_s], dtype=np.int32),
            **(extra or {}),
        )
        np.savez_compressed(out_npz, **out)
        return out

    def _cmd_extract(self, args, dev: torch.device, progress) -> None:
        times = {}
        t_all = time.time()
        frames_rgb = np.load(args.frames_npy)
        T, H, W = frames_rgb.shape[:3]
        if T < 2:
            raise ValueError(f"MFM_GNMExtractVideo requires at least 2 video frames (got {T}).")
        if args.max_width > 0 and W > args.max_width:
            scale = args.max_width / float(W)
            W_s = max(64, int(round(W * scale)))
            H_s = max(64, int(round(H * scale)))
            W_s -= W_s % 2
            H_s -= H_s % 2
            frames_work = np.stack([cv2.resize(f, (W_s, H_s), interpolation=cv2.INTER_AREA) for f in frames_rgb], axis=0)
        else:
            W_s, H_s = W - (W % 2), H - (H % 2)
            frames_work = np.ascontiguousarray(frames_rgb[:, :H_s, :W_s])
        del frames_rgb

        if progress:
            progress(0.01)
        t = time.time()
        head, losses = self._ensure_head(dev)
        self._ensure_predictors(args.landmark_model)
        lm_models = self._models["lm_models"]
        times["models"] = time.time() - t

        pool = futures.ThreadPoolExecutor(max_workers=len(lm_models))
        try:
            t = time.time()
            tracker = gp.ParallelTracker(
                lm_models, pool, refinement_steps=args.track_refinement,
                on_progress=(lambda f: progress(0.02 + 0.30 * f)) if progress else None,
                check_interrupted=_check_interrupted,
            )
            boxes = tracker.track_in_video(list(frames_work))
            valid_idx = [i for i, bx in enumerate(boxes) if bx is not None]
            if not valid_idx:
                raise ValueError("MFM: no face detected in the video.")
            dense = self._dense_model(pool, args.landmark_model)
            rois = [dense.roi_from_box(boxes[i]) for i in valid_idx]
            pred = dense.predict_from_rois(
                [frames_work[i] for i in valid_idx], rois,
                refinement_steps=0 if args.fast_landmarks else 1,
            )
            n_lm = pred.image_coordinates.shape[1]
            pts_all = np.zeros((T, n_lm, 2), np.float32)
            sig_all = np.full((T, n_lm, 1), np.inf, np.float32) if pred.image_sigmas is not None else None
            boxes_xyxy = np.full((T, 4), np.nan, np.float32)
            for k, i in enumerate(valid_idx):
                pts_all[i] = pred.image_coordinates[k]
                if sig_all is not None and pred.image_sigmas is not None:
                    sig_all[i] = pred.image_sigmas[k]
                boxes_xyxy[i] = boxes[i].xyxy
            lm_pts, lm_w, lm_mask = gp.compute_landmark_weights(pts_all, sig_all, W_s, H_s)
            times["track+landmarks"] = time.time() - t
        finally:
            pool.shutdown(wait=False)

        out = self._fit_and_save(
            head, losses, self._models["gmr_model"], frames_work,
            lm_pts, lm_w, lm_mask, lm_models[0].landmark_indices, boxes_xyxy,
            args, W_s, H_s, float(args.fps), args.out_npz, times, span=(0.40, 0.90), progress=progress,
        )
        t = time.time()
        if progress:
            progress(0.90)
        verts = _render_vertices(
            head, out["identity"], args.render_mode, args.prior_std, args.prior_seed, "",
            out["expression_pca"], out["rotations"], out["translation"], out["extrinsics"],
        )
        np.save(args.out_verts, verts)
        times["verts"] = time.time() - t
        times["total"] = time.time() - t_all
        if progress:
            progress(1.0)
        log.info(
            "[MFM] Extracted %d frames (%dx%d, native-%s) in %.1fs: %s",
            T, W_s, H_s, dev.type, times["total"],
            ", ".join(f"{k} {v:.1f}s" for k, v in times.items() if k != "total"),
        )

    def _cmd_extract_multi(self, args, dev: torch.device, progress) -> None:
        times = {}
        t_all = time.time()
        frames_rgb = np.load(args.frames_npy)
        T, H, W = frames_rgb.shape[:3]
        if T < 2:
            raise ValueError(f"MFM multi-person extract requires at least 2 video frames (got {T}).")
        W_s, H_s = W - (W % 2), H - (H % 2)
        frames_work = np.ascontiguousarray(frames_rgb[:, :H_s, :W_s])
        del frames_rgb

        head, losses = self._ensure_head(dev)
        self._ensure_predictors(args.landmark_model)
        lm_models = self._models["lm_models"]
        lm0 = lm_models[0]

        t = time.time()
        masks = (np.load(args.masks_npy) > 127) if args.masks_npy else None
        seeds = _find_seeds(frames_work, lm0, args.max_people, T, masks)
        if not seeds:
            raise ValueError("MFM multi-person extract: no face found in the video.")
        shot_starts = _shot_starts(frames_work, T) if args.shot_cuts else []
        boxes_xyxy, conf, present = _track_people(
            frames_work, seeds, lm0, T, masks=masks, shot_starts=shot_starts,
            on_progress=(lambda f: progress(0.04 + 0.2 * f)) if progress else None,
        )
        times["track"] = time.time() - t
        present, drawn = _clean_presence(present, shot_starts, T, conf=conf)
        for k in range(len(seeds)):
            if present[k].sum() < 2:
                raise ValueError(f"MFM multi-person extract: person {k + 1} is visible on fewer than 2 frames.")

        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        pool = futures.ThreadPoolExecutor(max_workers=len(lm_models))
        people = []
        try:
            P = len(seeds)
            dense = self._dense_model(pool, args.landmark_model)
            for k in range(P):
                a = 0.25 + 0.7 * k / P
                b = 0.25 + 0.7 * (k + 1) / P
                t = time.time()
                valid_idx = [i for i in range(T) if present[k, i] and np.all(np.isfinite(boxes_xyxy[k, i]))]
                rois = []
                roi_frames = []
                for i in valid_idx:
                    xy = boxes_xyxy[k, i]
                    rect = gp.Rectangle(top_left=xy[:2], size=xy[2:] - xy[:2])
                    if not rect.is_empty:
                        rois.append(dense.roi_from_box(rect))
                        roi_frames.append(i)
                pred = dense.predict_from_rois(
                    [frames_work[i] for i in roi_frames], rois,
                    refinement_steps=0 if args.fast_landmarks else 1,
                )
                n_lm = pred.image_coordinates.shape[1]
                pts_all = np.zeros((T, n_lm, 2), np.float32)
                sig_all = np.full((T, n_lm, 1), np.inf, np.float32) if pred.image_sigmas is not None else None
                for j, i in enumerate(roi_frames):
                    pts_all[i] = pred.image_coordinates[j]
                    if sig_all is not None and pred.image_sigmas is not None:
                        sig_all[i] = pred.image_sigmas[j]
                lm_pts, lm_w, lm_mask = gp.compute_landmark_weights(pts_all, sig_all, W_s, H_s)
                lm_w = lm_w * present[k].astype(np.float32)[:, None]
                times["landmarks"] = times.get("landmarks", 0.0) + time.time() - t

                color = PERSON_COLORS[k % len(PERSON_COLORS)]
                self._fit_and_save(
                    head, losses, self._models["gmr_model"], frames_work,
                    lm_pts, lm_w, lm_mask, lm0.landmark_indices, boxes_xyxy[k],
                    args, W_s, H_s, float(args.fps), out_dir / f"person_{k}.npz", times,
                    span=(a + 0.1 * (b - a), b), progress=progress,
                    extra={
                        "color_name": np.array([color]),
                        "present": drawn[k].astype(np.uint8),
                        "seen": present[k].astype(np.uint8),
                        "shot_starts": np.asarray(shot_starts, np.int32),
                    },
                )
                people.append({"index": k, "color": color, "npz": f"person_{k}.npz"})
        finally:
            pool.shutdown(wait=False)
        (out_dir / "people.json").write_text(json.dumps(people))
        times["total"] = time.time() - t_all
        if progress:
            progress(1.0)
        log.info(
            "[MFM] Extracted %d people over %d frames (%dx%d, native-%s) in %.1fs: %s",
            len(people), T, W_s, H_s, dev.type, times["total"],
            ", ".join(f"{k} {v:.1f}s" for k, v in times.items() if k != "total"),
        )

    def _cmd_rerender(self, args, dev: torch.device, progress) -> None:
        head, _ = self._ensure_head(dev)
        data = np.load(args.in_npz)
        identity = data["identity"].astype(np.float32)
        expr = data["expression_pca"].astype(np.float32) * float(args.expression_scale)
        rots = data["rotations"].astype(np.float32)
        trans = data["translation"].astype(np.float32)
        E = data["extrinsics"].astype(np.float32)
        if getattr(args, "expr_delta_npy", ""):
            delta = np.load(args.expr_delta_npy).astype(np.float32)
            expr = expr + delta[: expr.shape[0]]
        id_edit = data["identity_edit"].astype(np.float32) if "identity_edit" in data.files else None
        if progress:
            progress(0.05)
        verts = _render_vertices(
            head, identity, args.identity_mode, args.prior_std, args.prior_seed, args.donor_npz,
            expr, rots, trans, E, identity_edit=id_edit,
        )
        np.save(args.out_verts, verts)
        if progress:
            progress(1.0)

    def _cmd_retarget(self, args, dev: torch.device, progress) -> None:
        head, _ = self._ensure_head(dev)
        ref, drv = np.load(args.ref_npz), np.load(args.drive_npz)
        e_d = drv["expression_pca"].astype(np.float32)
        r_d = drv["rotations"].astype(np.float32)
        T = e_d.shape[0]
        f0 = min(max(0, args.ref_frame), ref["expression_pca"].shape[0] - 1)
        e_r = ref["expression_pca"][f0].astype(np.float32)
        r_r = ref["rotations"][f0].astype(np.float32)
        t_r = ref["translation"][f0].astype(np.float32)
        s = float(args.expression_scale)

        tt = np.arange(T, dtype=np.float32)
        wb = np.clip(tt / max(1, int(args.blend_frames)), 0.0, 1.0)
        wb = (wb * wb * (3.0 - 2.0 * wb))[:, None]
        if args.expression == "blend":
            expr = e_r[None] * (1.0 - wb) + e_d * s * wb
        elif args.expression == "relative":
            expr = e_r[None] + (e_d - e_d[:1]) * s
        elif args.expression == "absolute":
            expr = e_d * s
        else:
            expr = np.repeat(e_r[None], T, axis=0)
        rots = np.repeat(r_r[None], T, axis=0)
        if args.eyes == "blend":
            rots[:, 2:] = r_r[None, 2:] * (1.0 - wb[:, :, None]) + r_d[:, 2:] * wb[:, :, None]
        elif args.eyes == "relative":
            rots[:, 2:] = r_r[None, 2:] + (r_d[:, 2:] - r_d[:1, 2:])
        elif args.eyes == "absolute":
            rots[:, 2:] = r_d[:, 2:]

        identity = _render_identity(ref["identity"].astype(np.float32), args.identity_mode, args.prior_std, args.prior_seed, args.donor_npz)
        if args.identity_mode == "driving":
            identity = drv["identity"].astype(np.float32)
        if progress:
            progress(0.2)
        if args.identity_mode == "driving":
            verts = head.posed_vertices_cam(identity, expr, rots, np.repeat(t_r[None], T, axis=0), ref["extrinsics"])
        else:
            verts = _render_vertices(
                head, ref["identity"].astype(np.float32), args.identity_mode, args.prior_std,
                args.prior_seed, args.donor_npz, expr, rots, np.repeat(t_r[None], T, axis=0), ref["extrinsics"],
            )

        if args.head_motion != "off":
            mask = _group_mask(head, _SKULL_GROUPS)
            c_d, s_d = _face_track(drv["landmarks_2d"], drv["landmarks_weights"])
            c_r, s_r = _face_track(ref["landmarks_2d"][f0 : f0 + 1], ref["landmarks_weights"][f0 : f0 + 1])
            k = float(args.translation_scale)
            shift = (c_d - c_d[:1]) / s_d[0] * k
            scale = 1.0 + (s_d / s_d[0] - 1.0) * k
            K_r = ref["intrinsics"].astype(np.float64)
            face = _group_mask(head, ("hockey_mask",))
            anchor = face if face.any() else mask
            pivot = verts[0, anchor].mean(0).astype(np.float64)
            uv0 = pivot[:2] / pivot[2] * K_r[[0, 1], [0, 1]] + K_r[:2, 2]

            def target(t):
                z = pivot[2] / max(scale[t], 0.2)
                uv = uv0 + shift[t] * s_r[0]
                return np.array([(uv[0] - K_r[0, 2]) * z / K_r[0, 0], (uv[1] - K_r[1, 2]) * z / K_r[1, 1], z])

            if args.head_motion == "absolute":
                rots_abs = r_d.copy()
                rots_abs[:, 2:] = rots[:, 2:]
                va = head.posed_vertices_cam(identity, expr, rots_abs, drv["translation"].astype(np.float32), drv["extrinsics"])
                for t in range(T):
                    verts[t] = va[t] - va[t, anchor].mean(0) + target(t)
            else:
                rigid_rot = np.zeros_like(r_d)
                rigid_rot[:, :2] = r_d[:, :2]
                vd = head.posed_vertices_cam(drv["identity"].astype(np.float32), np.zeros_like(e_d), rigid_rot, drv["translation"].astype(np.float32), drv["extrinsics"])
                base = vd[0, mask]
                for t in range(T):
                    r, _, _ = _kabsch(base, vd[t, mask])
                    verts[t] = (verts[t] - pivot) @ r.T + target(t)
        np.save(args.out_verts, verts.astype(np.float32))
        if progress:
            progress(1.0)

    def _cmd_editor_prep(self, args, dev: torch.device, progress) -> None:
        head, _ = self._ensure_head(dev)
        data = np.load(args.in_npz)
        fitted = data["identity"].astype(np.float32)
        identity = _render_identity(fitted, args.identity_mode, args.prior_std, args.prior_seed, args.donor_npz)
        zero_e = np.zeros((1, head.expression_dim), np.float32)
        zero_r = np.zeros((1, head.num_joints, 3), np.float32)
        zero_t = np.zeros((1, 3), np.float32)
        neutral = head.posed_vertices_cam(identity, zero_e, zero_r, zero_t, np.eye(4, dtype=np.float32))[0]
        if args.identity_mode in ("clean_prior", "prior_swapped_mesh"):
            S, c, d, _ = _size_match(head, fitted, identity)
            neutral = ((neutral - c) * S + c + d).astype(np.float32)
        head.write_expression_basis(self._cache_root_fn())
        np.save(args.out_neutral, np.asarray(neutral, dtype=np.float32))
        if progress:
            progress(1.0)

    def _cmd_landmarks(self, args, dev: torch.device, progress) -> None:
        del dev
        data = np.load(args.in_npz)
        pts_all = data["landmarks_2d"]
        wts_all = data["landmarks_weights"]
        W, H = int(data["size"][0]), int(data["size"][1])
        T = pts_all.shape[0]
        conn = self._connectivity()

        bg_frames = None
        sx, sy = 1.0, 1.0
        if args.bg_npy and os.path.exists(args.bg_npy):
            bg_frames = np.load(args.bg_npy, mmap_mode="r")
            bh, bw = bg_frames.shape[1], bg_frames.shape[2]
            if W > 0 and H > 0:
                sx, sy = bw / float(W), bh / float(H)
            H, W = bh, bw
            T = min(T, bg_frames.shape[0])

        rad = float(args.circle_radius) * max(1.0, sx)
        thick = float(args.line_thickness) * max(1.0, sx)
        out = np.empty((T, H, W, 3), dtype=np.uint8)

        def draw(t: int):
            bg = np.zeros((H, W, 3), dtype=np.uint8) if (bg_frames is None or args.style == "wireframe_black_bg") else np.array(bg_frames[t])
            pts = pts_all[t].copy()
            if sx != 1.0 or sy != 1.0:
                pts[:, 0] *= sx
                pts[:, 1] *= sy
            wts = wts_all[t]
            if args.style == "google_wireframe_green":
                fr = gp.draw_landmarks_frame(
                    bg, pts, conn, landmark_color=(0, 255, 0), line_color=(0, 220, 120),
                    circle_radius=rad, line_thickness=thick,
                )
            else:
                w_norm = np.clip((wts - np.percentile(wts, 5)) / (np.percentile(wts, 95) - np.percentile(wts, 5) + 1e-6), 0, 1)
                lut = cv2.applyColorMap((w_norm * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)[:, ::-1]
                fr = gp.draw_landmarks_frame(
                    bg, pts, conn, landmark_colors=lut, circle_radius=rad, line_thickness=thick,
                )
            out[t] = fr

        with futures.ThreadPoolExecutor(max_workers=_num_threads()) as pool:
            for i, _ in enumerate(pool.map(draw, range(T))):
                if progress and i % 16 == 0:
                    progress(i / max(1, T))
        np.save(args.out_npy, out)
        if progress:
            progress(1.0)
