"""Head cutout guides: erase the original head from a video and draw the GNM mesh in its place.

Pure numpy/OpenCV so it works on any frames: the head mask is grown from the mesh silhouette
(margin for the face contour, an upward ellipse for hair), optionally unioned with an external
mask (e.g. SAM), smoothed in time, and the erased area is filled before the mesh is composited.
"""
from __future__ import annotations

import cv2
import numpy as np

FILLS = ("gray", "black", "blur", "background", "none")


def mesh_silhouette(mesh: np.ndarray, threshold: int = 6) -> np.ndarray:
    """(T, H, W, 3) uint8 mesh_only frames (black background) -> (T, H, W) bool, holes filled
    (pupils, mouth interior and shadows can be near black)."""
    raw = (mesh.max(axis=-1) > threshold).astype(np.uint8)
    out = np.zeros(raw.shape, bool)
    for t in range(len(raw)):
        cs, _ = cv2.findContours(raw[t], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cs:
            m = np.zeros_like(raw[t])
            cv2.drawContours(m, cs, -1, 1, -1)
            out[t] = m > 0
    return out


def head_masks(sil: np.ndarray, margin: float = 0.06, hair: float = 0.35, below: float = 0.03) -> np.ndarray:
    """Grow each silhouette into a head mask. Sizes are fractions of the silhouette height.

    margin: dilation around the mesh (face contour, beard, ears).
    hair: how far an ellipse grows the mask up and sideways to cover the hair.
    below: how far under the mesh's lowest point the mask may reach (keeps the neck/body).
    """
    T, H, W = sil.shape
    out = np.zeros((T, H, W), np.float32)
    for t in range(T):
        n, lab, stats, _ = cv2.connectedComponentsWithStats(sil[t].astype(np.uint8), connectivity=8)
        for c in range(1, n):  # one head per connected silhouette (multi-person guides)
            if stats[c, cv2.CC_STAT_AREA] >= 20:
                out[t] = np.maximum(out[t], _one_head_mask(lab == c, margin, hair, below))
    return out


def _one_head_mask(s: np.ndarray, margin: float, hair: float, below: float) -> np.ndarray:
    H, W = s.shape
    ys, xs = np.nonzero(s)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    h, w = max(1, y1 - y0), max(1, x1 - x0)
    m = s.astype(np.uint8)
    r = max(1, int(round(margin * h)))
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    if hair > 0:
        cx, cy = (x0 + x1) / 2.0, y0 + 0.5 * h - 0.5 * hair * h
        ax, ay = 0.5 * w * (1 + hair), 0.5 * h * (1 + hair)
        cv2.ellipse(m, (int(cx), int(cy)), (int(ax), int(ay)), 0, 0, 360, 1, -1)
    cut = min(H, int(y1 + below * h) + 1)
    m[cut:] = np.minimum(m[cut:], cv2.dilate(s.astype(np.uint8), np.ones((3, 3), np.uint8))[cut:])
    return m.astype(np.float32)


def smooth_time(masks: np.ndarray, radius: int) -> np.ndarray:
    """Box-average masks over +-radius frames, then re-threshold (stops flicker)."""
    if radius <= 0 or len(masks) < 2:
        return masks
    c = np.cumsum(np.concatenate([np.zeros_like(masks[:1]), masks]), axis=0)
    T = len(masks)
    out = np.empty_like(masks)
    for t in range(T):
        a, b = max(0, t - radius), min(T, t + radius + 1)
        out[t] = (c[b] - c[a]) / (b - a)
    return (out > 0.35).astype(np.float32)


def feather(masks: np.ndarray, px: int) -> np.ndarray:
    if px <= 0:
        return masks
    k = 2 * px + 1
    return np.stack([cv2.GaussianBlur(m, (k, k), 0) for m in masks])


def background_plate(frames: np.ndarray, masks: np.ndarray, samples: int = 32) -> np.ndarray:
    """Per-pixel median of the frames where the pixel is not covered by the head (static cameras)."""
    idx = np.linspace(0, len(frames) - 1, min(samples, len(frames))).astype(int)
    stack = frames[idx].astype(np.float32)
    stack[masks[idx] > 0.5] = np.nan
    plate = np.nanmedian(stack, axis=0)
    hole = np.isnan(plate[..., 0])
    plate = np.nan_to_num(plate, nan=128.0).astype(np.uint8)
    if hole.any():  # never visible: inpaint from the surroundings
        plate = cv2.inpaint(plate, hole.astype(np.uint8) * 255, 9, cv2.INPAINT_TELEA)
    return plate


def compose(frames: np.ndarray, mesh: np.ndarray, masks: np.ndarray, fill: str = "gray",
            gray: int = 128, feather_px: int = 0, edge_blur: int = 2) -> np.ndarray:
    """Erase the masked head with `fill`, then draw the mesh (its silhouette as alpha) on top."""
    T = len(frames)
    soft = feather(masks, feather_px)[..., None]
    if fill == "background":
        plate = background_plate(frames, masks)
    out = np.empty_like(frames)
    sil = mesh_silhouette(mesh)
    for t in range(T):
        f = frames[t].astype(np.float32)
        if fill == "none":
            fl = f
        elif fill == "gray":
            fl = np.full_like(f, float(gray))
        elif fill == "black":
            fl = np.zeros_like(f)
        elif fill == "blur":
            k = max(31, (min(f.shape[:2]) // 8) | 1)
            fl = cv2.GaussianBlur(cv2.GaussianBlur(frames[t], (k, k), 0), (k, k), 0).astype(np.float32)
        else:
            fl = plate.astype(np.float32)
        g = f * (1 - soft[t]) + fl * soft[t]
        st = sil[t].astype(np.float32)
        if edge_blur > 0:
            # soft edge inside the mesh only (fading outward would pull in the black background)
            k = 2 * int(edge_blur) + 1
            a = (np.clip(2.0 * cv2.GaussianBlur(st, (2 * k + 1, 2 * k + 1), 0) - 1.0, 0, 1) * st)[..., None]
        else:
            a = st[..., None]
        out[t] = np.clip(g * (1 - a) + mesh[t].astype(np.float32) * a, 0, 255).astype(np.uint8)
    return out
