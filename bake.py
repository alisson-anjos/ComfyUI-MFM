"""Bake a GNM v4 UV texture (UDIM 1001) from a photo the head was fitted to.

Every skin triangle visible in the photo is warped from the photo into its UV triangle,
weighted by how much it faces the camera. Unseen texels get a mirrored copy when the other
side of the face was seen (the GNM UV layout is left/right symmetric), else the median skin.
Eyes, teeth and the mouth interior get fixed vertex colors.
"""
from __future__ import annotations

import cv2
import numpy as np

from .mfm_render import MeshTopology

_FIXED = (("scleras", (0.92, 0.90, 0.88)), ("irises", (0.20, 0.15, 0.10)), ("pupils", (0.02, 0.02, 0.02)),
          ("teeth", (0.90, 0.87, 0.80)), ("gums", (0.62, 0.30, 0.30)), ("tongue", (0.62, 0.30, 0.30)),
          ("mouth_sock", (0.18, 0.06, 0.06)))


def _vertex_normals(v: np.ndarray, tris: np.ndarray) -> np.ndarray:
    fn = np.cross(v[tris[:, 1]] - v[tris[:, 0]], v[tris[:, 2]] - v[tris[:, 0]])
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, tris[:, k], fn)
    return vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-9)


def bake(photo: np.ndarray, verts: np.ndarray, fx: float, topo: MeshTopology, size: int = 1024,
         mirror_fill: bool = True) -> dict:
    """photo: (H, W, 3) uint8 at the fit's size; verts: (V, 3) camera-space vertices of that fit.

    Returns {"uv": (size, size, 3) uint8, "vcol": (V, 3) float sRGB, "coverage": (size, size) float}.
    """
    if topo.triangle_uvs is None:
        raise RuntimeError("MFM: topology.npz has no UVs; run any GNM node once to refresh it.")
    H, W = photo.shape[:2]
    z = np.maximum(verts[:, 2], 1e-4)
    pts = np.stack([fx * verts[:, 0] / z + W / 2.0, fx * verts[:, 1] / z + H / 2.0], 1).astype(np.float32)
    tris = topo.triangles
    vn = _vertex_normals(verts, tris)
    view = -verts / (np.linalg.norm(verts, axis=1, keepdims=True) + 1e-9)
    facing = np.clip(((vn * view).sum(1) - 0.2) / 0.5, 0.0, 1.0)
    inside = (pts[:, 0] >= 1) & (pts[:, 0] < W - 1) & (pts[:, 1] >= 1) & (pts[:, 1] < H - 1)
    vis = (facing * inside).astype(np.float32)

    # Occlusion: a vertex is visible only if it is the front surface at its pixel.
    zbuf = np.full((H, W), np.inf, np.float32)
    order = np.argsort(-verts[tris].mean(1)[:, 2])  # far to near
    for ti in order:
        p = np.round(pts[tris[ti]]).astype(np.int32)
        if facing[tris[ti]].max() <= 0:
            continue
        cv2.fillConvexPoly(zbuf, p, float(verts[tris[ti], 2].mean()))
    ix = np.clip(np.round(pts[:, 0]).astype(int), 0, W - 1)
    iy = np.clip(np.round(pts[:, 1]).astype(int), 0, H - 1)
    vis *= (verts[:, 2] <= zbuf[iy, ix] + 0.004).astype(np.float32)

    img = photo.astype(np.float32) / 255.0
    v_rgb = img[iy, ix]
    skin = topo.groups.get("skin_exterior", np.ones(len(verts), bool)) & (vis > 0.7)
    median = np.median(v_rgb[skin], axis=0) if skin.any() else np.array([0.75, 0.60, 0.52], np.float32)

    acc = np.zeros((size, size, 3), np.float32)
    wsum = np.zeros((size, size), np.float32)
    uvs, udims = topo.triangle_uvs, topo.triangle_udims
    for ti in np.nonzero(udims == 1001)[0]:
        w = float(vis[tris[ti]].min())
        if w <= 0.02:
            continue
        src = pts[tris[ti]]
        dst = np.stack([uvs[ti, :, 0] * (size - 1), (1 - uvs[ti, :, 1]) * (size - 1)], 1).astype(np.float32)
        x0, y0 = max(0, int(dst[:, 0].min()) - 1), max(0, int(dst[:, 1].min()) - 1)
        x1, y1 = min(size, int(np.ceil(dst[:, 0].max())) + 2), min(size, int(np.ceil(dst[:, 1].max())) + 2)
        if x1 <= x0 or y1 <= y0:
            continue
        local = dst - np.array([x0, y0], np.float32)
        M = cv2.getAffineTransform(src, local)
        if not np.isfinite(M).all():
            continue
        patch = cv2.warpAffine(photo, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        poly = np.round(local).astype(np.int32)
        cv2.fillConvexPoly(m, poly, 255)
        cv2.polylines(m, [poly], True, 255, 2)  # overlap neighbours: no seams between triangles
        mf = (m.astype(np.float32) / 255.0) * w
        acc[y0:y1, x0:x1] += patch.astype(np.float32) * mf[..., None]
        wsum[y0:y1, x0:x1] += mf

    # Per-triangle visibility weights jump between neighbours; smooth weights and colours together.
    acc = cv2.GaussianBlur(acc, (0, 0), 2.0)
    wsum = cv2.GaussianBlur(wsum, (0, 0), 2.0)
    cov = np.clip(wsum * 1.5, 0, 1)
    tex = np.where(wsum[..., None] > 1e-4, acc / np.maximum(wsum, 1e-4)[..., None], 0).astype(np.float32)
    if mirror_fill:  # symmetric layout: borrow the other side where this side was not seen
        tex_m, cov_m = tex[:, ::-1], cov[:, ::-1]
        take = np.clip(cov_m - cov, 0, 1)[..., None]
        tex = tex * (1 - take) + tex_m * take
        cov = np.maximum(cov, cov_m)
    base = np.broadcast_to(median * 255.0, tex.shape)
    out = tex * cov[..., None] + base * (1 - cov[..., None])
    # Smooth the seam between photo and fill a little.
    soft = cv2.GaussianBlur(out, (0, 0), 2.0)
    edge = ((cov > 0.05) & (cov < 0.95))[..., None]
    uv = np.clip(np.where(edge, soft, out), 0, 255).astype(np.uint8)

    vcol = v_rgb * vis[:, None] + median[None] * (1 - vis[:, None])
    for name, rgb in _FIXED:
        g = topo.groups.get(name)
        if g is not None:
            vcol[g] = rgb
    return {"uv": uv, "vcol": np.clip(vcol, 0, 1).astype(np.float32), "coverage": cov}
