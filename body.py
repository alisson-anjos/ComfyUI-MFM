"""MHR body (SAM 3D Body) + GNM head: one full-body guide with a detailed face.

SAM 3D Body and the GNM fit both use an OpenCV pinhole camera centred on the image
(px = W/2 + f*x/z), so each mesh is rendered with its own camera into the same frame and
the GNM head is composited over the body, whose head triangles are removed.
"""
from __future__ import annotations

import numpy as np

from .mfm_render import MeshTopology


def body_topology(pose_data: dict, drop_head: bool = True, neck_cut: float = 1.60) -> MeshTopology:
    """MHR mesh as a renderer topology.

    drop_head removes the canonical head region above `neck_cut` (rest-pose
    metres; the jaw is ~1.52, so the lower face stays and is hidden under the GNM head, which closes the neck gap)."""
    faces = np.asarray(pose_data["faces"], dtype=np.int64)
    canon = pose_data.get("canonical_colors") or {}
    pos = np.asarray(canon.get("positions"), np.float32) if canon.get("positions") is not None else None
    n = int(faces.max()) + 1
    if drop_head and canon.get("head_mask") is not None:
        head = np.asarray(canon["head_mask"], bool)
        if pos is not None and len(pos) == n:
            head = head & (pos[:, 1] > neck_cut)
        faces = faces[~head[faces].any(axis=1)]
    template = pos if pos is not None and len(pos) == n else np.zeros((n, 3), np.float32)
    return MeshTopology(triangles=faces, template=template, groups={})


def person_tracks(pose_data: dict, person: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per frame: camera-space vertices (T, V, 3), focal (T,) and a valid flag (T,).

    `person` is the index into each frame's detections (0 = first)."""
    frames = pose_data["frames"]
    T = len(frames)
    n_v = int(np.asarray(pose_data["faces"]).max()) + 1
    verts = np.zeros((T, n_v, 3), np.float32)
    focal = np.ones(T, np.float32)
    valid = np.zeros(T, bool)
    for t, persons in enumerate(frames):
        if not persons or person >= len(persons):
            continue
        p = persons[person]
        v = np.asarray(p["pred_vertices"], np.float32).reshape(-1, 3)
        cam_t = np.asarray(p["pred_cam_t"], np.float32).reshape(3)
        verts[t] = v + cam_t
        focal[t] = float(np.asarray(p.get("focal_length", 5000.0)).reshape(-1)[0])
        valid[t] = True
    if valid.any():  # frames without a detection: hold the nearest valid one
        idx = np.where(valid)[0]
        for t in np.where(~valid)[0]:
            j = idx[np.argmin(np.abs(idx - t))]
            verts[t], focal[t] = verts[j], focal[j]
    return verts, focal, valid


def head_into_body_camera(head: np.ndarray, fx_head: float, body_verts: np.ndarray, fx_body: np.ndarray,
                          body_head_mask: np.ndarray, smooth: int = 5) -> np.ndarray:
    """Move GNM head vertices (its own camera) into the MHR camera without changing where they project.

    1. Depth is scaled by fx_body/fx_head so the projection with the body's focal is unchanged.
    2. A uniform scale about the camera centre (projection-preserving) puts the head at the depth
       of the MHR head, so one z-buffer resolves hands in front of the face, hair-free occlusion, etc.
    head: (T, Vg, 3); body_verts: (T, Vm, 3); fx_body: (T,); body_head_mask: (Vm,) bool.
    """
    out = head.astype(np.float32).copy()
    out[..., 2] *= (fx_body / float(fx_head))[:, None]
    zb = body_verts[:, body_head_mask, 2].mean(axis=1)
    zg = np.maximum(out[..., 2].mean(axis=1), 1e-4)
    s = zb / zg
    if smooth > 0 and len(s) > 2:  # depth ratio jitters frame to frame; a running median keeps it steady
        pad = np.pad(s, smooth, mode="edge")
        s = np.array([np.median(pad[t:t + 2 * smooth + 1]) for t in range(len(s))], np.float32)
    return out * s[:, None, None]


def unified_topology(body_topo: MeshTopology, head_topo: MeshTopology, head_tri_ids: np.ndarray) -> MeshTopology:
    """One mesh: the MHR body triangles followed by the selected GNM head triangles."""
    vm = len(body_topo.template)
    tris = np.concatenate([body_topo.triangles, head_topo.triangles[head_tri_ids] + vm])
    template = np.concatenate([body_topo.template, head_topo.template])
    groups = {n: np.concatenate([np.zeros(vm, bool), g]) for n, g in head_topo.groups.items()}
    uvs = udims = None
    if head_topo.triangle_uvs is not None:
        nb = len(body_topo.triangles)
        uvs = np.concatenate([np.zeros((nb, 3, 2), np.float32), head_topo.triangle_uvs[head_tri_ids]])
        udims = np.concatenate([np.zeros(nb, np.int32), head_topo.triangle_udims[head_tri_ids]])
    return MeshTopology(triangles=tris, template=template, groups=groups, triangle_uvs=uvs, triangle_udims=udims)


def match_bodies(pose_data: dict, heads: list, fx_head: float, W: int, H: int,
                 max_dist: float = 0.12) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """For each GNM head (T, Vg, 3, camera space of the GNM fit at W x H), the SAM 3D Body detection whose MHR head
    projects nearest to it on each frame. Returns per head: body vertices (T, Vm, 3), focal at W x H (T,), valid (T,).

    A detection goes to at most one head per frame (nearest pairs first); pairs further apart than max_dist * W are
    not matched. Frames without a match hold the nearest matched frame (valid False there)."""
    canon = pose_data.get("canonical_colors") or {}
    if canon.get("head_mask") is None:
        raise ValueError("MFM: the SAM 3D Body data has no MHR head mask; update ComfyUI's SAM 3D Body nodes.")
    hmask = np.asarray(canon["head_mask"], bool)
    Hm, Wm = pose_data["image_size"]
    if abs(Wm / Hm - W / H) > 0.02:
        raise ValueError(f"MFM: SAM 3D Body ran on {Wm}x{Hm} but the GNM fit is {W}x{H}; use the same video.")
    k = W / float(Wm)
    frames = pose_data["frames"]
    T = min(len(frames), len(heads[0]))
    n_v = int(np.asarray(pose_data["faces"]).max()) + 1
    out = [(np.zeros((T, n_v, 3), np.float32), np.ones(T, np.float32), np.zeros(T, bool)) for _ in heads]

    def proj(c, f):
        return np.array([W / 2 + f * c[0] / c[2], H / 2 + f * c[1] / c[2]])

    for t in range(T):
        dets = []
        for p in frames[t] or []:
            v = np.asarray(p["pred_vertices"], np.float32).reshape(-1, 3) + np.asarray(p["pred_cam_t"], np.float32).reshape(3)
            f = float(np.asarray(p.get("focal_length", 5000.0)).reshape(-1)[0]) * k
            dets.append((v, f, proj(v[hmask].mean(0), f)))
        targets = []
        for j, h in enumerate(heads):
            hv = h[t]
            if np.ptp(hv, axis=0).max() < 1e-6:  # hidden head (collapsed to one point)
                continue
            targets.append((j, proj(hv.mean(0), fx_head)))
        pairs = sorted((np.linalg.norm(c - pc), j, i) for j, c in targets for i, (_, _, pc) in enumerate(dets))
        used_h, used_d = set(), set()
        for dist, j, i in pairs:
            if j in used_h or i in used_d or dist > max_dist * W:
                continue
            used_h.add(j); used_d.add(i)
            out[j][0][t], out[j][1][t], out[j][2][t] = dets[i][0], dets[i][1], True
    for verts, focal, valid in out:
        if valid.any():
            idx = np.where(valid)[0]
            for t in np.where(~valid)[0]:
                j = idx[np.argmin(np.abs(idx - t))]
                verts[t], focal[t] = verts[j], focal[j]
    return out
