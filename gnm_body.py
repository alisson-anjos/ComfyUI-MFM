"""100% GNM v4 Body + Face in native PyTorch (ComfyUI process, zero JAX/TF).

Loads Google's official `gnm_body.npz` (v4.0, Apache 2.0: 37,105 vertices, 64 bone-aligned control joints +
24 swing-twist helper joints = 88 LBS deformation joints, 352 identity dims, 383 expression dims matching GNM Head).

Pipeline:
1. Obtain 3D full-body pose/keypoints (MHR70) from an existing `mhr_pose_data` input OR by auto-running
   ComfyUI's built-in SAM 3D Body (`SAM3DBody_Loader` + `run_batched_frames`).
2. Fit GNM Body skeletal scales (`z_skel @ skeletal_pca_mapping`), 64 bone-aligned joint rotations, and root
   translation directly on GPU in PyTorch against MHR70 3D/2D body+hand+foot keypoints and (when available)
   camera-aligned GNM Head 3D face anchors.
3. Inject GNM Head's 383-dim facial expression coefficients and eye rotations directly into GNM Body.
4. Skin all 37,105 vertices in chunks and render 1..N people in one shared `mfm_render.GNMRenderer` depth buffer
   with `head_cut="head_and_neck"` so feet are never clipped and zero MHR triangles are used.
"""
from __future__ import annotations

import dataclasses
import hashlib
import logging
import os
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import body as mhr_body
from . import mfm_render

log = logging.getLogger(__name__)

GNM_BODY_URL = "https://huggingface.co/google/gnm-v4/resolve/main/v4_0/gnm_body.npz"
GNM_BODY_FILENAME = "gnm_body_v4_0.npz"
DEFAULT_SAM3D_MODEL = "sam_3d_body_dinov3_bf16.safetensors"

_MODEL_CACHE: dict[tuple[str, str], "GNMBodyTorch"] = {}
_CACHE_LOCK = threading.Lock()
_SAM3D_MEM_CACHE: dict[str, dict] = {}

# MHR70 indices (verified against ComfyUI `comfy_extras/sam3d_body/export/glb_shared.py` & official MHR70 layout):
# 0=Nose, 1=LEye, 2=REye, 3=LEar, 4=REar, 5=LShoulder, 6=RShoulder, 7=LElbow, 8=RElbow,
# 9=LHip, 10=RHip, 11=LKnee, 12=RKnee, 13=LAnkle, 14=RAnkle,
# 15=LBigToeTip, 16=LSmallToeTip, 17=LHeel, 18=RBigToeTip, 19=RSmallToeTip, 20=RHeel,
# 21..40=Right hand fingers (tip..base x5), 41=RWrist, 42..61=Left hand fingers, 62=LWrist, 69=Neck.
_HAND_MHR_R = (
    (24, "right_hand_thumb_1"), (23, "right_hand_thumb_2"), (22, "right_hand_thumb_3"), (21, "right_hand_thumb_4"),
    (28, "right_hand_index_1"), (27, "right_hand_index_2"), (26, "right_hand_index_3"), (25, "right_hand_index_4"),
    (32, "right_hand_middle_1"), (31, "right_hand_middle_2"), (30, "right_hand_middle_3"), (29, "right_hand_middle_4"),
    (36, "right_hand_ring_1"), (35, "right_hand_ring_2"), (34, "right_hand_ring_3"), (33, "right_hand_ring_4"),
    (40, "right_hand_pinky_1"), (39, "right_hand_pinky_2"), (38, "right_hand_pinky_3"), (37, "right_hand_pinky_4"),
)
_HAND_MHR_L = (
    (45, "left_hand_thumb_1"), (44, "left_hand_thumb_2"), (43, "left_hand_thumb_3"), (42, "left_hand_thumb_4"),
    (49, "left_hand_index_1"), (48, "left_hand_index_2"), (47, "left_hand_index_3"), (46, "left_hand_index_4"),
    (53, "left_hand_middle_1"), (52, "left_hand_middle_2"), (51, "left_hand_middle_3"), (50, "left_hand_middle_4"),
    (57, "left_hand_ring_1"), (56, "left_hand_ring_2"), (55, "left_hand_ring_3"), (54, "left_hand_ring_4"),
    (61, "left_hand_pinky_1"), (60, "left_hand_pinky_2"), (59, "left_hand_pinky_3"), (58, "left_hand_pinky_4"),
)

# (mhr70_idx, gnm_joint_name, weight)
_BODY_JOINT_PAIRS = (
    (69, "neck", 1.8),
    (5, "left_arm", 2.0),
    (6, "right_arm", 2.0),
    (7, "left_elbow", 2.0),
    (8, "right_elbow", 2.0),
    (62, "left_hand", 2.2),
    (41, "right_hand", 2.2),
    (9, "left_leg", 2.0),
    (10, "right_leg", 2.0),
    (11, "left_knee", 1.8),
    (12, "right_knee", 1.8),
    (13, "left_foot", 1.8),
    (14, "right_foot", 1.8),
)


# ---------------------------------------------------------------------------------------------------- download/cache

def ensure_gnm_body_npz(cache_root: Path) -> Path:
    """Return local path to `gnm_body_v4_0.npz`, downloading atomically from Hugging Face on first use."""
    cache_root = Path(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    dest = cache_root / GNM_BODY_FILENAME
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest
    tmp = dest.with_suffix(f".npz.tmp.{os.getpid()}")
    print(f"[MFM] Downloading GNM v4 Body (~79 MB) from {GNM_BODY_URL} -> {dest}", flush=True)
    t0 = time.time()
    req = urllib.request.Request(GNM_BODY_URL, headers={"User-Agent": "comfyui-mfm"})
    try:
        with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        os.replace(tmp, dest)
    except Exception as e:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise RuntimeError(f"MFM: failed to download GNM v4 Body ({e}). Place {GNM_BODY_FILENAME} in {cache_root}.") from e
    print(f"[MFM] Downloaded GNM v4 Body ({dest.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s -> {dest}", flush=True)
    return dest


# ------------------------------------------------------------------------------------------------------- rotation math

def axis_angle_to_rotmat(aa: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Rodrigues formula matching Google's `gnm.shape.gnm_common.axis_angle_to_rotation_matrix`."""
    norm_sq = (aa * aa).sum(dim=-1, keepdim=True)
    ang = torch.sqrt(torch.clamp(norm_sq, min=eps))
    ax = aa / ang
    s = torch.sin(ang).unsqueeze(-1)
    c = torch.cos(ang).unsqueeze(-1)
    z = torch.zeros_like(ax[..., 0])
    row0 = torch.stack([z, -ax[..., 2], ax[..., 1]], dim=-1)
    row1 = torch.stack([ax[..., 2], z, -ax[..., 0]], dim=-1)
    row2 = torch.stack([-ax[..., 1], ax[..., 0], z], dim=-1)
    K = torch.stack([row0, row1, row2], dim=-2)
    eye = torch.eye(3, dtype=aa.dtype, device=aa.device).expand(*aa.shape[:-1], 3, 3)
    return eye + s * K + (1.0 - c) * torch.matmul(K, K)


def rotmat_to_axis_angle(R: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Convert rotation matrices `(..., 3, 3)` to axis-angle `(..., 3)`."""
    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos_a = torch.clamp((trace - 1.0) * 0.5, -1.0, 1.0)
    ang = torch.acos(cos_a)
    v = torch.stack([
        R[..., 2, 1] - R[..., 1, 2],
        R[..., 0, 2] - R[..., 2, 0],
        R[..., 1, 0] - R[..., 0, 1],
    ], dim=-1)
    s = torch.sin(ang)
    small = s.abs() < eps
    scale = torch.where(small, torch.full_like(ang, 0.5), ang / (2.0 * torch.where(small, torch.ones_like(s), s)))
    return v * scale.unsqueeze(-1)


_SMALL_HALF_ANGLE_SQ = 1e-4


def twist_angles(rotations: torch.Tensor, axes: torch.Tensor) -> torch.Tensor:
    """Taylor-safe twist angle about `axes`, matching Google's `gnm_deformation_rig.twist_angles`."""
    h2 = 0.25 * (rotations * rotations).sum(dim=-1)
    small = h2 <= _SMALL_HALF_ANGLE_SQ
    h_safe = torch.sqrt(torch.where(small, torch.ones_like(h2), h2))
    cos_h = torch.where(small, 1.0 - 0.5 * h2 + (h2 * h2) / 24.0, torch.cos(h_safe))
    sinc_half = torch.where(small, 0.5 * (1.0 - h2 / 6.0 + (h2 * h2) / 120.0), 0.5 * torch.sin(h_safe) / h_safe)
    proj = (rotations * axes).sum(dim=-1) * sinc_half
    return 2.0 * torch.atan2(proj, cos_h)


# ---------------------------------------------------------------------------------------------------- PyTorch model

class GNMBodyTorch(torch.nn.Module):
    """Differentiable PyTorch implementation of GNM v4 Body (88-joint swing-twist rig)."""

    def __init__(self, npz_path: str | Path, device: torch.device | str = "cuda"):
        super().__init__()
        self.npz_path = str(npz_path)
        d = np.load(self.npz_path, allow_pickle=False)
        dev = torch.device(device)

        self.joint_names = [str(x) for x in d["joint_names"]]
        self.joint_index = {n: i for i, n in enumerate(self.joint_names)}
        self.parents = [int(p) for p in d["joint_parent_indices"]]
        self.identity_names = [str(x) for x in d["identity_names"]]
        self.expression_names = [str(x) for x in d["expression_names"]]
        self.vertex_group_names = [str(x) for x in d["vertex_group_names"]]
        self.rotation_frame = str(d["rotation_frame"])

        self.num_vertices = int(d["template_vertex_positions"].shape[0])
        self.num_joints = int(d["template_joint_positions"].shape[0])
        self.identity_dim = int(d["vertex_identity_basis"].shape[0])
        self.expression_dim = int(d["expression_basis"].shape[0])

        # Parse dynamic identity region slices (`skel`, `body`, `face`, `teeth`, `hand`, `eyes`).
        self.identity_regions: dict[str, np.ndarray] = {}
        for i, name in enumerate(self.identity_names):
            pref = name.split("_", 1)[0]
            self.identity_regions.setdefault(pref, []).append(i)
        self.identity_regions = {k: np.asarray(v, dtype=np.int64) for k, v in self.identity_regions.items()}

        # Kinematic-tree depth-level batching (~11 batched levels instead of 64 sequential steps).
        levels, inv_perm = self._build_topo_levels(self.parents)
        self._num_levels = len(levels)
        with torch.inference_mode(False):
            for li, (c_orig, p_orig, p_prev) in enumerate(levels):
                self.register_buffer(f"_lvl_c_{li}", torch.tensor(c_orig, dtype=torch.long, device=dev))
                self.register_buffer(f"_lvl_p_{li}", torch.tensor(p_orig, dtype=torch.long, device=dev))
                self.register_buffer(f"_lvl_pp_{li}", torch.tensor(p_prev, dtype=torch.long, device=dev))
            self.register_buffer("_topo_inv_perm", torch.tensor(inv_perm, dtype=torch.long, device=dev))

        # Static CPU topology data for rendering & anchor lookups.
        self._triangles_np = d["triangles"].astype(np.int64)
        self._template_np = d["template_vertex_positions"].astype(np.float32)
        self._groups_np = {
            n: d["vertex_groups"][i].astype(np.float32) > 0.5
            for i, n in enumerate(self.vertex_group_names)
        }
        self._uvs_np = d["triangle_uvs"].astype(np.float32) if "triangle_uvs" in d.files else None
        self._topo_cache: mfm_render.MeshTopology | None = None

        # Precompute key anatomical face anchor vertices (single vertex indices in GNM Body template).
        self.anchor_verts = self._find_head_anchors(self._template_np, self._groups_np)

        # Register PyTorch buffers on target device (outside inference_mode so autograd works in ComfyUI).
        with torch.inference_mode(False):
            self.register_buffer("template_vertices", torch.from_numpy(d["template_vertex_positions"].astype(np.float32)).to(dev))
            self.register_buffer("template_joints", torch.from_numpy(d["template_joint_positions"].astype(np.float32)).to(dev))
            self.register_buffer("vertex_id_basis", torch.from_numpy(d["vertex_identity_basis"].astype(np.float32)).to(dev))
            self.register_buffer("joint_id_basis", torch.from_numpy(d["joint_identity_basis"].astype(np.float32)).to(dev))
            self.register_buffer("expr_basis", torch.from_numpy(d["expression_basis"].astype(np.float32)).to(dev))
            self.register_buffer("bone_orientations", torch.from_numpy(d["bone_aligned_template_joint_orientations"].astype(np.float32)).to(dev))
            self.register_buffer("skeletal_pca_mapping", torch.from_numpy(d["skeletal_pca_mapping"].astype(np.float32)).to(dev))
            self.register_buffer("skel_idx_t", torch.from_numpy(self.identity_regions["skel"]).to(dev))

            # 88-joint swing-twist deformation rig.
            if "deformation_rig/control_joint_indices" in d.files:
                ctrl = d["deformation_rig/control_joint_indices"].astype(np.int64)
                drv = d["deformation_rig/twist_driver_indices"].astype(np.int64)
                frac = d["deformation_rig/twist_fractions"].astype(np.float32)
                sw = d["deformation_rig/skinning_weights"].astype(np.float32)
            else:
                ctrl = np.arange(self.num_joints, dtype=np.int64)
                drv = np.full(self.num_joints, -1, dtype=np.int64)
                frac = np.zeros(self.num_joints, dtype=np.float32)
                sw = d["skinning_weights"].astype(np.float32)

            self.num_deform_joints = int(len(ctrl))
            has_drv = drv != -1
            driven_indices = np.nonzero(has_drv)[0].astype(np.int64)
            followed = ctrl[has_drv]
            driver = drv[has_drv]
            is_self = (driver == followed).astype(np.float32)
            twist_scales = frac[has_drv].astype(np.float32) - is_self
            output_idx = np.where(has_drv, self.num_joints + np.cumsum(has_drv, dtype=np.int64) - 1, ctrl)

            self.register_buffer("rig_control_idx", torch.from_numpy(ctrl).to(dev))
            self.register_buffer("rig_followed_idx", torch.from_numpy(followed).to(dev))
            self.register_buffer("rig_driver_idx", torch.from_numpy(driver).to(dev))
            self.register_buffer("rig_twist_scales", torch.from_numpy(twist_scales).to(dev))
            self.register_buffer("rig_output_idx", torch.from_numpy(output_idx).to(dev))
            self.register_buffer("rig_driven_count", torch.tensor(len(driven_indices), dtype=torch.long, device=dev))
            self.register_buffer("rig_skinning_weights", torch.from_numpy(sw).to(dev))  # (D, V)
            # Precompute bone axes (third column of bone_aligned_template_joint_orientations).
            self.register_buffer("bone_axes", self.bone_orientations[:, :, 2].contiguous())  # (J, 3)

    @property
    def device(self) -> torch.device:
        return self.template_vertices.device

    @staticmethod
    def _build_topo_levels(parents: list[int]) -> tuple[list[tuple[list[int], list[int], list[int]]], list[int]]:
        """Group joints by kinematic depth so each level computes in one batched GPU op.

        Returns `(levels, inv_perm)` where each level is `(child_orig, parent_orig, parent_pos_in_prev_level)`,
        and `inv_perm` restores concatenated level order back to original `0..J-1` joint order.
        """
        depths = [-1] * len(parents)
        levels: list[tuple[list[int], list[int], list[int]]] = []
        order_all: list[int] = []
        prev_pos: dict[int, int] = {}
        while len(order_all) < len(parents):
            cur = len(levels)
            c_orig, p_orig, p_prev = [], [], []
            for j, p in enumerate(parents):
                if depths[j] != -1:
                    continue
                if cur == 0 and p < 0:
                    c_orig.append(j)
                    p_orig.append(-1)
                    p_prev.append(-1)
                elif cur > 0 and p in prev_pos:
                    c_orig.append(j)
                    p_orig.append(p)
                    p_prev.append(prev_pos[p])
            if not c_orig:
                raise ValueError("Cycle detected in GNM Body joint_parent_indices")
            new_prev: dict[int, int] = {}
            for pos, j in enumerate(c_orig):
                depths[j] = cur
                new_prev[j] = pos
                order_all.append(j)
            levels.append((c_orig, p_orig, p_prev))
            prev_pos = new_prev
        inv_perm = [0] * len(parents)
        for cat_i, orig_j in enumerate(order_all):
            inv_perm[orig_j] = cat_i
        return levels, inv_perm

    @staticmethod
    def _find_head_anchors(tv: np.ndarray, groups: dict[str, np.ndarray]) -> dict[str, int]:
        def pick(gname: str, axis: int, use_max: bool) -> int:
            idx = np.nonzero(groups[gname])[0]
            return int(idx[np.argmax(tv[idx, axis]) if use_max else np.argmin(tv[idx, axis])])

        return {
            "nose": pick("nose_region", 2, True),
            "chin": pick("chin_region", 1, False),
            "left_ear": pick("ears", 0, True),
            "right_ear": pick("ears", 0, False),
        }

    def mesh_topology(self) -> mfm_render.MeshTopology:
        if self._topo_cache is None:
            self._topo_cache = mfm_render.MeshTopology(
                triangles=self._triangles_np,
                template=self._template_np,
                groups=self._groups_np,
                triangle_uvs=self._uvs_np,
            )
        return self._topo_cache

    def bone_to_world_rotations(self, r_bone: torch.Tensor) -> torch.Tensor:
        return torch.einsum("jmn,...jn->...jm", self.bone_orientations, r_bone)

    def world_to_bone_rotations(self, r_world: torch.Tensor) -> torch.Tensor:
        return torch.einsum("jnm,...jn->...jm", self.bone_orientations, r_world)

    def bind_joints(self, identity: torch.Tensor | None) -> torch.Tensor:
        """Bind-pose joint positions `(..., J, 3)` from identity `(..., I)`."""
        if identity is None:
            return self.template_joints
        return self.template_joints + torch.einsum("...i,ijn->...jn", identity, self.joint_id_basis)

    def bind_vertices(self, identity: torch.Tensor | None) -> torch.Tensor:
        """Bind-pose vertex positions `(..., V, 3)` from identity `(..., I)`."""
        if identity is None:
            return self.template_vertices
        return self.template_vertices + torch.einsum("...i,ivn->...vn", identity, self.vertex_id_basis)

    def forward_kinematics(
        self,
        identity: torch.Tensor | None,
        rotations: torch.Tensor,
        translation: torch.Tensor,
        bone_aligned: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute world transforms `(R_w, t_w)`, bind joints `j_bind`, and world-aligned rotations `r_world`."""
        r_world = self.bone_to_world_rotations(rotations) if (bone_aligned and self.rotation_frame == "bone_aligned") else rotations
        Rm = axis_angle_to_rotmat(r_world)  # (..., J, 3, 3)
        j_bind = self.bind_joints(identity)  # (..., J, 3) or (J, 3)
        # Ensure batch shape broadcasts between j_bind and rotations.
        if j_bind.ndim == 2 and r_world.ndim > 2:
            j_bind_b = j_bind.expand(*r_world.shape[:-2], self.num_joints, 3)
        else:
            j_bind_b = j_bind

        R_levels: list[torch.Tensor] = []
        t_levels: list[torch.Tensor] = []
        for li in range(self._num_levels):
            c_idx = getattr(self, f"_lvl_c_{li}")
            Rj = Rm.index_select(-3, c_idx)
            jc = j_bind_b.index_select(-2, c_idx)
            if li == 0:
                R_levels.append(Rj)
                t_levels.append(jc + translation.unsqueeze(-2))
            else:
                p_idx = getattr(self, f"_lvl_p_{li}")
                pp_idx = getattr(self, f"_lvl_pp_{li}")
                Rp = R_levels[-1].index_select(-3, pp_idx)
                tp = t_levels[-1].index_select(-2, pp_idx)
                offset = jc - j_bind_b.index_select(-2, p_idx)
                R_levels.append(torch.matmul(Rp, Rj))
                t_levels.append(tp + torch.einsum("...mn,...n->...m", Rp, offset))
        R_w = torch.cat(R_levels, dim=-3).index_select(-3, self._topo_inv_perm)  # (..., J, 3, 3)
        t_w = torch.cat(t_levels, dim=-2).index_select(-2, self._topo_inv_perm)  # (..., J, 3)
        return R_w, t_w, j_bind_b, r_world

    def deformation_transforms(
        self,
        R_w: torch.Tensor,
        t_w: torch.Tensor,
        r_world: torch.Tensor,
        j_bind: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(R_def, t_base)` for the 88-joint swing-twist rig matching Google's `deformation_joint_transforms_world`."""
        if self.rig_followed_idx.numel() == 0:
            R_def, t_def = R_w, t_w
        else:
            axes = self.bone_axes[self.rig_followed_idx]  # (K, 3)
            drv_rot = r_world.index_select(-2, self.rig_driver_idx)  # (..., K, 3)
            tw = self.rig_twist_scales * twist_angles(drv_rot, axes)  # (..., K)
            R_tw = axis_angle_to_rotmat(axes * tw.unsqueeze(-1))  # (..., K, 3, 3)
            R_fol = R_w.index_select(-3, self.rig_followed_idx)
            t_fol = t_w.index_select(-2, self.rig_followed_idx)
            R_comb = torch.cat([R_w, torch.matmul(R_fol, R_tw)], dim=-3)
            t_comb = torch.cat([t_w, t_fol], dim=-2)
            R_def = R_comb.index_select(-3, self.rig_output_idx)  # (..., D, 3, 3)
            t_def = t_comb.index_select(-2, self.rig_output_idx)  # (..., D, 3)
        j_def = j_bind.index_select(-2, self.rig_control_idx)  # (..., D, 3)
        t_base = t_def - torch.einsum("...dmn,...dn->...dm", R_def, j_def)
        return R_def, t_base

    def skin_subset_from_fk(
        self,
        vert_idx: torch.Tensor,
        R_w: torch.Tensor,
        t_w: torch.Tensor,
        r_world: torch.Tensor,
        j_bind: torch.Tensor,
        identity: torch.Tensor | None = None,
        expression: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Skin a subset of vertices `(K,)` reusing precomputed FK tensors."""
        R_def, t_base = self.deformation_transforms(R_w, t_w, r_world, j_bind)
        v = self.template_vertices.index_select(0, vert_idx)
        if identity is not None:
            v = v + torch.einsum("...i,ikn->...kn", identity, self.vertex_id_basis.index_select(1, vert_idx))
        if expression is not None:
            v = v + torch.einsum("...e,ekn->...kn", expression, self.expr_basis.index_select(1, vert_idx))
        if v.ndim == 2 and R_def.ndim > 3:
            v = v.expand(*R_def.shape[:-3], -1, 3)
        w = self.rig_skinning_weights.index_select(1, vert_idx)  # (D, K)
        Rv = torch.einsum("dk,...dmn->...kmn", w, R_def)
        tv = torch.einsum("dk,...dm->...km", w, t_base)
        return torch.einsum("...kmn,...kn->...km", Rv, v) + tv

    def evaluate_subset_vertices(
        self,
        vert_idx: torch.Tensor,
        identity: torch.Tensor | None,
        expression: torch.Tensor | None,
        rotations: torch.Tensor,
        translation: torch.Tensor,
        bone_aligned: bool = True,
    ) -> torch.Tensor:
        """Skin only a subset of vertices `(K,)` — cheap for anchor/tip losses during fitting."""
        R_w, t_w, j_bind, r_world = self.forward_kinematics(identity, rotations, translation, bone_aligned=bone_aligned)
        return self.skin_subset_from_fk(vert_idx, R_w, t_w, r_world, j_bind, identity=identity, expression=expression)

    @torch.no_grad()
    def skin_vertices(
        self,
        identity: torch.Tensor | None,
        expression: torch.Tensor | None,
        rotations: torch.Tensor,
        translation: torch.Tensor,
        bone_aligned: bool = True,
        chunk_size: int = 32,
    ) -> torch.Tensor:
        """Evaluate full `(T, 37105, 3)` vertices in chunks via matmul to keep peak VRAM small."""
        T = rotations.shape[0]
        dev = self.device
        idn = identity.to(dev, dtype=torch.float32) if identity is not None else None
        if idn is not None and idn.ndim == 1:
            bind_base = self.bind_vertices(idn)  # (V, 3)
            idn_fk = idn.unsqueeze(0)
        else:
            bind_base = None
            idn_fk = idn
        out = torch.empty((T, self.num_vertices, 3), dtype=torch.float32, device="cpu")
        sw = self.rig_skinning_weights  # (D, V)
        for s in range(0, T, chunk_size):
            e = min(T, s + chunk_size)
            rot_c = rotations[s:e].to(dev, dtype=torch.float32)
            tr_c = translation[s:e].to(dev, dtype=torch.float32)
            expr_c = expression[s:e].to(dev, dtype=torch.float32) if expression is not None else None
            id_c = idn[s:e] if (idn is not None and idn.ndim == 2) else idn_fk
            if bind_base is not None:
                v = bind_base.unsqueeze(0).expand(e - s, -1, -1)
            else:
                v = self.bind_vertices(id_c)
            if expr_c is not None:
                # Flatten (E, V*3) for fast cuBLAS GEMM.
                v = v + (expr_c @ self.expr_basis.reshape(self.expression_dim, -1)).reshape(e - s, self.num_vertices, 3)
            R_w, t_w, j_bind, r_world = self.forward_kinematics(id_c, rot_c, tr_c, bone_aligned=bone_aligned)
            R_def, t_base = self.deformation_transforms(R_w, t_w, r_world, j_bind)
            # Blend 12 affine entries per vertex via one fast matmul: (B, 12, D) @ (D, V) -> (B, 12, V)
            aff = torch.cat([R_def.reshape(e - s, self.num_deform_joints, 9), t_base], dim=-1)  # (B, D, 12)
            aff_v = torch.matmul(aff.transpose(1, 2), sw).transpose(1, 2)  # (B, V, 12)
            Rv = aff_v[..., :9].reshape(e - s, self.num_vertices, 3, 3)
            tv = aff_v[..., 9:]
            posed = torch.einsum("bvmn,bvn->bvm", Rv, v) + tv
            out[s:e] = posed.cpu()
        return out


def load_gnm_body(cache_root: Path, device: torch.device | str | None = None) -> GNMBodyTorch:
    path = ensure_gnm_body_npz(cache_root)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    key = (str(path), str(torch.device(device)))
    with _CACHE_LOCK:
        m = _MODEL_CACHE.get(key)
        if m is None:
            m = GNMBodyTorch(path, device=device)
            _MODEL_CACHE[key] = m
    return m


# --------------------------------------------------------------------------------------------- SAM 3D Body inference

def sam3d_body_choices() -> list[str]:
    """List SAM 3D Body checkpoints in `models/detection`, putting the standard dinov3 bf16 checkpoint first."""
    try:
        import folder_paths
        names = [n for n in folder_paths.get_filename_list("detection") if "sam" in n.lower() and "body" in n.lower()]
    except Exception:
        names = []
    names.sort(key=lambda n: (0 if n.endswith(DEFAULT_SAM3D_MODEL) else 1, n.lower()))
    return names if names else [DEFAULT_SAM3D_MODEL]


def _masks_to_sam3d_inputs(masks: np.ndarray, pad_frac: float = 0.12, expand_bottom_edge: bool = False):
    """masks: uint8/bool `(P, T, H, W)` -> `(per_frame_bboxes, per_frame_masks)` for `run_batched_frames`."""
    P, T, H, W = masks.shape
    bboxes_out, masks_out = [], []
    for t in range(T):
        boxes, mlist = [], []
        for p in range(P):
            m = masks[p, t] > 0
            if not m.any():
                continue
            ys, xs = np.nonzero(m)
            x0, x1 = float(xs.min()), float(xs.max() + 1)
            y0, y1 = float(ys.min()), float(ys.max() + 1)
            pw, ph = (x1 - x0) * pad_frac, (y1 - y0) * pad_frac
            x0, y0 = max(0.0, x0 - pw), max(0.0, y0 - ph)
            x1, y1 = min(float(W), x1 + pw), min(float(H), y1 + ph)
            if expand_bottom_edge and y1 >= 0.90 * H:
                y1 = float(H)
            boxes.append([x0, y0, x1, y1])
            mlist.append(torch.from_numpy(m.astype(np.uint8)))
        if boxes:
            bboxes_out.append(torch.tensor(boxes, dtype=torch.float32))
            masks_out.append(torch.stack(mlist, dim=0))
        else:
            bboxes_out.append(torch.zeros((0, 4), dtype=torch.float32))
            masks_out.append(torch.zeros((0, H, W), dtype=torch.uint8))
    return bboxes_out, masks_out


def run_sam3d_body(
    frames_u8: np.ndarray,
    masks: np.ndarray | None = None,
    model_file: str | None = None,
    run_hand_refinement: bool = True,
    batch_size: int = 32,
    progress=None,
) -> dict:
    """Run ComfyUI's built-in SAM 3D Body on uint8 `(T, H, W, 3)` frames and return `mhr_pose_data`."""
    model_file = model_file or sam3d_body_choices()[0]
    T, H, W = frames_u8.shape[:3]
    single_nomask = bool(masks is not None and masks.shape[0] == 1)
    h = hashlib.blake2b(digest_size=16)
    h.update(f"sam3d_{model_file}_{run_hand_refinement}_{single_nomask}_{T}_{H}_{W}".encode())
    h.update(np.ascontiguousarray(frames_u8[::max(1, T // 8), ::8, ::8]).tobytes())
    if masks is not None:
        h.update(np.ascontiguousarray(masks[:, ::max(1, T // 8), ::8, ::8]).tobytes())
    ck = h.hexdigest()
    if ck in _SAM3D_MEM_CACHE:
        return _SAM3D_MEM_CACHE[ck]

    import comfy.model_management as mm
    from comfy_extras.nodes_sam3d_body import SAM3DBody_Loader
    from comfy_extras.sam3d_body.utils import compute_canonical_colors, run_batched_frames

    if progress:
        progress(0.05)
    print(f"[MFM] Running built-in SAM 3D Body ({model_file}, hand_refine={run_hand_refinement}) on {T} frames at {W}x{H}...", flush=True)
    patcher = SAM3DBody_Loader.execute(model_file).args[0]
    inner = patcher.model
    try:
        if masks is not None and masks.shape[0] == 1:
            # For 1 person, pass a generously padded bbox WITHOUT a tight SAM2 binary mask so
            # foreground objects (e.g. microphones) never erase a raised hand from the crop.
            per_frame_bboxes, _ = _masks_to_sam3d_inputs(masks, pad_frac=0.25, expand_bottom_edge=True)
            per_frame_masks = None
        elif masks is not None and masks.shape[0] > 1:
            per_frame_bboxes, per_frame_masks = _masks_to_sam3d_inputs(masks, pad_frac=0.12)
        else:
            full = torch.tensor([[0.0, 0.0, float(W), float(H)]], dtype=torch.float32)
            per_frame_bboxes = [full.clone() for _ in range(T)]
            per_frame_masks = None

        frames_rgb = [torch.from_numpy(frames_u8[t]) if per_frame_bboxes[t].shape[0] > 0 else None for t in range(T)]
        frames_by_count: dict[int, list[int]] = {}
        for t, fr in enumerate(frames_rgb):
            c = int(per_frame_bboxes[t].shape[0])
            if fr is not None and c > 0:
                frames_by_count.setdefault(c, []).append(t)

        max_chunk = max(
            (min(len(idxs), max(1, int(batch_size) // c)) * c for c, idxs in frames_by_count.items()),
            default=1,
        )
        mem_req = inner.memory_used_forward(max_chunk, bool(run_hand_refinement))
        mm.load_models_gpu([patcher], memory_required=mem_req)
        inference_type = "full" if run_hand_refinement else "body"
        frames_out: list[list[dict]] = [[] for _ in range(T)]
        done = 0
        for idxs in frames_by_count.values():
            g_frames = [frames_rgb[i] for i in idxs]
            g_boxes = [per_frame_bboxes[i] for i in idxs]
            g_masks = None if per_frame_masks is None else [per_frame_masks[i] for i in idxs]
            g_out = run_batched_frames(
                inner, g_frames, g_boxes, g_masks,
                inner.image_size, inference_type,
                cam_int=None, pbar=None, crops_per_chunk=int(batch_size),
            )
            for i, out in zip(idxs, g_out):
                frames_out[i] = out
            done += len(idxs)
            if progress:
                progress(0.05 + 0.90 * done / max(1, T))

        mhr_pose_data = {
            "frames": frames_out,
            "faces": inner.head_pose.faces_np(),
            "image_size": (int(H), int(W)),
            "canonical_colors": compute_canonical_colors(inner),
        }
        _SAM3D_MEM_CACHE[ck] = mhr_pose_data
        while len(_SAM3D_MEM_CACHE) > 2:
            _SAM3D_MEM_CACHE.pop(next(iter(_SAM3D_MEM_CACHE)))
        return mhr_pose_data
    finally:
        try:
            mm.unload_model_and_clones(patcher)
        except Exception:
            pass
        mm.soft_empty_cache()


# ---------------------------------------------------------------------------------------------------- track matching

def match_mhr_tracks(
    pose_data: dict,
    heads: list[np.ndarray],
    fx_head: float,
    W: int,
    H: int,
    max_dist: float = 0.16,
) -> list[dict]:
    """Match SAM 3D Body detections to each GNM Head track, returning camera-space MHR70 keypoints & body verts."""
    canon = pose_data.get("canonical_colors") or {}
    hmask = np.asarray(canon["head_mask"], bool) if canon.get("head_mask") is not None else None
    Hm, Wm = pose_data["image_size"]
    if abs(Wm / Hm - W / H) > 0.03:
        raise ValueError(f"MFM GNM Body: SAM 3D Body ran on {Wm}x{Hm} but work size is {W}x{H}; use the same video.")
    k_scale = W / float(Wm)
    frames = pose_data["frames"]
    T = min(len(frames), len(heads[0])) if heads else len(frames)
    n_v = int(np.asarray(pose_data["faces"]).max()) + 1
    tracks = [
        {
            "body_verts": np.zeros((T, n_v, 3), np.float32),
            "kp3d": np.zeros((T, 70, 3), np.float32),
            "kp2d": np.zeros((T, 70, 2), np.float32),
            "focal": np.full(T, float(fx_head), np.float32),
            "valid": np.zeros(T, bool),
            "head_mask": hmask,
        }
        for _ in heads
    ]

    def proj(c, f):
        return np.array([W * 0.5 + f * c[0] / max(c[2], 1e-4), H * 0.5 + f * c[1] / max(c[2], 1e-4)])

    for t in range(T):
        dets = []
        for p in frames[t] or []:
            cam_t = np.asarray(p["pred_cam_t"], np.float32).reshape(3)
            bv = np.asarray(p["pred_vertices"], np.float32).reshape(-1, 3) + cam_t
            kp3 = np.asarray(p["pred_keypoints_3d"], np.float32).reshape(70, 3) + cam_t
            kp2 = np.asarray(p["pred_keypoints_2d"], np.float32).reshape(70, 2) * k_scale
            f = float(np.asarray(p.get("focal_length", 5000.0)).reshape(-1)[0]) * k_scale
            hc = bv[hmask].mean(0) if hmask is not None else kp3[[0, 1, 2, 3, 4]].mean(0)
            dets.append((bv, kp3, kp2, f, proj(hc, f)))
        targets = []
        for j, h in enumerate(heads):
            hv = h[t]
            if np.ptp(hv, axis=0).max() < 1e-6:
                continue
            targets.append((j, proj(hv.mean(0), fx_head)))
        if len(targets) == 1 and len(dets) == 1:
            j = targets[0][0]
            bv, kp3, kp2, f, _ = dets[0]
            tr = tracks[j]
            tr["body_verts"][t], tr["kp3d"][t], tr["kp2d"][t], tr["focal"][t], tr["valid"][t] = bv, kp3, kp2, f, True
        else:
            pairs = sorted((float(np.linalg.norm(c - pc)), j, i) for j, c in targets for i, (_, _, _, _, pc) in enumerate(dets))
            used_h, used_d = set(), set()
            for dist, j, i in pairs:
                if j in used_h or i in used_d or dist > max_dist * W:
                    continue
                used_h.add(j)
                used_d.add(i)
                bv, kp3, kp2, f, _ = dets[i]
                tr = tracks[j]
                tr["body_verts"][t], tr["kp3d"][t], tr["kp2d"][t], tr["focal"][t], tr["valid"][t] = bv, kp3, kp2, f, True

    # Hold nearest valid frame on undetected gaps so FK/smoothing stays continuous.
    for tr in tracks:
        valid = tr["valid"]
        if valid.any() and not valid.all():
            idx = np.where(valid)[0]
            for t in np.where(~valid)[0]:
                j = idx[np.argmin(np.abs(idx - t))]
                tr["body_verts"][t] = tr["body_verts"][j]
                tr["kp3d"][t] = tr["kp3d"][j]
                tr["kp2d"][t] = tr["kp2d"][j]
                tr["focal"][t] = tr["focal"][j]
    return tracks


# ---------------------------------------------------------------------------------------------------- PyTorch fitter

def _kabsch_rotmat(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Proper SO(3) rotation R minimizing ||R @ src[i] - dst[i]||^2 (centered)."""
    sc = src - src.mean(0, keepdims=True)
    dc = dst - dst.mean(0, keepdims=True)
    H = sc.T @ dc
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    return R


def _extract_head_anchors(head_verts: np.ndarray, head_topo: mfm_render.MeshTopology) -> dict[str, np.ndarray]:
    """Compute per-frame 3D anchor positions `(T, 3)` from camera-aligned GNM Head vertices."""
    tv = head_topo.template
    g = head_topo.groups

    def pick(gname: str, axis: int, use_max: bool) -> int:
        idx = np.nonzero(g[gname])[0]
        return int(idx[np.argmax(tv[idx, axis]) if use_max else np.argmin(tv[idx, axis])])

    return {
        "nose": head_verts[:, pick("nose_region", 2, True)],
        "chin": head_verts[:, pick("chin_region", 1, False)],
        "left_ear": head_verts[:, pick("ears", 0, True)],
        "right_ear": head_verts[:, pick("ears", 0, False)],
        "left_eye": head_verts[:, g["left_eye"]].mean(axis=1),
        "right_eye": head_verts[:, g["right_eye"]].mean(axis=1),
    }


def _soft_range(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return F.relu(x - hi).pow(2) + F.relu(lo - x).pow(2)


def _compute_arm_hand_visibility(
    kp2d_np: np.ndarray,
    W: int,
    H: int,
    hands_mode: str = "full",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-frame soft visibility in `[0, 1]` for `(r_hand, l_hand, r_elbow, l_elbow)`.

    In `auto` mode, when an elbow is below the bottom frame edge (tight bust/podcast close-ups),
    SAM 3D Body hallucinates folded hands hovering near `y in [0.86*H, 1.05*H]`. We ramp those
    down smoothly toward 0 while keeping clearly raised hands (`y <= 0.82*H`) at 1.
    """
    T = len(kp2d_np)
    if hands_mode == "full":
        ones = np.ones(T, dtype=np.float32)
        return ones, ones.copy(), ones.copy(), ones.copy()
    if hands_mode == "relaxed_down":
        zeros = np.zeros(T, dtype=np.float32)
        return zeros, zeros.copy(), zeros.copy(), zeros.copy()

    def _side_vis(elbow_idx: int, wrist_idx: int, mcp_idxs: list[int]) -> tuple[np.ndarray, np.ndarray]:
        palm_idxs = [wrist_idx, *mcp_idxs]
        x_c = np.median(kp2d_np[:, palm_idxs, 0], axis=1)
        y_c = np.median(kp2d_np[:, palm_idxs, 1], axis=1)
        ex = kp2d_np[:, elbow_idx, 0]
        ey = kp2d_np[:, elbow_idx, 1]

        x_vis = np.clip(np.minimum(x_c, W - x_c) / max(0.04 * W, 1.0), 0.0, 1.0)
        y_top_vis = np.clip(y_c / max(0.03 * H, 1.0), 0.0, 1.0)
        elbow_vis = (
            np.clip((1.00 * H - ey) / max(0.08 * H, 1.0), 0.0, 1.0)
            * np.clip((np.minimum(ex, W - ex) + 0.04 * W) / max(0.08 * W, 1.0), 0.0, 1.0)
        )
        wide_y_vis = np.clip((1.02 * H - y_c) / max(0.06 * H, 1.0), 0.0, 1.0)
        close_y_vis = np.clip((0.91 * H - y_c) / max(0.09 * H, 1.0), 0.0, 1.0)
        y_bot_vis = elbow_vis * wide_y_vis + (1.0 - elbow_vis) * close_y_vis
        hand_vis = (x_vis * y_top_vis * y_bot_vis).astype(np.float32)
        elbow_vis = elbow_vis.astype(np.float32)
        if T >= 3:
            padded = np.pad(hand_vis, 1, mode="edge")
            hand_vis = ((padded[:-2] + padded[1:-1] + padded[2:]) / 3.0).astype(np.float32)
        return hand_vis, elbow_vis

    r_h, r_e = _side_vis(8, 41, [24, 28, 32, 36, 40])
    l_h, l_e = _side_vis(7, 62, [45, 49, 53, 57, 61])
    return r_h, l_h, r_e, l_e


def fit_gnm_body(
    body_model: GNMBodyTorch,
    mhr_track: dict,
    W: int,
    H: int,
    head_npz_path: str | None = None,
    head_verts_cam: np.ndarray | None = None,
    head_topo: mfm_render.MeshTopology | None = None,
    fit_steps: int = 80,
    identity_mode: str = "original",
    prior_std: float = 0.80,
    prior_seed: int = 42,
    expression_scale: float = 1.0,
    hands_mode: str = "full",
    progress=None,
) -> tuple[np.ndarray, dict]:
    """Fit GNM v4 Body (skeleton + 64 joints + translation + 383 facial expressions) in PyTorch.

    Returns `(vertices_cam (T, 37105, 3) float32, params_dict)`.
    """
    dev = body_model.device
    kp3d_np = mhr_track["kp3d"].astype(np.float32)  # (T, 70, 3) OpenCV camera space
    kp2d_np = mhr_track["kp2d"].astype(np.float32)  # (T, 70, 2) pixels at W x H
    focal_np = mhr_track["focal"].astype(np.float32)  # (T,)
    valid_np = mhr_track["valid"].astype(bool)
    body_verts_np = mhr_track["body_verts"]
    hmask = mhr_track.get("head_mask")
    T = len(kp3d_np)

    hands_mode = str(hands_mode or "full")
    r_hvis_np, l_hvis_np, r_evis_np, l_evis_np = _compute_arm_hand_visibility(kp2d_np, W, H, hands_mode=hands_mode)

    # Load GNM Head expressions, eye rotations, and optional 3D face anchors aligned to body camera.
    expr_np = np.zeros((T, body_model.expression_dim), dtype=np.float32)
    head_present = np.zeros(T, dtype=bool)
    eye_l_world = np.zeros((T, 3), dtype=np.float32)
    eye_r_world = np.zeros((T, 3), dtype=np.float32)
    head_anchors_np: dict[str, np.ndarray] | None = None
    fx_head = float(focal_np[0])
    if head_npz_path is not None and os.path.exists(head_npz_path):
        hd = np.load(head_npz_path)
        Th = min(T, int(hd["expression_pca"].shape[0]))
        eh = hd["expression_pca"][:Th].astype(np.float32)
        E_use = min(eh.shape[1], body_model.expression_dim)
        expr_np[:Th, :E_use] = eh[:, :E_use] * float(expression_scale)
        if "present" in hd.files:
            head_present[:Th] = hd["present"][:Th].astype(bool)
        else:
            head_present[:Th] = True
        if "rotations" in hd.files and hd["rotations"].shape[1] >= 4:
            eye_l_world[:Th] = hd["rotations"][:Th, 2].astype(np.float32)
            eye_r_world[:Th] = hd["rotations"][:Th, 3].astype(np.float32)
        if "intrinsics" in hd.files:
            fx_head = float(hd["intrinsics"][0, 0])

    if head_verts_cam is not None and head_topo is not None and hmask is not None and valid_np.any():
        Th = min(T, len(head_verts_cam))
        aligned_head = mhr_body.head_into_body_camera(head_verts_cam[:Th], fx_head, body_verts_np[:Th], focal_np[:Th], hmask)
        head_anchors_np = _extract_head_anchors(aligned_head, head_topo)
        if head_present[:Th].any():
            non_zero = np.ptp(head_verts_cam[:Th], axis=1).max(axis=1) > 1e-6
            head_present[:Th] &= non_zero

    # Build joint/keypoint index tensors.
    jidx = body_model.joint_index
    mhr_idx_list, gnm_j_list, w_list = [], [], []
    for mi, gname, w in _BODY_JOINT_PAIRS:
        mhr_idx_list.append(mi)
        gnm_j_list.append(jidx[gname])
        w_list.append(w)
    for mi, gname in _HAND_MHR_R + _HAND_MHR_L:
        mhr_idx_list.append(mi)
        gnm_j_list.append(jidx[gname])
        w_list.append(0.35)

    r_hand_mhr_set = {41, *(mi for mi, _ in _HAND_MHR_R)}
    l_hand_mhr_set = {62, *(mi for mi, _ in _HAND_MHR_L)}
    r_hand_pair_pos = [p for p, mi in enumerate(mhr_idx_list) if mi in r_hand_mhr_set]
    l_hand_pair_pos = [p for p, mi in enumerate(mhr_idx_list) if mi in l_hand_mhr_set]
    r_elbow_pair_pos = mhr_idx_list.index(8)
    l_elbow_pair_pos = mhr_idx_list.index(7)

    # Finger anatomical & palm/segment index lists.
    four_fingers = ("index", "middle", "ring", "pinky")
    all_fingers = ("thumb", *four_fingers)
    finger_mcp_idx = [jidx[f"{s}_hand_{f}_1"] for s in ("right", "left") for f in four_fingers]
    finger_pip_idx = [jidx[f"{s}_hand_{f}_2"] for s in ("right", "left") for f in four_fingers]
    finger_dip_idx = [jidx[f"{s}_hand_{f}_3"] for s in ("right", "left") for f in four_fingers]
    thumb_1_idx = [jidx["right_hand_thumb_1"], jidx["left_hand_thumb_1"]]
    thumb_2_idx = [jidx["right_hand_thumb_2"], jidx["left_hand_thumb_2"]]
    thumb_3_idx = [jidx["right_hand_thumb_3"], jidx["left_hand_thumb_3"]]
    leaf_tip_idx = [jidx[f"{s}_hand_{f}_4"] for s in ("right", "left") for f in all_fingers]
    r_finger_ctrl_idx = [jidx[f"right_hand_{f}_{k}"] for f in all_fingers for k in (1, 2, 3)]
    l_finger_ctrl_idx = [jidx[f"left_hand_{f}_{k}"] for f in all_fingers for k in (1, 2, 3)]
    elbows_idx = [jidx["right_elbow"], jidx["left_elbow"]]
    wrists_idx = [jidx["right_hand"], jidx["left_hand"]]

    def _hand_geo_indices(pairs: tuple[tuple[int, str], ...], wrist_mhr: int, wrist_gnm_name: str):
        by_name = {gn: mi for mi, gn in pairs}
        side = "right" if wrist_gnm_name.startswith("right") else "left"
        gnm_mcp = [jidx[f"{side}_hand_{f}_1"] for f in all_fingers]
        mhr_mcp = [by_name[f"{side}_hand_{f}_1"] for f in all_fingers]
        gnm_seg_p, gnm_seg_c, mhr_seg_p, mhr_seg_c = [], [], [], []
        for f in all_fingers:
            for k in (1, 2, 3):
                pn, cn = f"{side}_hand_{f}_{k}", f"{side}_hand_{f}_{k + 1}"
                gnm_seg_p.append(jidx[pn])
                gnm_seg_c.append(jidx[cn])
                mhr_seg_p.append(by_name[pn])
                mhr_seg_c.append(by_name[cn])
        return jidx[wrist_gnm_name], wrist_mhr, gnm_mcp, mhr_mcp, gnm_seg_p, gnm_seg_c, mhr_seg_p, mhr_seg_c

    r_geo = _hand_geo_indices(_HAND_MHR_R, 41, "right_hand")
    l_geo = _hand_geo_indices(_HAND_MHR_L, 62, "left_hand")

    # ComfyUI executes nodes inside `torch.inference_mode()`; opt out so autograd works cleanly.
    with torch.inference_mode(False), torch.enable_grad():
        mhr_idx_t = torch.tensor(mhr_idx_list, dtype=torch.long, device=dev)
        gnm_j_t = torch.tensor(gnm_j_list, dtype=torch.long, device=dev)
        pair_w = torch.tensor(w_list, dtype=torch.float32, device=dev)  # (P,)

        r_hvis_t = torch.from_numpy(r_hvis_np).to(dev)
        l_hvis_t = torch.from_numpy(l_hvis_np).to(dev)
        r_evis_t = torch.from_numpy(r_evis_np).to(dev)
        l_evis_t = torch.from_numpy(l_evis_np).to(dev)

        finger_mcp_t = torch.tensor(finger_mcp_idx, dtype=torch.long, device=dev)
        finger_pip_t = torch.tensor(finger_pip_idx, dtype=torch.long, device=dev)
        finger_dip_t = torch.tensor(finger_dip_idx, dtype=torch.long, device=dev)
        thumb_1_t = torch.tensor(thumb_1_idx, dtype=torch.long, device=dev)
        thumb_2_t = torch.tensor(thumb_2_idx, dtype=torch.long, device=dev)
        thumb_3_t = torch.tensor(thumb_3_idx, dtype=torch.long, device=dev)
        no_twist_t = torch.tensor(finger_mcp_idx + finger_pip_idx + finger_dip_idx + thumb_2_idx + thumb_3_idx, dtype=torch.long, device=dev)
        hinge_no_x_t = torch.tensor(finger_pip_idx + finger_dip_idx, dtype=torch.long, device=dev)
        r_finger_ctrl_t = torch.tensor(r_finger_ctrl_idx, dtype=torch.long, device=dev)
        l_finger_ctrl_t = torch.tensor(l_finger_ctrl_idx, dtype=torch.long, device=dev)
        elbows_t = torch.tensor(elbows_idx, dtype=torch.long, device=dev)
        wrists_t = torch.tensor(wrists_idx, dtype=torch.long, device=dev)

        # Toe targets (midpoint of big toe & small toe in MHR70).
        l_toe_target = torch.from_numpy(0.5 * (kp3d_np[:, 15] + kp3d_np[:, 16])).to(dev)
        r_toe_target = torch.from_numpy(0.5 * (kp3d_np[:, 18] + kp3d_np[:, 19])).to(dev)
        l_toe_j, r_toe_j = jidx["left_toe_base"], jidx["right_toe_base"]

        # Torso Procrustes initialization (maps GNM Body +Y-up/+Z-forward cleanly into OpenCV +Y-down/+Z-depth).
        j_tmpl_np = body_model.template_joints.detach().cpu().numpy()
        hips_i = jidx["hips"]
        r_arm_j, l_arm_j = jidx["right_arm"], jidx["left_arm"]
        r_elbow_j, l_elbow_j = jidx["right_elbow"], jidx["left_elbow"]
        r_hand_j, l_hand_j = jidx["right_hand"], jidx["left_hand"]
        src_torso = j_tmpl_np[[jidx["hips"], jidx["neck"], l_arm_j, r_arm_j, jidx["left_leg"], jidx["right_leg"]]]
        init_R_world = np.zeros((T, body_model.num_joints, 3), dtype=np.float32)
        init_trans = np.zeros((T, 3), dtype=np.float32)
        for t in range(T):
            hips_t = 0.5 * (kp3d_np[t, 9] + kp3d_np[t, 10])
            dst_torso = np.stack([
                hips_t,
                kp3d_np[t, 69],
                kp3d_np[t, 5],
                kp3d_np[t, 6],
                kp3d_np[t, 9],
                kp3d_np[t, 10],
            ], axis=0)
            R0 = _kabsch_rotmat(src_torso, dst_torso)
            init_R_world[t, hips_i] = rotmat_to_axis_angle(torch.from_numpy(R0.astype(np.float32))).numpy()
            init_trans[t] = hips_t - j_tmpl_np[hips_i]

        # Set initialized eye rotations (world-aligned -> bone-aligned).
        init_R_world[:, jidx["left_eye"]] = eye_l_world
        init_R_world[:, jidx["right_eye"]] = eye_r_world
        init_R_bone = body_model.world_to_bone_rotations(torch.from_numpy(init_R_world).to(dev)).clone()
        # Relaxed arms-down initialization when a hand is off-screen / relaxed.
        init_R_bone[:, r_arm_j, 0] = 0.68 * (1.0 - r_hvis_t)
        init_R_bone[:, l_arm_j, 0] = 0.68 * (1.0 - l_hvis_t)
        init_R_bone[:, leaf_tip_idx, :] = 0.0

        # Parameters to optimize (fresh non-inference leaf tensors).
        z_skel = torch.zeros(body_model.skeletal_pca_mapping.shape[0], dtype=torch.float32, device=dev, requires_grad=True)
        rot_opt = init_R_bone.detach().clone().requires_grad_(True)
        trans_opt = torch.tensor(init_trans, dtype=torch.float32, device=dev, requires_grad=True)

        # Fixed mask keeps eye rotations locked to GNM Head and leaf tip joints (*_4, sw_sum=0) at 0.
        eye_mask = torch.zeros((1, body_model.num_joints, 1), dtype=torch.float32, device=dev)
        eye_mask[0, jidx["left_eye"], 0] = 1.0
        eye_mask[0, jidx["right_eye"], 0] = 1.0
        eye_mask[0, leaf_tip_idx, 0] = 1.0
        eye_rot_fixed = init_R_bone.detach().clone()
        eye_rot_fixed[:, leaf_tip_idx, :] = 0.0

        relaxed_arm_target = torch.tensor([0.68, 0.0, 0.0], dtype=torch.float32, device=dev)

        # Targets on GPU.
        kp3d_t = torch.from_numpy(kp3d_np).to(dev)
        kp2d_t = torch.from_numpy(kp2d_np).to(dev)
        focal_t = torch.from_numpy(focal_np).to(dev)
        valid_t = torch.from_numpy(valid_np.astype(np.float32)).to(dev)  # (T,)
        kp3d_sel = kp3d_t.index_select(1, mhr_idx_t)  # (T, P, 3)
        kp2d_sel = kp2d_t.index_select(1, mhr_idx_t)  # (T, P, 2)
        wh_norm = float(max(W, H))

        # Per-frame, per-pair weights (dim off-screen / border-hallucinated hands & elbows).
        pair_w_t = pair_w[None, :] * valid_t[:, None]  # (T, P)
        pair_w_t[:, r_hand_pair_pos] = pair_w_t[:, r_hand_pair_pos] * r_hvis_t[:, None]
        pair_w_t[:, l_hand_pair_pos] = pair_w_t[:, l_hand_pair_pos] * l_hvis_t[:, None]
        r_e_scale = torch.maximum(r_evis_t, r_hvis_t)
        l_e_scale = torch.maximum(l_evis_t, l_hvis_t)
        if hands_mode == "full":
            r_e_scale = torch.clamp(r_e_scale, min=0.15)
            l_e_scale = torch.clamp(l_e_scale, min=0.15)
        elif hands_mode == "relaxed_down":
            r_e_scale = torch.zeros_like(r_e_scale)
            l_e_scale = torch.zeros_like(l_e_scale)
        else:
            r_e_scale = torch.clamp(r_e_scale, min=0.25)
            l_e_scale = torch.clamp(l_e_scale, min=0.25)
        pair_w_t[:, r_elbow_pair_pos] = pair_w_t[:, r_elbow_pair_pos] * r_e_scale
        pair_w_t[:, l_elbow_pair_pos] = pair_w_t[:, l_elbow_pair_pos] * l_e_scale
        pair_w_sum = torch.clamp(pair_w_t.sum(), min=1.0)

        # In-frame mask for 2D reprojection so off-screen limbs never distort visible alignment.
        in_frame_2d = (
            (kp2d_sel[..., 0] >= -0.05 * W)
            & (kp2d_sel[..., 0] <= 1.05 * W)
            & (kp2d_sel[..., 1] >= -0.05 * H)
            & (kp2d_sel[..., 1] <= 1.05 * H)
        ).float()
        w_row_2d = pair_w_t * in_frame_2d
        w_row_2d_sum = torch.clamp(w_row_2d.sum(), min=1.0)

        # Precompute palm-relative vectors & unit finger bone directions for both hands.
        def _prep_hand_targets(geo, hvis_t):
            gw, mw, gm, mm, gsp, gsc, msp, msc = geo
            gm_t = torch.tensor(gm, dtype=torch.long, device=dev)
            mm_t = torch.tensor(mm, dtype=torch.long, device=dev)
            gsp_t = torch.tensor(gsp, dtype=torch.long, device=dev)
            gsc_t = torch.tensor(gsc, dtype=torch.long, device=dev)
            msp_t = torch.tensor(msp, dtype=torch.long, device=dev)
            msc_t = torch.tensor(msc, dtype=torch.long, device=dev)
            tgt_palm = kp3d_t.index_select(1, mm_t) - kp3d_t[:, mw : mw + 1]
            tgt_dir = F.normalize(kp3d_t.index_select(1, msc_t) - kp3d_t.index_select(1, msp_t), dim=-1, eps=1e-6)
            hw = hvis_t * valid_t
            return gw, gm_t, gsp_t, gsc_t, tgt_palm, tgt_dir, hw, torch.clamp(hw.sum(), min=1.0), bool((hw > 0).any().item())

        r_hand_tgt = _prep_hand_targets(r_geo, r_hvis_t)
        l_hand_tgt = _prep_hand_targets(l_geo, l_hvis_t)

        # Detect shot cuts from hip jumps so temporal smoothing never drags across cuts.
        if T > 1:
            hips_all = 0.5 * (kp3d_np[:, 9] + kp3d_np[:, 10])
            jump = np.linalg.norm(hips_all[1:] - hips_all[:-1], axis=-1)
            cont_1 = torch.from_numpy(((jump < 0.35) & valid_np[1:] & valid_np[:-1]).astype(np.float32)).to(dev)
        else:
            cont_1 = None

        # Optional head anchor tensors (locks GNM Body head directly to GNM Head pose).
        anchor_vert_idx_t = None
        anchor_targets_t = None
        head_valid_t = None
        eye_l_j, eye_r_j = jidx["left_eye"], jidx["right_eye"]
        if head_anchors_np is not None and head_present[: len(head_anchors_np["nose"])].any():
            Th = len(head_anchors_np["nose"])
            names = ("nose", "chin", "left_ear", "right_ear")
            anchor_vert_idx_t = torch.tensor([body_model.anchor_verts[n] for n in names], dtype=torch.long, device=dev)
            anchor_targets_t = torch.from_numpy(np.stack([head_anchors_np[n] for n in names], axis=1).astype(np.float32)).to(dev)
            eye_targets_t = torch.from_numpy(np.stack([head_anchors_np["left_eye"], head_anchors_np["right_eye"]], axis=1).astype(np.float32)).to(dev)
            head_valid_t = torch.from_numpy((head_present[:Th] & valid_np[:Th]).astype(np.float32)).to(dev)
            expr_t = torch.from_numpy(expr_np[:Th]).to(dev)
        else:
            eye_targets_t = None
            expr_t = None

        # Hinge/twist regularization indices (non-root joints; arms handled separately so relaxed arms never pull back toward A-pose).
        skip_reg = {hips_i, eye_l_j, eye_r_j, r_arm_j, l_arm_j, *leaf_tip_idx}
        non_root_idx = [i for i in range(body_model.num_joints) if i not in skip_reg]
        non_root_t = torch.tensor(non_root_idx, dtype=torch.long, device=dev)
        hand_set = {jidx[n] for _, n in _HAND_MHR_R + _HAND_MHR_L}
        pose_w_np = np.array([0.002 if i in hand_set else 0.008 for i in non_root_idx], dtype=np.float32)
        pose_w_t = torch.from_numpy(pose_w_np).to(dev)[None, :, None]

        steps = max(20, int(fit_steps))
        stage2_start = int(0.40 * steps)
        opt = torch.optim.Adam([
            {"params": [rot_opt], "lr": 0.06},
            {"params": [trans_opt], "lr": 0.03},
            {"params": [z_skel], "lr": 0.02},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.005)
        cx, cy = W * 0.5, H * 0.5

        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            rot_eff = rot_opt * (1.0 - eye_mask) + eye_rot_fixed * eye_mask
            id_fit = torch.zeros(body_model.identity_dim, dtype=torch.float32, device=dev)
            id_fit = id_fit.index_put((body_model.skel_idx_t,), z_skel @ body_model.skeletal_pca_mapping)

            R_w, t_w, j_bind, r_world = body_model.forward_kinematics(id_fit.unsqueeze(0), rot_eff, trans_opt, bone_aligned=True)
            pred_j = t_w.index_select(1, gnm_j_t)  # (T, P, 3)

            # 1. 3D keypoint loss (body + hands + ankles, gated by per-frame visibility).
            diff3 = F.smooth_l1_loss(pred_j, kp3d_sel, beta=0.03, reduction="none").mean(dim=-1)  # (T, P)
            loss_3d = (diff3 * pair_w_t).sum() / pair_w_sum

            # Toe 3D loss.
            loss_toes = (
                F.smooth_l1_loss(t_w[:, l_toe_j], l_toe_target, beta=0.03, reduction="none").mean(dim=-1)
                + F.smooth_l1_loss(t_w[:, r_toe_j], r_toe_target, beta=0.03, reduction="none").mean(dim=-1)
            )
            loss_toes = (loss_toes * valid_t).sum() / torch.clamp(valid_t.sum(), min=1.0)

            # 2. 2D pinhole reprojection loss (in-frame keypoints only).
            z_safe = torch.clamp(pred_j[..., 2], min=0.2)
            px = cx + focal_t[:, None] * pred_j[..., 0] / z_safe
            py = cy + focal_t[:, None] * pred_j[..., 1] / z_safe
            pred_2d = torch.stack([px, py], dim=-1)
            diff2 = F.smooth_l1_loss(pred_2d / wh_norm, kp2d_sel / wh_norm, beta=0.02, reduction="none").mean(dim=-1)
            loss_2d = (diff2 * w_row_2d).sum() / w_row_2d_sum

            # 2b. 2-stage palm-relative 3D & finger bone-direction cosine loss for visible hands.
            hand_stage_w = 0.45 if step < stage2_start else 1.35
            loss_palm = torch.tensor(0.0, device=dev)
            loss_fdir = torch.tensor(0.0, device=dev)
            for gw, gm_t, gsp_t, gsc_t, tgt_palm, tgt_dir, hw, hw_sum, has_any in (r_hand_tgt, l_hand_tgt):
                if not has_any:
                    continue
                pred_palm = t_w.index_select(1, gm_t) - t_w[:, gw : gw + 1]
                lp = F.smooth_l1_loss(pred_palm, tgt_palm, beta=0.01, reduction="none").mean(dim=(1, 2))
                loss_palm = loss_palm + (lp * hw).sum() / hw_sum
                pred_dir = F.normalize(t_w.index_select(1, gsc_t) - t_w.index_select(1, gsp_t), dim=-1, eps=1e-6)
                ld = (1.0 - (pred_dir * tgt_dir).sum(dim=-1)).mean(dim=-1)
                loss_fdir = loss_fdir + (ld * hw).sum() / hw_sum

            # 2c. Relaxed arms-down prior when hand visibility < 1.0.
            loss_relax = torch.tensor(0.0, device=dev)
            for hvis_t, arm_j, elbow_j, hand_j, fctrl_t in (
                (r_hvis_t, r_arm_j, r_elbow_j, r_hand_j, r_finger_ctrl_t),
                (l_hvis_t, l_arm_j, l_elbow_j, l_hand_j, l_finger_ctrl_t),
            ):
                rw = 1.0 - hvis_t
                if bool((rw > 0).any().item()):
                    l_arm = ((rot_eff[:, arm_j] - relaxed_arm_target).pow(2).mean(dim=-1) * rw).mean()
                    l_eh = (0.5 * (rot_eff[:, elbow_j].pow(2).mean(dim=-1) + rot_eff[:, hand_j].pow(2).mean(dim=-1)) * rw).mean()
                    l_fg = (rot_eff.index_select(1, fctrl_t).pow(2).mean(dim=(1, 2)) * rw).mean()
                    loss_relax = loss_relax + 1.20 * l_arm + 0.80 * l_eh + 0.30 * l_fg

            # 2d. Anatomical joint constraints in bone_aligned space.
            r_mcp = rot_eff.index_select(1, finger_mcp_t)
            r_pip = rot_eff.index_select(1, finger_pip_t)
            r_dip = rot_eff.index_select(1, finger_dip_t)
            r_th1 = rot_eff.index_select(1, thumb_1_t)
            r_th2 = rot_eff.index_select(1, thumb_2_t)
            r_th3 = rot_eff.index_select(1, thumb_3_t)
            r_wr = rot_eff.index_select(1, wrists_t)
            loss_anat = (
                6.0 * rot_eff.index_select(1, no_twist_t)[..., 2].pow(2).mean()
                + 5.0 * rot_eff.index_select(1, hinge_no_x_t)[..., 0].pow(2).mean()
                + 4.0 * _soft_range(r_mcp[..., 0], -0.35, 0.35).mean()
                + 4.0 * _soft_range(r_mcp[..., 1], -0.25, 1.55).mean()
                + 4.0 * _soft_range(r_pip[..., 1], -0.05, 1.85).mean()
                + 4.0 * _soft_range(r_dip[..., 1], -0.05, 1.45).mean()
                + 3.0 * (_soft_range(r_th1[..., 0], -0.85, 0.95) + _soft_range(r_th1[..., 1], -0.65, 1.15) + _soft_range(r_th1[..., 2], -0.35, 0.35)).mean()
                + 3.0 * (_soft_range(r_th2[..., 0], -0.45, 0.45) + _soft_range(r_th2[..., 1], -0.25, 1.35)).mean()
                + 3.0 * (_soft_range(r_th3[..., 0], -0.20, 0.20) + _soft_range(r_th3[..., 1], -0.20, 1.45)).mean()
                + 0.8 * rot_eff.index_select(1, elbows_t)[..., 2].pow(2).mean()
                + 2.0 * (_soft_range(r_wr[..., 0], -1.35, 1.35) + _soft_range(r_wr[..., 1], -1.35, 1.35) + _soft_range(r_wr[..., 2], -1.90, 1.90)).mean()
            )

            # 3. Optional GNM Head 3D anchor loss (locks head position/orientation + eye centers to GNM Head).
            loss_head = torch.tensor(0.0, device=dev)
            if anchor_vert_idx_t is not None and eye_targets_t is not None and head_valid_t is not None:
                Th = len(head_valid_t)
                hv_sum = torch.clamp(head_valid_t.sum(), min=1.0)
                pred_eyes = torch.stack([t_w[:Th, eye_l_j], t_w[:Th, eye_r_j]], dim=1)
                le = F.smooth_l1_loss(pred_eyes, eye_targets_t, beta=0.015, reduction="none").mean(dim=(1, 2))
                pred_anc = body_model.skin_subset_from_fk(
                    anchor_vert_idx_t, R_w[:Th], t_w[:Th], r_world[:Th], j_bind[:Th],
                    identity=id_fit.unsqueeze(0), expression=expr_t,
                )
                la = F.smooth_l1_loss(pred_anc, anchor_targets_t, beta=0.015, reduction="none").mean(dim=(1, 2))
                loss_head = ((le + la) * head_valid_t).sum() / hv_sum

            # 4. Priors & temporal smoothness.
            loss_skel = 0.008 * (z_skel * z_skel).mean()
            loss_pose = (
                (rot_eff.index_select(1, non_root_t).pow(2) * pose_w_t).mean()
                + 0.008 * (r_hvis_t[:, None] * rot_eff[:, r_arm_j].pow(2)).mean()
                + 0.008 * (l_hvis_t[:, None] * rot_eff[:, l_arm_j].pow(2)).mean()
            )
            loss_temp = torch.tensor(0.0, device=dev)
            if cont_1 is not None and cont_1.sum() > 0:
                cw = cont_1.sum()
                vel_r = ((rot_eff[1:] - rot_eff[:-1]).pow(2).mean(dim=(1, 2)) * cont_1).sum() / cw
                vel_t = ((trans_opt[1:] - trans_opt[:-1]).pow(2).mean(dim=1) * cont_1).sum() / cw
                loss_temp = 0.15 * vel_r + 0.50 * vel_t
                if T > 2:
                    cont_2 = cont_1[1:] * cont_1[:-1]
                    if cont_2.sum() > 0:
                        acc_r = ((rot_eff[2:] - 2 * rot_eff[1:-1] + rot_eff[:-2]).pow(2).mean(dim=(1, 2)) * cont_2).sum() / cont_2.sum()
                        loss_temp = loss_temp + 0.08 * acc_r

            loss = (
                4.0 * loss_3d
                + 1.5 * loss_toes
                + 8.0 * loss_2d
                + 5.0 * loss_head
                + hand_stage_w * (2.5 * loss_palm + 0.35 * loss_fdir)
                + loss_relax
                + loss_anat
                + loss_skel
                + loss_pose
                + loss_temp
            )
            loss.backward()
            opt.step()
            sched.step()
            if progress and (step % 15 == 0 or step == steps - 1):
                progress((step + 1) / steps)

    # Assemble final identity (fitted skel + optional clean_prior for surface/part modes).
    with torch.no_grad():
        rot_final = (rot_opt * (1.0 - eye_mask) + eye_rot_fixed * eye_mask).detach()
        trans_final = trans_opt.detach()
        id_final = torch.zeros(body_model.identity_dim, dtype=torch.float32, device=dev)
        id_final = id_final.index_put((body_model.skel_idx_t,), (z_skel @ body_model.skeletal_pca_mapping).detach())
        if identity_mode == "clean_prior" and float(prior_std) > 0.0:
            rng = np.random.default_rng(int(prior_seed))
            for reg in ("body", "face", "hand", "teeth", "eyes"):
                idxs = body_model.identity_regions.get(reg)
                if idxs is not None and len(idxs) > 0:
                    sample = rng.standard_normal(len(idxs)).astype(np.float32) * float(prior_std)
                    id_final[idxs] = torch.from_numpy(sample).to(dev)
        expr_t_full = torch.from_numpy(expr_np).to(dev)

        # Report final core 3D joint error (meters) for diagnostics.
        _, t_w_f, _, _ = body_model.forward_kinematics(id_final.unsqueeze(0), rot_final, trans_final, bone_aligned=True)
        err3d = (t_w_f.index_select(1, gnm_j_t)[:, : len(_BODY_JOINT_PAIRS)] - kp3d_sel[:, : len(_BODY_JOINT_PAIRS)]).norm(dim=-1)
        mean_err_cm = float((err3d.mean(dim=1) * valid_t).sum() / torch.clamp(valid_t.sum(), min=1.0)) * 100.0
        log.info("[MFM] GNM Body fit done (%d frames, %d steps, hands_mode=%s): core 3D joint error %.2f cm", T, steps, hands_mode, mean_err_cm)
        print(f"[MFM] GNM Body fit done ({T} frames, {steps} steps, hands_mode={hands_mode}): core 3D joint error {mean_err_cm:.2f} cm", flush=True)

        verts = body_model.skin_vertices(id_final, expr_t_full, rot_final, trans_final, bone_aligned=True, chunk_size=32)

    params = {
        "identity": id_final.cpu().numpy(),
        "z_skel": z_skel.detach().cpu().numpy(),
        "expression_pca": expr_np,
        "rotations": rot_final.cpu().numpy(),
        "translation": trans_final.cpu().numpy(),
        "focal": focal_np,
        "size": np.array([W, H], dtype=np.int32),
        "valid": valid_np,
        "head_present": head_present,
        "hands_mode": hands_mode,
        "r_hand_vis": r_hvis_np,
        "l_hand_vis": l_hvis_np,
        "mean_core_joint_error_cm": mean_err_cm,
    }
    return verts.numpy(), params


# --------------------------------------------------------------------------------------------- multi-person renderer

def draw_people_gnm_body(
    body_model: GNMBodyTorch,
    verts_list: list[np.ndarray],
    focals_list: list[np.ndarray],
    valid_list: list[np.ndarray],
    W_s: int,
    H_s: int,
    frames_work: np.ndarray | None,
    opts: mfm_render.RenderOptions,
    person_colors: bool = False,
    person_hues: bool = False,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Render 1..N full GNM Body meshes in ONE shared depth buffer (feet kept, zero MHR cut)."""
    topo1 = body_model.mesh_topology()
    n = len(verts_list)
    if person_colors:
        opts = dataclasses.replace(opts, color_mode="silky_blue")
        cols = [mfm_render.person_vertex_colors(topo1, k) for k in range(n)]
    elif opts.color_mode == "gnm_studio":
        cols = [topo1.vertex_colors(opts)] * n
    elif person_hues:
        cols = [mfm_render.person_look_colors(topo1, k, opts) for k in range(n)]
    else:
        cols = [topo1.vertex_colors(opts)] * n

    # CRITICAL: `head_cut="head_and_neck"` prevents `select_triangle_ids()` from clipping GNM Body's feet (y < 0.176).
    bo = dataclasses.replace(opts, head_cut="head_and_neck", two_sided=False)
    T = min(len(v) for v in verts_list)
    F_ref = np.asarray(focals_list[0][:T], dtype=np.float32).copy()
    F_ref = np.where(F_ref > 1.0, F_ref, float(max(W_s, H_s)))
    blocks = []
    for v, f_p, val in zip(verts_list, focals_list, valid_list):
        vv = v[:T].astype(np.float32).copy()
        fp = np.where(np.asarray(f_p[:T], np.float32) > 1.0, np.asarray(f_p[:T], np.float32), F_ref)
        vv[..., 2] *= (F_ref / fp)[:, None]
        gone = ~np.asarray(val[:T], dtype=bool)
        if gone.any():
            vv[gone] = 0.0
        blocks.append(vv)

    topo = mfm_render.repeat_topology(topo1, n)
    if device is None:
        device = body_model.device
    r = mfm_render.GNMRenderer(topo, bo, device, vertex_colors=np.concatenate(cols, axis=0))
    allv = np.concatenate(blocks, axis=1)
    mo = torch.empty((T, H_s, W_s, 3), dtype=torch.uint8)
    ov = torch.empty((T, H_s, W_s, 3), dtype=torch.uint8) if frames_work is not None else None
    keys = np.round(F_ref, 2)
    for fv in np.unique(keys):
        idx = np.where(keys == fv)[0]
        bg = torch.from_numpy(frames_work[idx]) if frames_work is not None else None
        m, o = r.render(torch.from_numpy(allv[idx]), float(fv), W_s, H_s, bg, vertices_per_head=len(topo1.template))
        mo[idx] = m
        if ov is not None:
            ov[idx] = o
    return mo, (ov if ov is not None else mo)
