"""Pure PyTorch (CUDA/CPU) differentiable GNM v4 Head model, PnP, losses, and fitter.

Replaces JAX + Optax + `google-gnm`'s fitter so ComfyUI-MFM runs natively in
ComfyUI's own PyTorch environment with full numerical parity to Google's
official `build_face_loss` and `video_preset`.
"""
from __future__ import annotations

import concurrent.futures as futures
import math
import os
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from scipy import spatial
from scipy.spatial import transform as scipy_transform
import torch
import torch.nn as nn

# --------------------------------------------------------------------------
# Anatomical constants matching google-gnm (v4 HEAD)
# --------------------------------------------------------------------------

_DATA_DIR = Path(__file__).resolve().parent / "data"

# Exact LIP_EDGE_LOOPS (8, 58) from gnm/prediction/fitter/losses/sticky_lips.py
_LIP_EDGE_LOOPS = np.array(
    [
        [10701, 10699, 10697, 10694, 10695, 11884, 11912, 11856],
        [10700, 10698, 10696, 10693, 10692, 11885, 11913, 11857],
        [10714, 10793, 10794, 10738, 10737, 11887, 11915, 11859],
        [10715, 10792, 10795, 10740, 10741, 11888, 11916, 11860],
        [10716, 10790, 10796, 10744, 10743, 11890, 11918, 11862],
        [10717, 10791, 10797, 10746, 10747, 11892, 11920, 11864],
        [10720, 10799, 10798, 10750, 10749, 11894, 11922, 11866],
        [10719, 10800, 10802, 10767, 10768, 11906, 11934, 11878],
        [10718, 10801, 10803, 10765, 10764, 11904, 11932, 11876],
        [10733, 10806, 10805, 10762, 10761, 11902, 11930, 11874],
        [10732, 10807, 10804, 10758, 10759, 11900, 11928, 11872],
        [10731, 10779, 10777, 10752, 10753, 11897, 11924, 11868],
        [10734, 10778, 10776, 10755, 10754, 11896, 11925, 11869],
        [10711, 10710, 10709, 10708, 10707, 11880, 11908, 11852],
        [12276, 12272, 12285, 12282, 12275, 12277, 12278, 12348],
        [4583, 4582, 4581, 4580, 4579, 5752, 5780, 5724],
        [4606, 4650, 4648, 4627, 4626, 5768, 5797, 5741],
        [4603, 4651, 4649, 4624, 4625, 5769, 5796, 5740],
        [4604, 4679, 4676, 4630, 4631, 5772, 5800, 5744],
        [4605, 4678, 4677, 4634, 4633, 5774, 5802, 5746],
        [4590, 4673, 4675, 4637, 4636, 5776, 5804, 5748],
        [4591, 4672, 4674, 4639, 4640, 5778, 5806, 5750],
        [4592, 4671, 4670, 4622, 4621, 5766, 5794, 5738],
        [4589, 4663, 4669, 4618, 4619, 5764, 5792, 5736],
        [4588, 4662, 4668, 4616, 4615, 5762, 5790, 5734],
        [4587, 4664, 4667, 4612, 4613, 5760, 5788, 5732],
        [4586, 4665, 4666, 4610, 4609, 5759, 5787, 5731],
        [4572, 4570, 4568, 4565, 4564, 5757, 5785, 5729],
        [4573, 4571, 4569, 4566, 4567, 5756, 5784, 5728],
        [5155, 5156, 5157, 5158, 4608, 5754, 5783, 5727],
        [4602, 4699, 4693, 4653, 4607, 5755, 5782, 5726],
        [4597, 4696, 4694, 4652, 4611, 5758, 5786, 5730],
        [4596, 4695, 4698, 4654, 4614, 5761, 5789, 5733],
        [4601, 4697, 4680, 4655, 4617, 5763, 5791, 5735],
        [4600, 4682, 4681, 4656, 4620, 5765, 5793, 5737],
        [4599, 4683, 4684, 4657, 4623, 5767, 5795, 5739],
        [4598, 4685, 4686, 4658, 4641, 5779, 5807, 5751],
        [4595, 4687, 4688, 4659, 4638, 5777, 5805, 5749],
        [4594, 4690, 4689, 4660, 4635, 5775, 5803, 5747],
        [4593, 4691, 4692, 4661, 4632, 5773, 5801, 5745],
        [4585, 4643, 4645, 4647, 4628, 5770, 5799, 5743],
        [4584, 4642, 4644, 4646, 4629, 5771, 5798, 5742],
        [4574, 4575, 4576, 4577, 4578, 5753, 5781, 5725],
        [12270, 12284, 12271, 12280, 12281, 12265, 12264, 12347],
        [10702, 10703, 10704, 10705, 10706, 11881, 11909, 11853],
        [10712, 10770, 10772, 10774, 10757, 11899, 11926, 11870],
        [10713, 10771, 10773, 10775, 10756, 11898, 11927, 11871],
        [10721, 10819, 10820, 10789, 10760, 11901, 11929, 11873],
        [10722, 10818, 10817, 10788, 10763, 11903, 11931, 11875],
        [10723, 10815, 10816, 10787, 10766, 11905, 11933, 11877],
        [10726, 10813, 10814, 10786, 10769, 11907, 11935, 11879],
        [10727, 10811, 10812, 10785, 10751, 11895, 11923, 11867],
        [10728, 10810, 10809, 10784, 10748, 11893, 11921, 11865],
        [10729, 10825, 10808, 10783, 10745, 11891, 11919, 11863],
        [10724, 10823, 10826, 10782, 10742, 11889, 11917, 11861],
        [10725, 10824, 10822, 10780, 10739, 11886, 11914, 11858],
        [10730, 10827, 10821, 10781, 10735, 11883, 11910, 11854],
        [11283, 11284, 11285, 11286, 10736, 11882, 11911, 11855],
    ],
    dtype=np.int32,
).T
_HALF_LIP_W = _LIP_EDGE_LOOPS.shape[1] // 2
DEFAULT_UPPER_LIP_GRID = _LIP_EDGE_LOOPS[:, :_HALF_LIP_W][1:-2, 5:-5]
DEFAULT_LOWER_LIP_GRID = _LIP_EDGE_LOOPS[:, _HALF_LIP_W:][1:-2, 5:-5]

_SCLERA_SIDE_INDICES = {"left": (17094, 17067), "right": (17480, 17453)}
_CORNEAL_APEX_INDEX = {"left": 17303, "right": 17689}
_LIMBUS_POINT_INDEX = {"left": 17179, "right": 17565}

_UDIM_TILE_REGIONS = (
    (1001, ("skin",)),
    (1002, ("left_eye", "&eye_interiors")),
    (1003, ("left_eye", "&eye_exteriors")),
    (1004, ("right_eye", "&eye_interiors")),
    (1005, ("right_eye", "&eye_exteriors")),
    (1006, ("upper_teeth_and_gums", "lower_teeth_and_gums")),
    (1007, ("tongue",)),
)

_FP32_EPS = float(torch.finfo(torch.float32).eps)


# --------------------------------------------------------------------------
# Zero-safe differentiable math primitives
# --------------------------------------------------------------------------

def axis_angle_to_rotmat_torch(aa: torch.Tensor) -> torch.Tensor:
    """Zero-safe differentiable Rodrigues: (..., 3) -> (..., 3, 3)."""
    x, y, z = aa[..., 0], aa[..., 1], aa[..., 2]
    sq = x * x + y * y + z * z
    small = sq < 1e-8
    safe_sq = torch.where(small, torch.ones_like(sq), sq)
    theta = torch.sqrt(safe_sq)
    c1 = torch.where(small, 1.0 - sq / 6.0, torch.sin(theta) / theta)
    c2 = torch.where(small, 0.5 - sq / 24.0, (1.0 - torch.cos(theta)) / safe_sq)

    zero = torch.zeros_like(x)
    K = torch.stack(
        [
            torch.stack([zero, -z, y], dim=-1),
            torch.stack([z, zero, -x], dim=-1),
            torch.stack([-y, x, zero], dim=-1),
        ],
        dim=-2,
    )
    eye = torch.eye(3, dtype=aa.dtype, device=aa.device).expand_as(K)
    return eye + c1[..., None, None] * K + c2[..., None, None] * (K @ K)


def safe_div_torch(num: torch.Tensor, den: torch.Tensor, eps: float = _FP32_EPS) -> torch.Tensor:
    safe_den = torch.where(den.abs() < eps, torch.where(den < 0, -eps, eps), den)
    return num / safe_den


def safe_norm_torch(x: torch.Tensor, dim: int = -1, keepdim: bool = False, eps: float = _FP32_EPS) -> torch.Tensor:
    sq = (x * x).sum(dim=dim, keepdim=keepdim)
    safe_sq = sq.clamp_min(eps * eps)
    return torch.where(sq > 0, torch.sqrt(safe_sq), torch.zeros_like(sq))


def safe_normalize_torch(x: torch.Tensor, dim: int = -1, eps: float = _FP32_EPS) -> torch.Tensor:
    n = safe_norm_torch(x, dim=dim, keepdim=True, eps=eps)
    safe_n = torch.where(n > 0, n, torch.ones_like(n))
    return torch.where(n > 0, x / safe_n, torch.zeros_like(x))


def safe_angle_between_torch(a: torch.Tensor, b: torch.Tensor, eps: float = _FP32_EPS):
    dot_raw = (a * b).sum(dim=-1)
    ua = safe_normalize_torch(a, dim=-1, eps=eps)
    ub = safe_normalize_torch(b, dim=-1, eps=eps)
    cn = safe_norm_torch(torch.linalg.cross(ua, ub, dim=-1), dim=-1, eps=eps)
    ud = (ua * ub).sum(dim=-1)
    is_zero = (cn * cn + ud * ud) <= 0.0
    sc = torch.where(is_zero, torch.zeros_like(cn), cn)
    sd = torch.where(is_zero, torch.ones_like(ud), ud)
    ang = torch.atan2(sc, sd)
    return torch.where(is_zero, torch.zeros_like(ang), ang), dot_raw


def compute_vertex_normals_subset(vertices: torch.Tensor, local_tris: torch.Tensor, n_verts: int) -> torch.Tensor:
    """Angle-weighted unit vertex normals on a compact vertex subset (..., Vsub, 3)."""
    v0 = vertices[..., local_tris[:, 0], :]
    v1 = vertices[..., local_tris[:, 1], :]
    v2 = vertices[..., local_tris[:, 2], :]

    e01 = v1 - v0
    e02 = v2 - v0
    e12 = v2 - v1

    eps = 1e-12
    fn = safe_normalize_torch(torch.linalg.cross(e01, e02, dim=-1), dim=-1, eps=eps)
    u01 = safe_normalize_torch(e01, dim=-1, eps=eps)
    u02 = safe_normalize_torch(e02, dim=-1, eps=eps)
    u12 = safe_normalize_torch(e12, dim=-1, eps=eps)

    a0 = 2.0 * torch.asin((0.5 * safe_norm_torch(u01 - u02, dim=-1, eps=eps)).clamp(0.0, 1.0 - 1e-7))
    a1 = 2.0 * torch.asin((0.5 * safe_norm_torch(-u01 - u12, dim=-1, eps=eps)).clamp(0.0, 1.0 - 1e-7))
    a2 = 2.0 * torch.asin((0.5 * safe_norm_torch(-u02 + u12, dim=-1, eps=eps)).clamp(0.0, 1.0 - 1e-7))

    bshape = vertices.shape[:-2]
    vnorm = torch.zeros((*bshape, n_verts, 3), dtype=vertices.dtype, device=vertices.device)
    for c_idx, ang in enumerate((a0, a1, a2)):
        wfn = ang.unsqueeze(-1) * fn
        idx = local_tris[:, c_idx]
        vnorm.index_add_(-2, idx, wfn)

    norms = safe_norm_torch(vnorm, dim=-1, keepdim=True, eps=eps)
    unit = vnorm / norms.clamp_min(eps)
    fb = torch.tensor([1.0, 0.0, 0.0], dtype=vertices.dtype, device=vertices.device).expand_as(vnorm)
    return torch.where(norms <= eps, fb, unit)


def _rotmat_to_axis_angle_np(R: np.ndarray) -> np.ndarray:
    return scipy_transform.Rotation.from_matrix(R.reshape(-1, 3, 3)).as_rotvec().reshape(*R.shape[:-2], 3)


def _axis_angle_to_rotmat_np(aa: np.ndarray) -> np.ndarray:
    return scipy_transform.Rotation.from_rotvec(aa.reshape(-1, 3)).as_matrix().reshape(*aa.shape[:-1], 3, 3)


# --------------------------------------------------------------------------
# GNMHeadTorch: differentiable GNM v4 Head forward model
# --------------------------------------------------------------------------

class GNMHeadTorch(nn.Module):
    """Differentiable batched GNM v4 Head model loaded from `gnm_head.npz`."""

    def __init__(self, npz_path: str | Path, device: str | torch.device = "cuda"):
        super().__init__()
        self.device_obj = torch.device(device)
        d = np.load(str(npz_path), allow_pickle=True)

        self.expression_names = [str(x) for x in d["expression_names"]]
        self.identity_names = [str(x) for x in d["identity_names"]]
        self.joint_names = [str(x) for x in d["joint_names"]]
        self.parents = [int(p) for p in d["joint_parent_indices"]]
        self.mesh_component_names = [str(x) for x in d["mesh_component_names"]] if "mesh_component_names" in d.files else []

        self.triangle_uvs_np = np.asarray(d["triangle_uvs"], dtype=np.float32) if "triangle_uvs" in d.files else None
        self.triangles_np = np.asarray(d["triangles"], dtype=np.int32)
        self.template_np = np.asarray(d["template_vertex_positions"], dtype=np.float32)
        self.id_basis_np = np.asarray(d["vertex_identity_basis"], dtype=np.float32)
        self.expr_basis_np = np.asarray(d["expression_basis"], dtype=np.float32)

        # Merge base vertex groups + extra fitter vertex groups
        base_names = [str(x) for x in d["vertex_group_names"]]
        base_groups = np.asarray(d["vertex_groups"], dtype=np.float32)
        n_verts = self.template_np.shape[0]
        group_map: dict[str, np.ndarray] = {name: base_groups[i] for i, name in enumerate(base_names)}
        group_order = list(base_names)

        extra_path = _DATA_DIR / "fitter_vertex_groups_v4_head.npz"
        if extra_path.exists():
            ex = np.load(str(extra_path))
            for name in ex.files:
                if name not in group_map:
                    arr = np.zeros(n_verts, dtype=np.float32)
                    arr[np.asarray(ex[name], dtype=np.int64)] = 1.0
                    group_map[name] = arr
                    group_order.append(name)

        self.vertex_group_names = group_order
        self.vertex_groups = np.stack([group_map[n] for n in group_order], axis=0)
        self._group_map = group_map

        # Tensors on device
        dev = self.device_obj
        self.register_buffer("template", torch.from_numpy(self.template_np).to(dev))
        self.register_buffer("id_basis", torch.from_numpy(self.id_basis_np).to(dev))
        self.register_buffer("expr_basis", torch.from_numpy(self.expr_basis_np).to(dev))
        self.register_buffer("joint_template", torch.from_numpy(np.asarray(d["template_joint_positions"], np.float32)).to(dev))
        self.register_buffer("joint_id_basis", torch.from_numpy(np.asarray(d["joint_identity_basis"], np.float32)).to(dev))
        self.register_buffer("skinning_weights", torch.from_numpy(np.asarray(d["skinning_weights"], np.float32)).to(dev))
        pcr = d["pose_correctives_regressor"]
        pcr_t = torch.from_numpy(np.asarray(pcr, np.float32)).to(dev) if (pcr is not None and pcr.size > 0) else None
        self.register_buffer("pose_correctives", pcr_t)
        self.register_buffer("triangles", torch.from_numpy(self.triangles_np.astype(np.int64)).to(dev))
        self.register_buffer("eye3", torch.eye(3, dtype=torch.float32, device=dev))
        self.register_buffer("eye4_bot", torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32, device=dev))

        self.num_vertices = n_verts
        self.identity_dim = self.id_basis_np.shape[0]
        self.expression_dim = self.expr_basis_np.shape[0]
        self.num_joints = len(self.parents)

    def vertex_group_mask(self, *names: str) -> np.ndarray:
        """Exact union/intersection semantics of `gnm.vertex_group_mask(*names)`."""
        mask = np.zeros(self.num_vertices, dtype=bool)
        for raw in names:
            if raw.startswith("&"):
                g = raw[1:]
                mask &= self._group_map[g] > 0.0
            else:
                g = raw.lstrip("|")
                mask |= self._group_map[g] > 0.0
        return mask

    def vertex_group_indices(self, *names: str) -> np.ndarray:
        return np.flatnonzero(self.vertex_group_mask(*names)).astype(np.int32)

    def triangle_udim_tiles(self) -> np.ndarray:
        faces = self.triangles_np
        tiles = np.zeros(faces.shape[0], dtype=np.int32)
        defined = set(self.vertex_group_names)
        for tile_id, groups in _UDIM_TILE_REGIONS:
            if not all(g.lstrip("|&-~") in defined for g in groups):
                continue
            mask = self.vertex_group_mask(*groups)
            idx = np.where(np.all(mask[faces], axis=-1))[0]
            tiles[idx] = tile_id
        return tiles

    def write_topology(self, cache_root: str | Path) -> None:
        path = Path(cache_root) / "topology.npz"
        if path.exists():
            with np.load(path) as old:
                if "triangle_uvs" in old.files:
                    return
        path.parent.mkdir(parents=True, exist_ok=True)
        groups_bool = self.vertex_groups > 0.0
        tmp = path.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            triangles=self.triangles_np,
            template=self.template_np,
            group_names=np.array(self.vertex_group_names),
            groups=groups_bool,
            triangle_uvs=self.triangle_uvs_np,
            triangle_udims=self.triangle_udim_tiles(),
        )
        os.replace(tmp, path)

    def write_expression_basis(self, cache_root: str | Path) -> None:
        path = Path(cache_root) / "expression_basis_f16.npy"
        if path.exists():
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name("expression_basis_f16.tmp.npy")
        np.save(tmp, self.expr_basis_np.astype(np.float16))
        os.replace(tmp, path)

    def joint_positions_bind_pose(self, identity: torch.Tensor) -> torch.Tensor:
        """identity: (..., I) -> (..., J, 3)."""
        return self.joint_template + torch.einsum("...i,ijc->...jc", identity, self.joint_id_basis)

    def forward(
        self,
        identity: torch.Tensor,
        expression: torch.Tensor,
        rotations: torch.Tensor,
        translation: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Batched forward pass.

        Args:
          identity: (B, I) or (1, I)
          expression: (B, E)
          rotations: (B, J, 3) axis-angle
          translation: (B, 3)
        Returns:
          (vertices (B, V, 3), joint_transforms (B, J, 4, 4), just_expression_vertices (B, V, 3))
        """
        B = expression.shape[0]
        if identity.shape[0] == 1 and B > 1:
            id_verts = self.template + torch.einsum("i,ivc->vc", identity[0], self.id_basis)
            just_expr = id_verts.unsqueeze(0) + torch.einsum("be,evc->bvc", expression, self.expr_basis)
            bind_j0 = self.joint_template + torch.einsum("i,ijc->jc", identity[0], self.joint_id_basis)
            bind_joints = bind_j0.unsqueeze(0).expand(B, -1, -1)
        else:
            id_verts = self.template + torch.einsum("bi,ivc->bvc", identity, self.id_basis)
            just_expr = id_verts + torch.einsum("be,evc->bvc", expression, self.expr_basis)
            bind_joints = self.joint_template + torch.einsum("bi,ijc->bjc", identity, self.joint_id_basis)

        Rm = axis_angle_to_rotmat_torch(rotations)  # (B, J, 3, 3)

        v_posed = just_expr
        if self.pose_correctives is not None:
            feats = (Rm - self.eye3).reshape(B, -1)  # (B, J*9)
            v_posed = just_expr + (feats @ self.pose_correctives).reshape(B, self.num_vertices, 3)

        # Forward kinematics (J=4: neck -> head -> left_eye, right_eye)
        world_t: list[torch.Tensor] = []
        bot = self.eye4_bot.view(1, 1, 4).expand(B, 1, 4)
        for j in range(self.num_joints):
            p = self.parents[j]
            if p < 0:
                tj = bind_joints[:, j] + translation
            else:
                tj = bind_joints[:, j] - bind_joints[:, p]
            top = torch.cat([Rm[:, j], tj.unsqueeze(-1)], dim=-1)
            Tj = torch.cat([top, bot], dim=-2)
            world_t.append(Tj if p < 0 else world_t[p] @ Tj)
        joint_transforms = torch.stack(world_t, dim=1)  # (B, J, 4, 4)

        Rw = joint_transforms[..., :3, :3]  # (B, J, 3, 3)
        tw = joint_transforms[..., :3, 3]   # (B, J, 3)
        tb = tw - torch.einsum("bjmn,bjn->bjm", Rw, bind_joints)

        # Skinning: blend per-joint transforms (much faster via einsum on matmul)
        Rv = torch.einsum("jv,bjmn->bvmn", self.skinning_weights, Rw)
        tv = torch.einsum("jv,bjm->bvm", self.skinning_weights, tb)
        vertices = torch.einsum("bvmn,bvn->bvm", Rv, v_posed) + tv

        return vertices, joint_transforms, just_expr

    @torch.no_grad()
    def posed_vertices_cam(
        self,
        identity: np.ndarray,
        expression: np.ndarray,
        rotations: np.ndarray,
        translation: np.ndarray,
        extrinsics: np.ndarray,
        batch: int = 128,
    ) -> np.ndarray:
        """Evaluates (T, V, 3) float32 vertices in OpenCV camera space."""
        dev = self.device_obj
        T = expression.shape[0]
        R = torch.from_numpy(np.asarray(extrinsics[:3, :3], np.float32)).to(dev)
        tr = torch.from_numpy(np.asarray(extrinsics[:3, 3], np.float32)).to(dev)
        id_t = torch.from_numpy(np.asarray(identity, np.float32).reshape(1, -1)).to(dev)
        out = []
        for s in range(0, T, batch):
            e = min(T, s + batch)
            ex = torch.from_numpy(np.asarray(expression[s:e], np.float32)).to(dev)
            ro = torch.from_numpy(np.asarray(rotations[s:e], np.float32)).to(dev)
            tl = torch.from_numpy(np.asarray(translation[s:e], np.float32)).to(dev)
            v, _, _ = self.forward(id_t, ex, ro, tl)
            v = v @ R.T + tr
            out.append(v.cpu().numpy().astype(np.float32))
        return np.concatenate(out, axis=0)


# --------------------------------------------------------------------------
# Parallel OpenCV PnP initialization (matches GNMPnPInitializer)
# --------------------------------------------------------------------------

def _pnp_one(
    lm_2d: np.ndarray,
    weights: np.ndarray,
    lm_3d: np.ndarray,
    K: np.ndarray,
    width: float,
    height: float,
    min_landmarks: int = 4,
):
    valid = (
        (weights > 0.0)
        & (lm_2d[:, 0] >= 0.0) & (lm_2d[:, 0] < width)
        & (lm_2d[:, 1] >= 0.0) & (lm_2d[:, 1] < height)
    )
    if np.count_nonzero(valid) < min_landmarks:
        return False, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    obj = lm_3d[valid].astype(np.float64)
    img = lm_2d[valid].astype(np.float64).copy()
    Km = K.astype(np.float64).copy()
    dist = np.zeros((4, 1), dtype=np.float64)
    try:
        ok, rvec, tvec, _ = cv2.solvePnPRansac(
            obj, img, Km, dist,
            iterationsCount=100, reprojectionError=8.0, confidence=0.99,
            flags=cv2.SOLVEPNP_EPNP,
        )
    except cv2.error:
        return False, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    if not ok:
        return False, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    return True, cv2.Rodrigues(rvec)[0], tvec.reshape(3)


@torch.no_grad()
def solve_pnp_sequence(
    head: GNMHeadTorch,
    identity: np.ndarray,
    expression: np.ndarray,
    rotations: np.ndarray,
    landmarks_2d: np.ndarray,
    landmarks_weights: np.ndarray,
    landmark_indices: np.ndarray,
    image_size: tuple[int, int],
    K: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Initializes root rotation (joint 0) and translation across T frames via PnP-RANSAC."""
    T = landmarks_2d.shape[0]
    W, H = float(image_size[0]), float(image_size[1])
    dev = head.device_obj

    id_t = torch.from_numpy(np.asarray(identity, np.float32).reshape(1, -1)).to(dev)
    bind_j0 = head.joint_positions_bind_pose(id_t)[0, 0].cpu().numpy().astype(np.float64)

    # Unposed 3D landmarks with current expression + eye/jaw rotations (root rot=0, trans=0)
    rot_zero = np.asarray(rotations, np.float32).copy()
    rot_zero[:, 0, :] = 0.0
    lm_idx = torch.from_numpy(np.asarray(landmark_indices, np.int64)).to(dev)
    lm3d_chunks = []
    for s in range(0, T, 128):
        e = min(T, s + 128)
        ex = torch.from_numpy(np.asarray(expression[s:e], np.float32)).to(dev)
        ro = torch.from_numpy(rot_zero[s:e]).to(dev)
        tl = torch.zeros((e - s, 3), dtype=torch.float32, device=dev)
        v, _, _ = head.forward(id_t, ex, ro, tl)
        lm3d_chunks.append(v[:, lm_idx, :].cpu().numpy())
    lm_3d = np.concatenate(lm3d_chunks, axis=0)

    n_workers = max(1, os.cpu_count() or 4)
    with futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        results = list(
            pool.map(
                lambda i: _pnp_one(landmarks_2d[i], landmarks_weights[i], lm_3d[i], K, W, H),
                range(T),
            )
        )

    valid = np.array([r[0] for r in results], dtype=bool)
    rots_m = np.stack([r[1] for r in results], axis=0)  # (T, 3, 3)
    trans = np.stack([r[2] for r in results], axis=0)   # (T, 3)

    # Root-pivot compensation: t_new = R @ j0 - j0 + t (camera is identity)
    pivoted_t = np.einsum("tij,j->ti", rots_m, bind_j0) - bind_j0 + trans

    # Interpolate failed frames via SLERP + linear interp (hold endpoints)
    v_idx = np.flatnonzero(valid)
    if len(v_idx) == 0:
        out_rot0 = np.zeros((T, 3), dtype=np.float32)
        out_t = np.zeros((T, 3), dtype=np.float32)
    elif len(v_idx) == 1:
        r0 = _rotmat_to_axis_angle_np(rots_m[v_idx[0]])
        out_rot0 = np.repeat(r0[None], T, axis=0).astype(np.float32)
        out_t = np.repeat(pivoted_t[v_idx[0]][None], T, axis=0).astype(np.float32)
    elif len(v_idx) == T:
        out_rot0 = _rotmat_to_axis_angle_np(rots_m).astype(np.float32)
        out_t = pivoted_t.astype(np.float32)
    else:
        key_r = scipy_transform.Rotation.from_matrix(rots_m[v_idx])
        slerp = scipy_transform.Slerp(v_idx, key_r)
        clamped = np.clip(np.arange(T), v_idx[0], v_idx[-1])
        out_rot0 = slerp(clamped).as_rotvec().astype(np.float32)
        out_t = np.stack([np.interp(np.arange(T), v_idx, pivoted_t[v_idx, d]) for d in range(3)], axis=-1).astype(np.float32)

    out_rots = np.asarray(rotations, np.float32).copy()
    out_rots[:, 0, :] = out_rot0
    return out_rots, out_t


# --------------------------------------------------------------------------
# Full Face Loss Suite (exact parity with google-gnm build_face_loss)
# --------------------------------------------------------------------------

def _compute_outward_hull_triangles(group_verts: np.ndarray, group_idx: np.ndarray) -> np.ndarray:
    hull = spatial.ConvexHull(group_verts)
    simplices = np.asarray(hull.simplices, dtype=np.int32).copy()
    centroid = np.mean(group_verts[np.unique(simplices)], axis=0)
    v0 = group_verts[simplices[:, 0]]
    v1 = group_verts[simplices[:, 1]]
    v2 = group_verts[simplices[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    inward = np.sum(fn * (v0 - centroid), axis=-1) < 0.0
    simplices[inward, 1], simplices[inward, 2] = simplices[inward, 2].copy(), simplices[inward, 1].copy()
    return group_idx[simplices]


def _furthest_point_sample(points: np.ndarray, count: int) -> np.ndarray:
    n = points.shape[0]
    if count >= n:
        return np.arange(n, dtype=np.int32)
    if count <= 1:
        return np.array([0], dtype=np.int32)
    dists = spatial.distance.cdist(points, points, metric="euclidean")
    i0, i1 = divmod(int(np.argmax(dists)), n)
    sel = [int(i0), int(i1)]
    min_d = np.minimum(dists[:, i0], dists[:, i1])
    while len(sel) < count:
        nxt = int(np.argmax(min_d))
        sel.append(nxt)
        min_d = np.minimum(min_d, dists[:, nxt])
    return np.asarray(sel, dtype=np.int32)


class FaceLossTorch:
    """Exact PyTorch implementation of Google GNM v4 `build_face_loss`."""

    def __init__(self, head: GNMHeadTorch, include_anatomical: bool = True):
        dev = head.device_obj
        self.device = dev
        self.include_anatomical = include_anatomical

        # Identity prior weights (teeth-dominant components get 100.0)
        id_w = np.ones(head.identity_dim, dtype=np.float32)
        matched = set()
        for i, name in enumerate(head.identity_names):
            if "teeth" in name.lower():
                id_w[i] = 100.0
                matched.add(i)
        if "teeth" in head.vertex_group_names:
            t_mask = head.vertex_group_mask("teeth")
            tot_disp = np.linalg.norm(head.id_basis_np, axis=(1, 2))
            grp_disp = np.linalg.norm(head.id_basis_np[:, t_mask, :], axis=(1, 2))
            for i in range(head.identity_dim):
                if i not in matched and tot_disp[i] > 1e-6 and grp_disp[i] / tot_disp[i] > 0.5:
                    id_w[i] = 100.0
        self.id_comp_weights = torch.from_numpy(id_w).to(dev)

        # Head/neck pose prior joint index
        if "head" in head.joint_names:
            self.pose_prior_idx = head.joint_names.index("head")
        elif "neck" in head.joint_names:
            self.pose_prior_idx = head.joint_names.index("neck")
        else:
            self.pose_prior_idx = None

        # Temporal rotation joint weights
        jw = []
        for jn in head.joint_names:
            ln = jn.lower()
            jw.append(0.1 if "eye" in ln else (1.0 if "jaw" in ln else 10.0))
        self.temporal_joint_weights = torch.tensor(jw, dtype=torch.float32, device=dev)

        if not include_anatomical:
            return

        # Sticky lips precomputation (compact vertex subset for incident triangles)
        upper_g = DEFAULT_UPPER_LIP_GRID.astype(np.int64)
        lower_g = DEFAULT_LOWER_LIP_GRID.astype(np.int64)
        lip_verts = np.union1d(upper_g.ravel(), lower_g.ravel())
        inc_mask = np.any(np.isin(head.triangles_np, lip_verts), axis=-1)
        inc_tris = head.triangles_np[inc_mask].astype(np.int64)
        sub_verts, inv = np.unique(inc_tris.ravel(), return_inverse=True)
        local_tris = inv.reshape(inc_tris.shape)
        self.sl_sub_verts = torch.from_numpy(sub_verts).to(dev)
        self.sl_local_tris = torch.from_numpy(local_tris).to(dev)
        # Map upper/lower grid vertex IDs into sub_verts local indices
        self.sl_upper_local = torch.from_numpy(np.searchsorted(sub_verts, upper_g)).to(dev)
        self.sl_lower_local = torch.from_numpy(np.searchsorted(sub_verts, lower_g)).to(dev)
        self.sl_gap = 0.0015

        # Eyeball collision precomputation
        self.eyeball_data = []
        for kind, grp_name, offset in (
            ("contact", "eyelid_shrinkwrap", -0.0002),
            ("intersection", "eyelid_keepabove", 0.001),
        ):
            all_chk = head.vertex_group_indices(grp_name)
            for side in ("left", "right"):
                side_idx = head.vertex_group_indices(side)
                chk = np.intersect1d(side_idx, all_chk).astype(np.int64)
                self.eyeball_data.append(
                    {
                        "kind": kind,
                        "offset": offset,
                        "sclera": torch.tensor(_SCLERA_SIDE_INDICES[side], dtype=torch.long, device=dev),
                        "apex": _CORNEAL_APEX_INDEX[side],
                        "limbus": _LIMBUS_POINT_INDEX[side],
                        "check": torch.from_numpy(chk).to(dev),
                    }
                )

        # Convex hull intersection precomputation
        avail = set(head.vertex_group_names) | set(head.mesh_component_names)
        mouth_groups = ("upper_lip_region", "lower_lip_region", "left_cheek_region", "right_cheek_region")
        self.hull_tests = []
        for cands, tname in (
            (("lower_teeth_and_gums", "lower_teeth"), "lower_teeth_intersection"),
            (("upper_teeth_and_gums", "upper_teeth"), "upper_teeth_intersection"),
        ):
            grp = next((g for g in cands if g in avail), None)
            if grp is not None:
                self.hull_tests.append(self._build_hull_test(head, grp, mouth_groups, 192, 1e8, tname))

        tongue_groups = [g for g in ("tongue_tip", "tongue_middle", "tongue_back") if g in avail]
        if not tongue_groups and "tongue" in avail:
            tongue_groups = ["tongue"]
        for grp in tongue_groups:
            self.hull_tests.append(self._build_hull_test(head, grp, mouth_groups, 400, 1e5, f"{grp}_intersection"))

    def _build_hull_test(self, head: GNMHeadTorch, hull_grp: str, query_grps, q_count: int, weight: float, name: str):
        tmpl = head.template_np
        h_idx = head.vertex_group_indices(hull_grp)
        h_tris = _compute_outward_hull_triangles(tmpl[h_idx], h_idx)
        h_uniq = np.unique(h_tris)
        q_idx = head.vertex_group_indices(*query_grps)
        if len(q_idx) > q_count:
            q_idx = q_idx[_furthest_point_sample(tmpl[q_idx], q_count)]
        dev = self.device
        return {
            "name": name,
            "weight": weight,
            "padding": 0.002,
            "hull_tris": torch.from_numpy(h_tris.astype(np.int64)).to(dev),
            "hull_verts": torch.from_numpy(h_uniq.astype(np.int64)).to(dev),
            "query_idx": torch.from_numpy(q_idx.astype(np.int64)).to(dev),
        }

    def sticky_lips(self, vertices: torch.Tensor) -> torch.Tensor:
        """Exact port of sticky_lips_loss (..., V, 3)."""
        sub_v = vertices[..., self.sl_sub_verts, :]  # (..., Vs, 3)
        sub_vd = sub_v.detach()
        bshape = sub_v.shape[:-2]

        Hu, Wu = self.sl_upper_local.shape
        Hl, Wl = self.sl_lower_local.shape

        up_d = sub_vd[..., self.sl_upper_local, :].reshape(*bshape, -1, 3)
        lo_d = sub_vd[..., self.sl_lower_local, :].reshape(*bshape, -1, 3)
        dists_sq = torch.sum((up_d.unsqueeze(-2) - lo_d.unsqueeze(-3)) ** 2, dim=-1)
        grid = dists_sq.reshape(*bshape, Hu, Wu, Hl, Wl)

        min_lo = grid.amin(dim=(-2, -1))  # (..., Hu, Wu)
        min_up = grid.amin(dim=(-4, -3))  # (..., Hl, Wl)
        c_up_idx = min_lo.argmin(dim=-2)  # (..., Wu)
        c_lo_idx = min_up.argmin(dim=-2)  # (..., Wl)

        idx_u_exp = c_up_idx.reshape(*bshape, 1, Wu, 1, 1).expand(*bshape, 1, Wu, Hl, Wl)
        d_up_peak = torch.gather(grid, -4, idx_u_exp).squeeze(-4).reshape(*bshape, Wu, -1)
        c_lo_pt = d_up_peak.argmin(dim=-1)  # (..., Wu)

        idx_l_exp = c_lo_idx.reshape(*bshape, 1, 1, 1, Wl).expand(*bshape, Hu, Wu, 1, Wl)
        d_lo_peak = torch.gather(grid, -2, idx_l_exp).squeeze(-2).movedim(-1, -3).reshape(*bshape, Wl, -1)
        c_up_pt = d_lo_peak.argmin(dim=-1)  # (..., Wl)

        normals = compute_vertex_normals_subset(sub_v, self.sl_local_tris, self.sl_sub_verts.shape[0])
        up_p = sub_v[..., self.sl_upper_local, :]
        lo_p = sub_v[..., self.sl_lower_local, :]
        up_n = normals[..., self.sl_upper_local, :]
        lo_n = normals[..., self.sl_lower_local, :]

        up_pf = up_p.reshape(*bshape, -1, 3)
        lo_pf = lo_p.reshape(*bshape, -1, 3)
        up_nf = up_n.reshape(*bshape, -1, 3)
        lo_nf = lo_n.reshape(*bshape, -1, 3)

        u_peak = torch.gather(up_p, -3, c_up_idx.unsqueeze(-2).unsqueeze(-1).expand(*bshape, 1, Wu, 3)).squeeze(-3)
        l_close_p = torch.gather(lo_pf, -2, c_lo_pt.unsqueeze(-1).expand(*bshape, Wu, 3))
        l_close_n = torch.gather(lo_nf, -2, c_lo_pt.unsqueeze(-1).expand(*bshape, Wu, 3))

        l_peak = torch.gather(lo_p, -3, c_lo_idx.unsqueeze(-2).unsqueeze(-1).expand(*bshape, 1, Wl, 3)).squeeze(-3)
        u_close_p = torch.gather(up_pf, -2, c_up_pt.unsqueeze(-1).expand(*bshape, Wl, 3))
        u_close_n = torch.gather(up_nf, -2, c_up_pt.unsqueeze(-1).expand(*bshape, Wl, 3))

        du = ((u_peak - l_close_p) * l_close_n).sum(dim=-1)
        dl = ((l_peak - u_close_p) * u_close_n).sum(dim=-1)

        def _ramp(x):
            rel = (x / self.sl_gap).clamp(0.0, 1.0)
            return 0.5 * (1.0 - torch.cos(math.pi * rel))

        pen = 2.0 * torch.stack([_ramp(du), _ramp(dl)], dim=-1)
        return pen.mean()

    def eyeball_losses(self, vertices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        contact_errs = []
        inter_errs = []
        for d in self.eyeball_data:
            sclera = vertices[..., d["sclera"], :]
            limbus = vertices[..., d["limbus"], :]
            apex = vertices[..., d["apex"], :]
            center = sclera.mean(dim=-2)
            radius = safe_norm_torch(sclera[..., 0, :] - sclera[..., 1, :], dim=-1) / 2.0
            cvec = apex - center
            bulge = safe_norm_torch(cvec, dim=-1) - radius
            opt_axis = safe_normalize_torch(cvec, dim=-1)
            lim_axis = safe_normalize_torch(limbus - center, dim=-1)
            lim_ang, lim_cos = safe_angle_between_torch(opt_axis, lim_axis)

            chk_pts = vertices[..., d["check"], :]
            chk_vec = chk_pts - center.unsqueeze(-2)
            chk_dist = safe_norm_torch(chk_vec, dim=-1)
            chk_dir = safe_normalize_torch(chk_vec, dim=-1)
            chk_ang, chk_cos = safe_angle_between_torch(chk_dir, opt_axis.unsqueeze(-2))

            safe_lim = torch.where(lim_ang <= 0.0, torch.ones_like(lim_ang), lim_ang)
            b_cos = torch.cos(chk_ang / safe_lim.unsqueeze(-1) * math.pi)
            b_off = torch.where(
                lim_ang.unsqueeze(-1) <= 0.0,
                torch.zeros_like(b_cos),
                0.5 * (1.0 + b_cos) * bulge.unsqueeze(-1),
            )
            surf = radius.unsqueeze(-1).expand_as(chk_cos)
            surf = torch.where(lim_cos.unsqueeze(-1) < chk_cos, surf + b_off, surf)
            err = d["offset"] + surf - chk_dist
            if d["kind"] == "intersection":
                err = err.clamp_min(0.0)
                inter_errs.append(err * err)
            else:
                contact_errs.append(err * err)
        return torch.cat(contact_errs, dim=-1).mean(), torch.cat(inter_errs, dim=-1).mean()

    def convex_hull_loss(self, vertices: torch.Tensor, test: dict) -> torch.Tensor:
        pv = vertices[..., test["hull_tris"], :]  # (B, T, 3, 3)
        hp = vertices[..., test["hull_verts"], :]  # (B, U, 3)
        qp = vertices[..., test["query_idx"], :]   # (B, Q, 3)

        v0 = pv[..., 0, :]
        e1 = pv[..., 1, :] - v0
        e2 = pv[..., 2, :] - v0
        min_sq = _FP32_EPS ** 2
        ue1 = safe_normalize_torch(e1, dim=-1)
        ue2 = safe_normalize_torch(e2, dim=-1)
        rn = torch.linalg.cross(ue1, ue2, dim=-1)
        degen = ((e1 * e1).sum(-1) <= min_sq) | ((e2 * e2).sum(-1) <= min_sq) | ((rn * rn).sum(-1) <= min_sq)
        normals = safe_normalize_torch(rn, dim=-1)

        centroid = hp.mean(dim=-2, keepdim=True)
        out_dots = (normals * (v0 - centroid)).sum(dim=-1)
        sign = torch.where(out_dots < 0.0, -1.0, 1.0)
        normals = normals * sign.unsqueeze(-1)

        support = torch.einsum("bti,bui->btu", normals, hp).amax(dim=-1)  # (B, T)
        dists = torch.einsum("bti,bqi->bqt", normals, qp) - support.unsqueeze(-2)
        dists = torch.where(degen.unsqueeze(-2), torch.full_like(dists, -1e9), dists)
        all_degen = degen.all(dim=-1, keepdim=True)
        signed = torch.where(all_degen, torch.zeros_like(dists[..., 0]), dists.amax(dim=-1))
        pen = (signed - test["padding"]).clamp_max(0.0)
        return (pen * pen).mean()

    def evaluate_terms(
        self,
        *,
        identity: torch.Tensor,
        expression: torch.Tensor,
        rotations: torch.Tensor,
        translation: torch.Tensor,
        vertices: torch.Tensor,
        joint_transforms: torch.Tensor,
        just_expr_verts: torch.Tensor,
        landmarks_2d_pred: torch.Tensor,
        landmarks_2d_target: torch.Tensor,
        landmarks_weights: torch.Tensor,
        expr_prior_w: float,
        id_prior_w: float,
        use_temporal: bool,
        smoothing: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Returns weighted loss terms dictionary matching `build_face_loss`."""
        terms: dict[str, torch.Tensor] = {}

        # Landmark reprojection (normalize_weights=False, L2Robustifier, weight=2.0)
        valid = landmarks_weights > 0.0
        safe_tgt = torch.where(valid.unsqueeze(-1), landmarks_2d_target, landmarks_2d_pred.detach())
        diff = landmarks_2d_pred - safe_tgt
        coord_loss = landmarks_weights.unsqueeze(-1) * (diff * diff)
        v_cnt = valid.to(coord_loss.dtype).sum()
        lm_loss = coord_loss.sum() / (2.0 * v_cnt).clamp_min(1e-12)
        terms["landmark_reprojection"] = 2.0 * lm_loss

        # Priors
        terms["identity_prior"] = id_prior_w * (identity * identity * self.id_comp_weights).mean()
        terms["expression_prior"] = expr_prior_w * (expression * expression).mean()
        if self.pose_prior_idx is not None:
            pr = rotations[..., self.pose_prior_idx, :]
            terms["pose_prior"] = 1e-1 * (pr * pr).mean()

        # Temporal terms
        if use_temporal and expression.shape[0] > 1:
            R_diff = torch.diff(joint_transforms[..., :3, :3], n=1, dim=0)
            pj = (R_diff * R_diff).mean(dim=(-2, -1)) * self.temporal_joint_weights
            terms["pose_temporal"] = 1.0 * pj.mean()

            t_diff = torch.diff(translation, n=1, dim=0)
            terms["translation_temporal"] = 1e4 * (t_diff * t_diff).mean()

            if smoothing > 0.0:
                vv = torch.diff(just_expr_verts, n=1, dim=0)
                terms["temporal_vertex_velocity"] = (5e4 * smoothing) * (vv * vv).mean()
                if expression.shape[0] > 2:
                    va = torch.diff(just_expr_verts, n=2, dim=0)
                    terms["temporal_vertex_acceleration"] = (5e4 * smoothing) * (va * va).mean()

        # Anatomical terms
        if self.include_anatomical:
            terms["sticky_lips"] = 1e-3 * self.sticky_lips(vertices)
            ec, ei = self.eyeball_losses(vertices)
            terms["eyeball_contact"] = 1e5 * ec
            terms["eyeball_intersection"] = 1e5 * ei
            for test in self.hull_tests:
                terms[test["name"]] = test["weight"] * self.convex_hull_loss(vertices, test)

        return terms


# --------------------------------------------------------------------------
# Warmup-cosine learning rate schedule matching google-gnm presets
# --------------------------------------------------------------------------

def _warmup_cosine_lr(step: int, num_steps: int) -> float:
    if num_steps <= 1:
        return 1e-3
    warmup = max(1, round(num_steps * 0.05))
    if step < warmup:
        return 1e-3 + (3e-2 - 1e-3) * (step / warmup)
    decay_steps = max(1, num_steps - warmup)
    prog = min(1.0, (step - warmup) / decay_steps)
    return 6e-4 + 0.5 * (3e-2 - 6e-4) * (1.0 + math.cos(math.pi * prog))


def _project_pinhole(pts_3d: torch.Tensor, focal: torch.Tensor, principal: torch.Tensor) -> torch.Tensor:
    norm_x = safe_div_torch(pts_3d[..., 0], pts_3d[..., 2])
    norm_y = safe_div_torch(pts_3d[..., 1], pts_3d[..., 2])
    px = focal[0] * norm_x + principal[0]
    py = focal[1] * norm_y + principal[1]
    return torch.stack([px, py], dim=-1)


def fit_face_sequence(
    head: GNMHeadTorch,
    loss_suite: FaceLossTorch,
    *,
    landmarks_2d: np.ndarray,
    landmarks_weights: np.ndarray,
    landmark_indices: np.ndarray,
    image_size: tuple[int, int],
    init_identity: np.ndarray,
    init_expression: np.ndarray,
    init_rotations: np.ndarray,
    init_translation: np.ndarray,
    cal_steps: int = 150,
    temp_steps: int = 200,
    expr_freedom: float = 1.0,
    smoothing: float = 1.0,
    identity_rigidity: float = 1.0,
    temporal_chunk: int = 0,
    on_progress: Callable[[float], None] | None = None,
    check_interrupted: Callable[[], None] | None = None,
) -> dict[str, np.ndarray]:
    """Two-stage Adam optimizer matching `video_preset` in google-gnm.

    Exits ComfyUI's `torch.inference_mode()` so autograd works inside nodes.
    """
    with torch.inference_mode(False), torch.enable_grad():
        return _fit_face_sequence_impl(
            head, loss_suite,
            landmarks_2d=landmarks_2d, landmarks_weights=landmarks_weights,
            landmark_indices=landmark_indices, image_size=image_size,
            init_identity=init_identity, init_expression=init_expression,
            init_rotations=init_rotations, init_translation=init_translation,
            cal_steps=cal_steps, temp_steps=temp_steps,
            expr_freedom=expr_freedom, smoothing=smoothing,
            identity_rigidity=identity_rigidity, temporal_chunk=temporal_chunk,
            on_progress=on_progress, check_interrupted=check_interrupted,
        )


def _fit_face_sequence_impl(
    head: GNMHeadTorch,
    loss_suite: FaceLossTorch,
    *,
    landmarks_2d: np.ndarray,
    landmarks_weights: np.ndarray,
    landmark_indices: np.ndarray,
    image_size: tuple[int, int],
    init_identity: np.ndarray,
    init_expression: np.ndarray,
    init_rotations: np.ndarray,
    init_translation: np.ndarray,
    cal_steps: int = 150,
    temp_steps: int = 200,
    expr_freedom: float = 1.0,
    smoothing: float = 1.0,
    identity_rigidity: float = 1.0,
    temporal_chunk: int = 0,
    on_progress: Callable[[float], None] | None = None,
    check_interrupted: Callable[[], None] | None = None,
) -> dict[str, np.ndarray]:
    """Two-stage Adam optimizer matching `video_preset` in google-gnm."""
    dev = head.device_obj
    T = landmarks_2d.shape[0]
    W, H = float(image_size[0]), float(image_size[1])
    ef = max(1e-3, float(expr_freedom))
    sm = max(0.0, float(smoothing))
    ir = max(1e-3, float(identity_rigidity))

    lm_idx = torch.from_numpy(np.asarray(landmark_indices, np.int64)).to(dev)
    lm_2d_all = torch.from_numpy(np.asarray(landmarks_2d, np.float32)).to(dev)
    lm_w_all = torch.from_numpy(np.asarray(landmarks_weights, np.float32)).to(dev)
    principal = torch.tensor([W / 2.0, H / 2.0], dtype=torch.float32, device=dev)

    id_t = torch.from_numpy(np.asarray(init_identity, np.float32).reshape(1, -1).copy()).to(dev)
    expr_t = torch.from_numpy(np.asarray(init_expression, np.float32).copy()).to(dev)
    rot_t = torch.from_numpy(np.asarray(init_rotations, np.float32).copy()).to(dev)
    trans_t = torch.from_numpy(np.asarray(init_translation, np.float32).copy()).to(dev)
    focal_t = torch.tensor([max(W, H), max(W, H)], dtype=torch.float32, device=dev)

    # ---- Stage 1: Calibration (shared identity + focal length on up to 32 keyframes) ----
    kf = np.unique(np.linspace(0, T - 1, min(32, T), dtype=np.int32))
    kf_t = torch.from_numpy(kf.astype(np.int64)).to(dev)

    p_id = id_t.clone().requires_grad_(True)
    p_expr_k = expr_t[kf_t].clone().requires_grad_(True)
    p_rot_k = rot_t[kf_t].clone().requires_grad_(True)
    p_trans_k = trans_t[kf_t].clone().requires_grad_(True)
    p_focal = focal_t.clone().requires_grad_(True)

    opt1 = torch.optim.Adam([p_id, p_expr_k, p_rot_k, p_trans_k, p_focal], lr=1e-3, betas=(0.95, 0.99), eps=1e-8)
    tgt_k = lm_2d_all[kf_t]
    w_k = lm_w_all[kf_t]
    for step in range(cal_steps):
        if check_interrupted and (step % 10 == 0):
            check_interrupted()
        lr = _warmup_cosine_lr(step, cal_steps)
        for g in opt1.param_groups:
            g["lr"] = lr
        opt1.zero_grad(set_to_none=True)
        verts, jt, jev = head.forward(p_id, p_expr_k, p_rot_k, p_trans_k)
        proj = _project_pinhole(verts[:, lm_idx, :], p_focal.clamp_min(1.0), principal)
        terms = loss_suite.evaluate_terms(
            identity=p_id, expression=p_expr_k, rotations=p_rot_k, translation=p_trans_k,
            vertices=verts, joint_transforms=jt, just_expr_verts=jev,
            landmarks_2d_pred=proj, landmarks_2d_target=tgt_k, landmarks_weights=w_k,
            expr_prior_w=1.0 / ef, id_prior_w=1e-3 * ir, use_temporal=False, smoothing=sm,
        )
        loss = sum(terms.values())
        loss.backward()
        opt1.step()
        if on_progress and (step % 10 == 0 or step == cal_steps - 1):
            on_progress(0.5 * (step + 1) / max(1, cal_steps))

    id_fixed = p_id.detach()
    focal_fixed = p_focal.detach().clamp_min(1.0)
    with torch.no_grad():
        expr_t[kf_t] = p_expr_k.detach()
        rot_t[kf_t] = p_rot_k.detach()
        trans_t[kf_t] = p_trans_k.detach()

    # ---- Stage 2: Temporal fitting (frozen identity & focal length) ----
    if temporal_chunk > 0 and T > temporal_chunk:
        overlap = 1
        stride = max(1, temporal_chunk - overlap)
        bounds = []
        s = 0
        while s < max(T - overlap, 1):
            e = s + temporal_chunk
            if e >= T:
                cs = max(0, T - temporal_chunk)
                bounds.append((cs, T, 0 if s == 0 else (s + overlap - cs)))
                break
            bounds.append((s, e, 0 if s == 0 else overlap))
            s += stride
    else:
        bounds = [(0, T, 0)]

    n_chunks = len(bounds)
    for ci, (s, e, freeze_lead) in enumerate(bounds):
        p_expr = expr_t[s:e].clone().requires_grad_(True)
        p_rot = rot_t[s:e].clone().requires_grad_(True)
        p_trans = trans_t[s:e].clone().requires_grad_(True)
        tgt_c = lm_2d_all[s:e]
        w_c = lm_w_all[s:e]

        opt2 = torch.optim.Adam([p_expr, p_rot, p_trans], lr=1e-3, betas=(0.95, 0.99), eps=1e-8)
        for step in range(temp_steps):
            if check_interrupted and (step % 10 == 0):
                check_interrupted()
            lr = _warmup_cosine_lr(step, temp_steps)
            for g in opt2.param_groups:
                g["lr"] = lr
            opt2.zero_grad(set_to_none=True)
            verts, jt, jev = head.forward(id_fixed, p_expr, p_rot, p_trans)
            proj = _project_pinhole(verts[:, lm_idx, :], focal_fixed, principal)
            terms = loss_suite.evaluate_terms(
                identity=id_fixed, expression=p_expr, rotations=p_rot, translation=p_trans,
                vertices=verts, joint_transforms=jt, just_expr_verts=jev,
                landmarks_2d_pred=proj, landmarks_2d_target=tgt_c, landmarks_weights=w_c,
                expr_prior_w=5e-2 / ef, id_prior_w=1e-3 * ir, use_temporal=True, smoothing=sm,
            )
            loss = sum(terms.values())
            loss.backward()
            if freeze_lead > 0:
                if p_expr.grad is not None:
                    p_expr.grad[:freeze_lead] = 0.0
                if p_rot.grad is not None:
                    p_rot.grad[:freeze_lead] = 0.0
                if p_trans.grad is not None:
                    p_trans.grad[:freeze_lead] = 0.0
            opt2.step()
            if on_progress and (step % 10 == 0 or step == temp_steps - 1):
                on_progress(0.5 + 0.5 * (ci + (step + 1) / max(1, temp_steps)) / n_chunks)

        with torch.no_grad():
            expr_t[s:e] = p_expr.detach()
            rot_t[s:e] = p_rot.detach()
            trans_t[s:e] = p_trans.detach()

    f_np = focal_fixed.cpu().numpy().astype(np.float32)
    K = np.array([[f_np[0], 0.0, W / 2.0], [0.0, f_np[1], H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return {
        "identity": id_fixed[0].cpu().numpy().astype(np.float32),
        "expression_pca": expr_t.cpu().numpy().astype(np.float32),
        "rotations": rot_t.cpu().numpy().astype(np.float32),
        "translation": trans_t.cpu().numpy().astype(np.float32),
        "extrinsics": np.eye(4, dtype=np.float32),
        "intrinsics": K,
    }
