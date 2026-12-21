"""GNM v4 forward pass in numpy, in the ComfyUI process (the editor's exact preview).

The same function as Google's GNM (`gnm.shape.gnm_common`): template + identity and expression bases, joints from
the identity, pose correctives from the joint rotation matrices, then linear blend skinning over the 4 joints
(neck -> head -> left eye, right eye). One frame takes a few tens of milliseconds, so the Face Editor can show any
change of the GNM parameters (expressions, joint rotations, root translation, identity) exactly while dragging; the
final mesh still comes from the GNM worker.
"""
from __future__ import annotations

import numpy as np

JOINTS = ("neck", "head", "left_eye", "right_eye")


def rotmat(aa: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Axis-angle (..., 3) -> rotation matrices (..., 3, 3), Rodrigues (as GNM)."""
    aa = np.asarray(aa, np.float64)
    ang = np.sqrt(np.maximum((aa * aa).sum(-1, keepdims=True), eps))
    ax = aa / ang
    s, c = np.sin(ang)[..., None], np.cos(ang)[..., None]
    K = np.zeros(aa.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2] = -ax[..., 2], ax[..., 1]
    K[..., 1, 0], K[..., 1, 2] = ax[..., 2], -ax[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -ax[..., 1], ax[..., 0]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def axis_angle(R: np.ndarray) -> np.ndarray:
    """Rotation matrices (..., 3, 3) -> axis-angle (..., 3)."""
    R = np.asarray(R, np.float64)
    cos = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1.0, 1.0)
    ang = np.arccos(cos)
    v = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    s = np.sin(ang)
    small = s < 1e-6
    scale = np.where(small, 0.5, ang / (2 * np.where(small, 1.0, s)))
    return v * scale[..., None]


def euler_offset(yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0) -> np.ndarray:
    """A joint offset in GNM's model frame (x = the subject's left, y up, z towards the viewer), degrees.
    yaw > 0 turns towards the subject's left, pitch > 0 looks up, roll > 0 tilts the top towards the subject's left."""
    y, p, r = np.radians([yaw, pitch, roll])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(-p), -np.sin(-p)], [0, np.sin(-p), np.cos(-p)]])
    Rz = np.array([[np.cos(-r), -np.sin(-r), 0], [np.sin(-r), np.cos(-r), 0], [0, 0, 1]])
    return Rz @ Rx @ Ry


class GNMForward:
    def __init__(self, path: str):
        d = np.load(path, allow_pickle=True)
        f = np.float32
        self.template = d["template_vertex_positions"].astype(f)
        self.id_basis = d["vertex_identity_basis"].astype(f)             # (I, V, 3)
        self.expr_basis = d["expression_basis"].astype(f)                # (E, V, 3)
        self.joint_template = d["template_joint_positions"].astype(np.float64)
        self.joint_id_basis = d["joint_identity_basis"].astype(np.float64)
        self.parents = [int(p) for p in d["joint_parent_indices"]]
        self.weights = d["skinning_weights"].astype(np.float64)          # (J, V)
        pcr = d["pose_correctives_regressor"]
        self.correctives = None if pcr is None or pcr.size == 0 else pcr.astype(f)  # (J*9, V*3)
        self.expression_names = [str(x) for x in d["expression_names"]]
        self.vertex_group_names = [str(x) for x in d["vertex_group_names"]]
        self.vertex_groups = d["vertex_groups"]
        self._bind_id: dict = {}

    @property
    def expression_dim(self) -> int:
        return self.expr_basis.shape[0]

    @property
    def identity_dim(self) -> int:
        return self.id_basis.shape[0]

    def group(self, name: str) -> np.ndarray:
        if name not in self.vertex_group_names:
            return np.zeros(self.template.shape[0], bool)
        return np.asarray(self.vertex_groups[self.vertex_group_names.index(name)]) > 0.5

    def _identity_part(self, identity: np.ndarray):
        key = np.asarray(identity, np.float32).tobytes()
        hit = self._bind_id.get(key)
        if hit is None:
            idn = np.asarray(identity, np.float32)
            verts = self.template + np.tensordot(idn, self.id_basis, axes=(0, 0))
            joints = self.joint_template + np.tensordot(idn.astype(np.float64), self.joint_id_basis, axes=(0, 0))
            hit = (verts, joints)
            if len(self._bind_id) > 4:
                self._bind_id.pop(next(iter(self._bind_id)))
            self._bind_id[key] = hit
        return hit

    def joint_world(self, joints: np.ndarray, rotations: np.ndarray, translation: np.ndarray) -> np.ndarray:
        """(J, 4, 4) world transforms of the joints (forward kinematics as GNM)."""
        Rm = rotmat(rotations)
        J = len(self.parents)
        out = []
        for j in range(J):
            T = np.eye(4)
            T[:3, :3] = Rm[j]
            T[:3, 3] = joints[0] + translation if j == 0 else joints[j] - joints[self.parents[j]]
            out.append(T if j == 0 else out[self.parents[j]] @ T)
        return np.stack(out)

    def __call__(self, identity, expression, rotations, translation) -> np.ndarray:
        """(V, 3) world-space vertices of one frame."""
        bind, joints = self._identity_part(identity)
        v = bind + np.tensordot(np.asarray(expression, np.float32), self.expr_basis, axes=(0, 0))
        rot = np.asarray(rotations, np.float64).reshape(-1, 3)
        if self.correctives is not None:
            feats = (rotmat(rot) - np.eye(3)).reshape(-1).astype(np.float32)
            v = v + (feats @ self.correctives).reshape(-1, 3)
        W = self.joint_world(joints, rot, np.asarray(translation, np.float64))
        Rw, tw = W[:, :3, :3], W[:, :3, 3]
        tb = tw - np.einsum("jmn,jn->jm", Rw, joints)
        Rv = np.einsum("jv,jmn->vmn", self.weights, Rw)
        tv = self.weights.T @ tb
        return (np.einsum("vmn,vn->vm", Rv, v.astype(np.float64)) + tv).astype(np.float32)

    def joint_rotations_world(self, identity, rotations, translation) -> np.ndarray:
        """(J, 3, 3) world rotation of each joint (how an expression offset under that joint turns)."""
        _, joints = self._identity_part(identity)
        return self.joint_world(joints, np.asarray(rotations, np.float64).reshape(-1, 3),
                                np.asarray(translation, np.float64))[:, :3, :3]


def _points_impl(self, idx, identity, expression, rotations, translation) -> np.ndarray:
    """(n, 3) world positions of a few vertices only (cheap: for solves over the editor's points)."""
    idx = np.asarray(idx, np.int64)
    idn = np.asarray(identity, np.float32)
    _, joints = self._identity_part(identity)
    v = (self.template[idx] + np.tensordot(idn, self.id_basis[:, idx], axes=(0, 0))
         + np.tensordot(np.asarray(expression, np.float32), self.expr_basis[:, idx], axes=(0, 0))).astype(np.float64)
    rot = np.asarray(rotations, np.float64).reshape(-1, 3)
    if self.correctives is not None:
        feats = (rotmat(rot) - np.eye(3)).reshape(-1)
        cols = (idx[:, None] * 3 + np.arange(3)[None]).reshape(-1)
        v = v + (feats @ self.correctives[:, cols].astype(np.float64)).reshape(-1, 3)
    W = self.joint_world(joints, rot, np.asarray(translation, np.float64))
    Rw, tw = W[:, :3, :3], W[:, :3, 3]
    tb = tw - np.einsum("jmn,jn->jm", Rw, joints)
    w = self.weights[:, idx]
    Rv = np.einsum("jv,jmn->vmn", w, Rw)
    return np.einsum("vmn,vn->vm", Rv, v) + w.T @ tb


def _vertex_rotations_impl(self, idx, identity, rotations, translation) -> np.ndarray:
    """(n, 3, 3) blended skinning rotation of a few vertices (how an expression offset there turns)."""
    Rw = self.joint_rotations_world(identity, rotations, translation)
    return np.einsum("jv,jmn->vmn", self.weights[:, np.asarray(idx, np.int64)], Rw)


GNMForward.points = _points_impl
GNMForward.vertex_rotations = _vertex_rotations_impl
