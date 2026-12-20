"""Original Mitsuba 3 CPU renderer (legacy path, exact original look)."""
import numpy as np


def _compute_vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(v)
    np.add.at(vn, f[:, 0], fn)
    np.add.at(vn, f[:, 1], fn)
    np.add.at(vn, f[:, 2], fn)
    vn /= (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-9)
    return vn


class SilkyHeadRenderer:
    """Zero-noise silky-smooth Mitsuba head-only renderer with crisp white sclera & black pupils."""

    def __init__(self, gnm_np):
        import mitsuba as mi
        mi.set_variant("llvm_ad_rgb")
        self.mi = mi

        v_temp = gnm_np.template_vertex_positions
        g = {n: gnm_np.vertex_groups[i] > 0 for i, n in enumerate(gnm_np.vertex_group_names)}
        tris = np.asarray(gnm_np.triangles, dtype=np.uint32)

        keep_v = ~g["eye_exteriors"]
        y_cut = 0.176 + 0.28 * np.maximum(0.0, 0.015 - v_temp[:, 2])
        keep_v = keep_v & (v_temp[:, 1] >= y_cut)
        self.tris_head = tris[keep_v[tris].all(axis=1)]
        self.num_verts = len(v_temp)

        vcol = np.tile(np.array([0.26, 0.44, 0.78], dtype=np.float32), (self.num_verts, 1))
        for k in ("left_brow_region", "right_brow_region"):
            if k in g:
                vcol[g[k]] = np.array([0.10, 0.19, 0.38], dtype=np.float32)
        for k in ("eyelid_thickness", "eyelid_shrinkwrap"):
            if k in g:
                vcol[g[k]] = np.array([0.07, 0.12, 0.24], dtype=np.float32)
        for k in ("upper_lip", "lower_lip"):
            if k in g:
                vcol[g[k]] = np.array([0.16, 0.28, 0.56], dtype=np.float32)
        if "scleras" in g:
            vcol[g["scleras"]] = np.array([0.92, 0.94, 0.98], dtype=np.float32)
        if "irises" in g:
            vcol[g["irises"]] = np.array([0.08, 0.16, 0.32], dtype=np.float32)
        if "pupils" in g:
            vcol[g["pupils"]] = np.array([0.005, 0.005, 0.005], dtype=np.float32)
        if "mouth_sock" in g:
            vcol[g["mouth_sock"]] = np.array([0.03, 0.05, 0.10], dtype=np.float32)
        if "gums" in g:
            vcol[g["gums"]] = np.array([0.14, 0.20, 0.36], dtype=np.float32)
        if "tongue" in g:
            vcol[g["tongue"]] = np.array([0.20, 0.26, 0.48], dtype=np.float32)
        if "teeth" in g:
            vcol[g["teeth"]] = np.array([0.88, 0.90, 0.94], dtype=np.float32)
        self.vcol_flat = vcol.ravel()

        self.bsdf = mi.load_dict({"type": "diffuse", "reflectance": {"type": "mesh_attribute", "name": "vertex_color"}})
        self._scene_cache = {}

    def _get_scene(self, W: int, H: int, fov_x: float):
        mi = self.mi
        key = (W, H, round(fov_x, 2))
        if key not in self._scene_cache:
            if len(self._scene_cache) > 8:
                self._scene_cache.clear()
            props = mi.Properties()
            props["bsdf"] = self.bsdf
            mesh = mi.Mesh(
                "head",
                vertex_count=self.num_verts,
                face_count=len(self.tris_head),
                props=props,
                has_vertex_normals=True,
                has_vertex_texcoords=False,
            )
            mesh.add_attribute("vertex_color", 3, self.vcol_flat)
            mp = mi.traverse(mesh)
            mp["faces"] = mi.UInt32(self.tris_head.ravel())
            mp.update()

            scene = mi.load_dict({
                "type": "scene",
                "integrator": {"type": "direct", "emitter_samples": 1, "bsdf_samples": 0, "hide_emitters": True},
                "sensor": {
                    "type": "perspective",
                    "fov": fov_x,
                    "fov_axis": "x",
                    "to_world": mi.ScalarTransform4f.look_at(origin=[0, 0, 0], target=[0, 0, 1], up=[0, 1, 0]),
                    "film": {"type": "hdrfilm", "width": W, "height": H, "pixel_format": "rgba", "rfilter": {"type": "gaussian"}},
                    "sampler": {"type": "independent", "sample_count": 2},
                },
                "key": {"type": "directional", "direction": [0.35, -0.45, 0.82], "irradiance": {"type": "rgb", "value": 2.9}},
                "head": mesh,
            })
            self._scene_cache[key] = (scene, mi.traverse(scene))
        return self._scene_cache[key]

    def render_dual(self, verts_world: np.ndarray, E_4x4: np.ndarray, K_3x3: np.ndarray, W: int, H: int, bg_rgb: np.ndarray):
        mi = self.mi
        fx = float(K_3x3[0, 0])
        fov_x = float(np.degrees(2.0 * np.arctan(W / (2.0 * fx))))
        scene, sp = self._get_scene(W, H, fov_x)

        vc = verts_world @ E_4x4[:3, :3].T + E_4x4[:3, 3][None, :]
        vc[:, 0] *= -1.0
        vc[:, 1] *= -1.0
        vn = _compute_vertex_normals(vc, self.tris_head)

        sp["head.vertex_positions"] = mi.Float(vc.ravel())
        sp["head.vertex_normals"] = mi.Float(vn.ravel())
        sp.update()

        img_rgba = np.asarray(mi.render(scene, spp=2))
        alpha = np.clip(img_rgba[..., 3:4], 0.0, 1.0)
        lin = np.clip(img_rgba[..., :3] + 0.09 * alpha * np.array([0.22, 0.38, 0.74], dtype=np.float32), 0.0, 1.0)
        rgb = np.clip(np.power(lin, 1.0 / 2.2) * 255.0, 0, 255).astype(np.uint8)

        mesh_only = np.clip(rgb.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
        overlay = np.clip(bg_rgb.astype(np.float32) * (1.0 - alpha) + rgb.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
        return overlay, mesh_only
