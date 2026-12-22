"""Self-contained Google GNM v4 worker for ComfyUI-MFM.

Runs in its own venv (JAX CUDA + LiteRT), separate from ComfyUI's PyTorch.

- Downloads the GNM v4 / GLR v4 / GMR v4 models on first run into the folder
  given by `MFM_CACHE_ROOT` (the node passes `<ComfyUI>/models/mfm_gnm_v4`).
- Tracks faces with several LiteRT model instances in parallel threads.
- Fits the whole clip in one sequence, with every optimizer step of a stage
  fused into a single jitted loop on the GPU.
- Writes the posed vertices in camera space; the ComfyUI process rasterizes
  them on its GPU (see `mfm_render.py`). The legacy Mitsuba CPU renderer stays
  available with `--renderer mitsuba`.

Protocol (stdout): `__MFM_PROGRESS__ <0..1> <stage>` lines while working and
one `__MFM_RESULT__ {json}` line per request in daemon mode.
"""
import argparse
import concurrent.futures as futures
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

_NODE_DIR = Path(__file__).resolve().parent
_CACHE_ROOT = Path(os.environ.get("MFM_CACHE_ROOT") or (_NODE_DIR / "models"))
_CACHE_ROOT.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("OMP_NUM_THREADS", "12")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0")
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_CACHE_ROOT / "jax_cache"))
os.environ.setdefault("GNM_CACHE_DIR", str(_CACHE_ROOT / "gnm_cache"))

# JAX CUDA 12 MUST initialize before ai_edge_litert / gnm / mitsuba
import jax
import jax.numpy as jnp

EXIT_NO_GPU = 17


def _check_backend() -> str:
    """JAX silently falls back to CPU when its CUDA plugin fails to start.

    Exit with EXIT_NO_GPU so the node can restart the worker, unless CPU was
    allowed explicitly (the node does that after retries, or when the GPU has
    no room).
    """
    backend = jax.default_backend()
    has_gpu = any(os.path.exists(p) for p in ("/dev/nvidia0", "/dev/dxg"))
    if backend != "gpu" and has_gpu and os.environ.get("MFM_ALLOW_CPU") != "1":
        print(f"[MFM] JAX started on '{backend}' although a GPU is present; asking for a restart.", flush=True)
        sys.exit(EXIT_NO_GPU)
    return backend


_BACKEND = _check_backend()
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.5)

import cv2  # noqa: E402

cv2.setNumThreads(1)  # the worker parallelizes with its own thread pools
import numpy as np  # noqa: E402


def _progress(frac: float, stage: str) -> None:
    print(f"__MFM_PROGRESS__ {max(0.0, min(1.0, frac)):.4f} {stage}", flush=True)


def _pval(param):
    return np.asarray(param.value if hasattr(param, "value") else param)


def _num_threads() -> int:
    return max(1, os.cpu_count() or 4)


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------

_MODELS_CACHE: dict = {}


def _landmark_model(num_threads: int | None = None, preset: str = "edge_xxs"):
    from gnm.prediction.models import catalog
    from gnm.prediction.predictors import landmarks
    from gnm.prediction.predictors.backends import tflite
    from gnm.shape import gnm_numpy

    lm_preset = catalog.LandmarkModelPreset.VIT_LARGE if preset == "vit_large" else catalog.LandmarkModelPreset.EDGE_XXS
    kw = {"backend_options": tflite.TFLiteOptions(num_threads=num_threads)} if num_threads else {}
    return landmarks.LandmarkModel.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
        preset=lm_preset,
        **kw,
    )


def _log_downloads() -> None:
    """Print every model file the GNM library downloads on first use (ComfyUI logs the worker's [MFM] lines)."""
    if _MODELS_CACHE.get("_download_log"):
        return
    _MODELS_CACHE["_download_log"] = True

    def wrap(module, name):
        orig = getattr(module, name, None)
        if orig is None:
            return

        def download(url, destination, *a, **k):
            print(f"[MFM] Downloading a GNM v4 model (first use, once): {url} -> {destination}", flush=True)
            t0 = time.time()
            out = orig(url, destination, *a, **k)
            try:
                mb = os.path.getsize(str(destination)) / 2**20
            except OSError:
                mb = 0.0
            print(f"[MFM] Downloaded {os.path.basename(str(destination))} ({mb:.0f} MB) in {time.time() - t0:.0f}s", flush=True)
            return out

        setattr(module, name, download)

    try:
        from gnm.prediction.models import checkpoint_staging
        from gnm.shape.oss_data_loaders import oss_data_loaders

        wrap(checkpoint_staging, "download_file")
        wrap(oss_data_loaders, "_download_file")
    except Exception as e:  # logging only: never block the models
        print(f"[MFM] (download log unavailable: {e})", flush=True)


def _get_models(need_extract: bool = True, landmark_preset: str = "edge_xxs"):
    """Load (and keep, in daemon mode) the GNM v4 models."""
    from gnm.prediction import gnm_loader
    from gnm.shape import gnm_jax, gnm_numpy

    _log_downloads()

    if "gnm_np" not in _MODELS_CACHE:
        gnm_np = gnm_loader.load_gnm_from_remote(
            gnm_numpy.GNM, version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD
        )
        _MODELS_CACHE["gnm_np"] = gnm_np
        _MODELS_CACHE["gnm_jnp"] = gnm_jax.GNM.from_gnm(gnm_np)
        _write_topology(gnm_np)

    if need_extract and "landmark_models" not in _MODELS_CACHE:
        from gnm.prediction.models import catalog
        from gnm.prediction.predictors import gmr
        from gnm.prediction.predictors.backends import tflite

        # Several LiteRT instances: inference releases the GIL, so threads scale.
        n_inst = max(1, min(8, _num_threads() // 4))
        per = max(1, _num_threads() // n_inst)
        _MODELS_CACHE["landmark_models"] = [_landmark_model(per) for _ in range(n_inst)]
        conn_file = _CACHE_ROOT / "connectivity_729.npy"
        lm0 = _MODELS_CACHE["landmark_models"][0]
        if not conn_file.exists() and lm0.decoder.metadata.connectivity:
            links = lm0.decoder.metadata.connectivity
            np.save(conn_file, np.asarray([[link.first, link.second] for link in links], dtype=np.int32))
        _MODELS_CACHE["gmr_model"] = gmr.GMRModel.from_remote(
            version=gnm_numpy.GNMMajorVersion.V4,
            variant=gnm_numpy.GNMVariant.HEAD,
            preset=catalog.GMRModelPreset.VIT_LARGE,
            signature="inference_with_camera_to_image",
            backend_options=tflite.TFLiteOptions(num_threads=min(16, _num_threads())),
        )

    if need_extract and landmark_preset == "vit_large" and "landmark_model_vit_large" not in _MODELS_CACHE:
        _progress(0.015, "loading GLR vit_large")
        _MODELS_CACHE["landmark_model_vit_large"] = _landmark_model(
            num_threads=min(16, _num_threads()), preset="vit_large"
        )
    return _MODELS_CACHE


def _dense_landmark_model(m: dict, pool, landmark_preset: str):
    """Single multi-threaded ViT-Large instance when requested, else parallel edge_xxs instances."""
    if landmark_preset == "vit_large" and "landmark_model_vit_large" in m:
        return m["landmark_model_vit_large"]
    return _ParallelLandmarkModel(m["landmark_models"], pool)


def _write_topology(gnm_np) -> None:
    """Static mesh data for the GPU renderer in the ComfyUI process."""
    path = _CACHE_ROOT / "topology.npz"
    if path.exists():
        with np.load(path) as old:
            if "triangle_uvs" in old.files:
                return
    names = list(gnm_np.vertex_group_names)
    groups = np.stack([np.asarray(gnm_np.vertex_groups[i]) > 0 for i in range(len(names))])
    tmp = path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        triangles=np.asarray(gnm_np.triangles, dtype=np.int32),
        template=np.asarray(gnm_np.template_vertex_positions, dtype=np.float32),
        group_names=np.array(names),
        groups=groups,
        triangle_uvs=np.asarray(gnm_np.triangle_uvs, dtype=np.float32),
        triangle_udims=np.asarray(gnm_np.triangle_udim_tiles, dtype=np.int32),
    )
    os.replace(tmp, path)


def _get_official_connectivity() -> np.ndarray | None:
    conn_file = _CACHE_ROOT / "connectivity_729.npy"
    if conn_file.exists():
        return np.load(conn_file)
    lm = _landmark_model()
    links = lm.decoder.metadata.connectivity
    if not links:
        return None
    conn = np.asarray([[link.first, link.second] for link in links], dtype=np.int32)
    np.save(conn_file, conn)
    return conn


# --------------------------------------------------------------------------
# Parallel landmark inference
# --------------------------------------------------------------------------

def _concat_predictions(parts):
    """Concatenate per-thread Dense2DLandmarks along the batch axis."""
    first = parts[0]
    updates = {}
    for f in dataclasses.fields(first):
        vals = [getattr(p, f.name) for p in parts]
        if vals[0] is None:
            continue
        if isinstance(vals[0], (list, tuple)):
            updates[f.name] = type(vals[0])(x for v in vals for x in v)
        elif hasattr(vals[0], "shape") and getattr(vals[0], "ndim", 0) >= 1:
            updates[f.name] = np.concatenate([np.asarray(v) for v in vals], axis=0)
    return dataclasses.replace(first, **updates)


class _ParallelLandmarkModel:
    """LandmarkModel proxy that splits batched ROI inference across instances."""

    def __init__(self, models, pool):
        self._models = models
        self._pool = pool

    def __getattr__(self, name):
        return getattr(self._models[0], name)

    def predict_from_rois(self, images, rois, *, batch_size=None, **kwargs):
        n, k = len(rois), len(self._models)
        if k == 1 or n < 2 * k:
            return self._models[0].predict_from_rois(images, rois, batch_size=batch_size, **kwargs)
        parts = [p for p in np.array_split(np.arange(n), k) if len(p)]
        jobs = [
            self._pool.submit(
                m.predict_from_rois, [images[i] for i in idx], [rois[i] for i in idx], batch_size=batch_size, **kwargs
            )
            for m, idx in zip(self._models, parts)
        ]
        return _concat_predictions([j.result() for j in jobs])


class _ParallelTracker:
    """Tracks contiguous segments of the clip in parallel, one model per segment.

    Each segment starts from a fresh detection; inside a segment the official
    LandmarkTracker runs unchanged. Frames past `num_real` (bucket padding)
    repeat the last tracked box instead of running the model again.
    """

    def __init__(self, models, pool, num_real: int, min_segment: int = 24, on_progress=None, refinement_steps: int = 2):
        self.refinement_steps = refinement_steps
        self.models = models
        self.pool = pool
        self.num_real = num_real
        self.min_segment = min_segment
        self.on_progress = on_progress

    def track_in_video(self, video, boxes_per_frame=None):
        from gnm.prediction.predictors.detectors import iterative_detector
        from gnm.prediction.predictors.trackers import landmark_tracker, tracker

        real = list(video[: self.num_real])
        k = max(1, min(len(self.models), len(real) // self.min_segment))
        segments = [s for s in np.array_split(np.arange(len(real)), k) if len(s)]
        done = [0]

        def run(model, idx):
            tr = landmark_tracker.LandmarkTracker(
                model=model, detector=iterative_detector.IterativeDetector(model=model), verbose=False,
                refinement_steps=self.refinement_steps,
            )
            tubes = tr.track_in_video([real[i] for i in idx])
            done[0] += len(idx)
            if self.on_progress:
                self.on_progress(done[0] / len(real))
            return tubes[0].boxes if tubes else [None] * len(idx)

        jobs = [self.pool.submit(run, m, idx) for m, idx in zip(self.models, segments)]
        boxes = [b for j in jobs for b in j.result()]
        last = next((b for b in reversed(boxes) if b is not None), None)
        boxes += [last] * (len(video) - len(boxes))
        return [tracker.TrackTube(id=0, boxes=boxes)]


# --------------------------------------------------------------------------
# Fitting
# --------------------------------------------------------------------------

def _video_stages(cal_steps: int, temp_steps: int, chunk_size: int, expr_freedom: float = 1.0, smoothing: float = 1.0,
                  identity_rigidity: float = 1.0):
    """`expr_freedom` > 1 weakens the expression prior (stronger, more exaggerated expressions);
    `smoothing` scales the temporal vertex velocity/acceleration terms (lower: faster changes)."""
    from gnm.prediction.fitter import sampling
    from gnm.prediction.fitter.scenarios import presets

    cal, temp = presets.video_preset()
    ef, sm, ir = max(1e-3, float(expr_freedom)), max(0.0, float(smoothing)), max(1e-3, float(identity_rigidity))
    if ef != 1.0 or sm != 1.0 or ir != 1.0:
        cal = dataclasses.replace(cal, overrides={**cal.overrides, "expression_prior.weight": 1.0 / ef,
                                                  "identity_prior.weight": 1e-3 * ir})
        temp = dataclasses.replace(temp, overrides={
            **temp.overrides, "expression_prior.weight": 5e-2 / ef,
            "temporal_vertex_velocity.weight": 5e4 * sm, "temporal_vertex_acceleration.weight": 5e4 * sm})
    cal_fast = dataclasses.replace(
        cal,
        num_steps=cal_steps,
        learning_rate=presets.warmup_cosine_schedule(cal_steps),
        sampler=dataclasses.replace(cal.sampler, max_frames=32),
    )
    temp_fast = dataclasses.replace(
        temp,
        num_steps=temp_steps,
        learning_rate=presets.warmup_cosine_schedule(temp_steps),
        sampler=sampling.ChunkSampler(
            chunk_size=chunk_size, overlap=1, steps_per_chunk=temp_steps, freeze_overlap=True
        ),
    )
    return (cal_fast, temp_fast)


_FUSED_CACHE: dict = {}


def _fit_fused(forward_fn, losses_all, stages, collection, params, on_progress=None):
    """Runs FirstOrderFitter's stages with every chunk's steps in one jitted loop.

    Same steps, losses, optimizer and schedules as `FirstOrderFitter.fit`
    (early stopping is off in the video preset), without a Python round trip
    per step. The collection is a jit argument, so the compiled program only
    depends on the shapes and is reused from the persistent cache.
    """
    from typing import cast

    import optax
    from gnm.prediction.fitter import optimizer as opt_module
    from gnm.prediction.fitter.losses import composite

    for si, stage in enumerate(stages):
        opt_module.validate_stage_config(stage, losses=losses_all, params=params)
        losses = composite.configure_loss_terms(
            losses_all, disabled_terms=stage.disabled_terms, term_overrides=stage.overrides
        )
        tx = opt_module.create_stage_optimizer(stage_config=stage, params=params)
        sampler = stage.sampler.setup(
            collection.num_frames, num_views=collection.num_views, num_people=collection.num_people
        )
        num_steps = sampler.resolve_num_steps(stage.num_steps)
        starts = [0] + [s for s in range(1, num_steps) if sampler.should_reset_optimizer(s)]
        bounds = list(zip(starts, starts[1:] + [num_steps]))

        key = (si, stage.name, int(stage.num_steps), collection.num_frames, tuple(sorted(stage.overrides.items())))
        run = _FUSED_CACHE.get(key)
        if run is None:
            def run(p, s, idx, col, lo, hi, _losses=losses, _tx=tx):
                step_fn = opt_module.StepFn(
                    forward_fn=forward_fn, losses=_losses, optimizer_transform=_tx,
                    collection=col, metrics=(), jit_compile=False,
                )

                def body(i, carry):
                    pp, ss = carry
                    out, ss = step_fn._step(pp, ss, i, idx)
                    return out.parameters, ss

                return jax.lax.fori_loop(lo, hi, body, (p, s))

            run = jax.jit(run)
            _FUSED_CACHE[key] = run

        for lo, hi in bounds:
            state = tx.init(cast(optax.Params, params))
            params, _ = run(params, state, sampler(lo), collection, lo, hi)
            jax.block_until_ready(params)
            if on_progress:
                on_progress((si + hi / num_steps) / len(stages))
    return params


class _NumpyCamera:
    """The two camera members `extrinsics_from_pnp_single_frame` reads, as NumPy."""

    class _Value:
        def __init__(self, value):
            self.value = value

    def __init__(self, k, size):
        self._k = k
        self.image_size = self._Value(size)

    def get_opencv_matrices(self):
        return None, self._k


def _install_parallel_pnp(pool) -> None:
    """Solve the per-frame PnP problems in threads (OpenCV releases the GIL)."""
    from gnm.prediction.fitter.initialization import pnp as pnp_module
    from gnm.prediction.fitter.processors import pnp_initializer

    if getattr(pnp_initializer, "_mfm_parallel", False):
        pnp_initializer._mfm_pool = pool
        return

    def _solve(*, landmarks_entry, gnm_np, gnm_params, camera, combined_mask, min_landmarks, batch_size, solve_params):
        points_np = np.asarray(landmarks_entry.points, dtype=np.float64)
        weights_np = np.asarray(landmarks_entry.weights, dtype=np.float64)
        mask_np = np.asarray(combined_mask, dtype=bool)
        P, F, U = points_np.shape[:3]
        rots = np.broadcast_to(np.eye(3, dtype=np.float64), (P, F, U, 3, 3)).copy()
        trans = np.zeros((P, F, U, 3), dtype=np.float64)
        valid = np.zeros((P, F, U), dtype=bool)
        broadcast_gnm = gnm_params.broadcast_to((P, F, 1))
        camera_pfu = camera.broadcast_to((P, F, U))
        # One batched JAX call instead of a JAX slice per frame (that dominated).
        _, k_all = camera_pfu.get_opencv_matrices()
        k_all = np.broadcast_to(np.asarray(k_all, dtype=np.float64), (P, F, U, 3, 3))
        size_all = np.broadcast_to(np.asarray(camera_pfu.image_size.value, dtype=np.float64), (P, F, U, 2))
        jobs = []
        for start, end, chunk_3d in pnp_module.iter_posed_landmarks_3d(
            gnm_np, broadcast_gnm, landmarks_entry.correspondences, include_pose=False, batch_size=batch_size
        ):
            for flat in range(start, end):
                p, f = flat // F, flat % F
                for u in range(U):
                    cam = _NumpyCamera(k_all[p, f, u], size_all[p, f, u])
                    jobs.append(((p, f, u), pnp_initializer._mfm_pool.submit(
                        pnp_module.extrinsics_from_pnp_single_frame,
                        landmarks_2d=points_np[p, f, u], weights=weights_np[p, f, u],
                        landmarks_3d=chunk_3d[flat - start], camera=cam, min_landmarks=min_landmarks,
                        mask=mask_np[p, f, u], solve_params=solve_params,
                    )))
        for (p, f, u), job in jobs:
            r = job.result()
            rots[p, f, u], trans[p, f, u], valid[p, f, u] = r.rotation, r.translation, r.success
        return pnp_module.PnPResult(rotations=rots, translations=trans, valid_mask=valid)

    pnp_initializer._solve_gnm_pnp = _solve
    pnp_initializer._mfm_pool = pool
    pnp_initializer._mfm_parallel = True


def _warmstart_identity_keyframes(gmr_model, observations, parameters, n_keys: int = 3):
    from gnm.prediction.fitter.processors import gmr as gmr_processor

    image_uint8 = np.asarray(observations.image, dtype=np.uint8)
    P, F, U = observations.num_people, observations.num_frames, observations.num_views
    H, W = image_uint8.shape[3], image_uint8.shape[4]
    image_uint8 = np.broadcast_to(image_uint8, (P, F, U, H, W, 3))

    active_indices, active_rois = gmr_processor._collect_active_rois(
        model=gmr_model,
        boxes_entry=observations.boxes,
        landmarks_entry=observations.landmarks,
        num_people=P,
        num_frames=F,
        num_views=U,
        image_width=W,
        image_height=H,
    )
    if not active_rois:
        return observations, parameters

    pick_idx = sorted(set(np.linspace(0, len(active_rois) - 1, min(n_keys, len(active_rois)), dtype=int).tolist()))
    sel_indices = [active_indices[i] for i in pick_idx]
    sel_rois = [active_rois[i] for i in pick_idx]
    sel_imgs = [image_uint8[p, f, u] for p, f, u in sel_indices]

    _, intrinsics_jnp = parameters.camera.get_opencv_matrices()
    full_k = np.broadcast_to(np.asarray(intrinsics_jnp, dtype=np.float32), (P, F, U, 3, 3))
    sel_k = np.stack([full_k[p, f, u] for p, f, u in sel_indices], axis=0)

    pred = gmr_model.predict_from_rois(sel_imgs, sel_rois, camera_to_image=sel_k)
    pred_id = np.asarray(pred.identity, dtype=np.float32)
    rms = np.sqrt(np.mean(pred_id ** 2, axis=-1, keepdims=True))
    pred_id = pred_id * np.minimum(1.0, 1.5 / np.maximum(rms, 1e-8))
    mean_id = pred_id.mean(axis=0).astype(np.float32)

    gnm_p = parameters.gnm
    cur_val = np.asarray(gnm_p.identity.value)
    new_val = np.broadcast_to(mean_id, cur_val.shape).copy()
    updated_gnm = gnm_p.replace(identity=gnm_p.identity.replace(value=jnp.asarray(new_val)))
    return observations, parameters.replace(gnm=updated_gnm)


def _warmstart_gmr_full(
    gmr_model,
    observations,
    parameters,
    num_real: int,
    batch_size: int = 32,
    on_progress=None,
):
    """Per-frame GMR ViT-Large warm start for identity, all 383 expression dims (incl. tongue), and eye gaze.

    Root head/neck rotations (joints 0..1) and translation are left untouched for GNMPnPInitializer
    to solve right after against the newly initialized identity + expression geometry.
    """
    from gnm.prediction.fitter.processors import gmr as gmr_processor

    image_uint8 = np.asarray(observations.image, dtype=np.uint8)
    P, F, U = observations.num_people, observations.num_frames, observations.num_views
    H, W = image_uint8.shape[3], image_uint8.shape[4]
    image_uint8 = np.broadcast_to(image_uint8, (P, F, U, H, W, 3))

    active_indices, active_rois = gmr_processor._collect_active_rois(
        model=gmr_model,
        boxes_entry=observations.boxes,
        landmarks_entry=observations.landmarks,
        num_people=P,
        num_frames=F,
        num_views=U,
        image_width=W,
        image_height=H,
    )
    if not active_rois:
        return observations, parameters

    # Skip padded bucket tail frames; copy the last active real frame onto them afterward.
    real_pairs = [(idx, roi) for idx, roi in zip(active_indices, active_rois) if idx[1] < num_real]
    if real_pairs:
        sel_indices = [p[0] for p in real_pairs]
        sel_rois = [p[1] for p in real_pairs]
    else:
        sel_indices = active_indices
        sel_rois = active_rois

    _, intrinsics_jnp = parameters.camera.get_opencv_matrices()
    full_k = np.broadcast_to(np.asarray(intrinsics_jnp, dtype=np.float32), (P, F, U, 3, 3))

    ids_chunks, expr_chunks, rot_chunks = [], [], []
    total = len(sel_rois)
    bs = max(1, int(batch_size))
    for s in range(0, total, bs):
        e = min(total, s + bs)
        c_idx = sel_indices[s:e]
        c_rois = sel_rois[s:e]
        c_imgs = [image_uint8[p, f, u] for p, f, u in c_idx]
        c_k = np.stack([full_k[p, f, u] for p, f, u in c_idx], axis=0)
        pred = gmr_model.predict_from_rois(c_imgs, c_rois, camera_to_image=c_k)
        ids_chunks.append(np.asarray(pred.identity, dtype=np.float32))
        expr_chunks.append(np.asarray(pred.expression, dtype=np.float32))
        rot_chunks.append(np.asarray(pred.rotations, dtype=np.float32))
        if on_progress is not None:
            on_progress(e / max(1, total))

    pred_id = np.concatenate(ids_chunks, axis=0)
    pred_expr = np.concatenate(expr_chunks, axis=0)
    pred_rot = np.concatenate(rot_chunks, axis=0)

    rms = np.sqrt(np.mean(pred_id ** 2, axis=-1, keepdims=True))
    pred_id = pred_id * np.minimum(1.0, 1.5 / np.maximum(rms, 1e-8))
    mean_id = pred_id.mean(axis=0).astype(np.float32)

    gnm_p = parameters.gnm
    cur_id = np.asarray(gnm_p.identity.value)
    new_id = np.broadcast_to(mean_id, cur_id.shape).copy()

    E = pred_expr.shape[-1]
    J = pred_rot.shape[-2]
    expr_pfu = np.broadcast_to(np.asarray(gnm_p.expression.value, dtype=np.float32), (P, F, U, E)).copy()
    rot_pfu = np.broadcast_to(np.asarray(gnm_p.rotations.value, dtype=np.float32), (P, F, U, J, 3)).copy()
    active_mask = np.zeros((P, F, U), dtype=bool)
    last_real_by_pu: dict[tuple[int, int], int] = {}

    for i, (p, f, u) in enumerate(sel_indices):
        expr_pfu[p, f, u] = pred_expr[i]
        if J > 2:
            rot_pfu[p, f, u, 2:, :] = pred_rot[i, 2:, :]
        active_mask[p, f, u] = True
        if f < num_real:
            key = (p, u)
            if key not in last_real_by_pu or f > last_real_by_pu[key]:
                last_real_by_pu[key] = f

    if F > num_real:
        for (p, u), last_f in last_real_by_pu.items():
            expr_pfu[p, num_real:F, u] = expr_pfu[p, last_f : last_f + 1, u]
            if J > 2:
                rot_pfu[p, num_real:F, u, 2:, :] = rot_pfu[p, last_f : last_f + 1, u, 2:, :]
            active_mask[p, num_real:F, u] = True

    active_mask_jnp = jnp.asarray(active_mask, dtype=bool)
    updated_gnm = gnm_p.replace(
        identity=gnm_p.identity.replace(value=jnp.asarray(new_id)),
        expression=gnm_p.expression.update(jnp.asarray(expr_pfu), mask=active_mask_jnp),
        rotations=gnm_p.rotations.update(jnp.asarray(rot_pfu), mask=active_mask_jnp),
    )
    return observations, parameters.replace(gnm=updated_gnm)


# --------------------------------------------------------------------------
# Vertices
# --------------------------------------------------------------------------

_VERTS_FN: dict = {}


def _posed_vertices_cam(identity, expression, rotations, translation, extrinsics, batch: int = 128) -> np.ndarray:
    """(T, V, 3) float32 vertices in OpenCV camera space, evaluated in batches on the JAX device."""
    gnm_jnp = _get_models(False)["gnm_jnp"]
    fn = _VERTS_FN.get("f")
    if fn is None:
        fn = jax.jit(lambda i, e, r, t: gnm_jnp(i, e, r, t))
        _VERTS_FN["f"] = fn
    T = expression.shape[0]
    R = jnp.asarray(extrinsics[:3, :3], dtype=jnp.float32)
    tr = jnp.asarray(extrinsics[:3, 3], dtype=jnp.float32)
    out = []
    for t0 in range(0, T, batch):
        n = min(batch, T - t0)
        # Pad the last batch to a fixed shape so the program compiles once.
        pad = batch - n

        def _p(a):
            a = np.asarray(a[t0:t0 + n], dtype=np.float32)
            return np.concatenate([a, np.repeat(a[-1:], pad, axis=0)], axis=0) if pad else a

        idn = np.broadcast_to(np.asarray(identity, dtype=np.float32), (batch, identity.shape[-1]))
        v = fn(idn, _p(expression), _p(rotations), _p(translation))
        v = v @ R.T + tr
        out.append(np.asarray(v[:n], dtype=np.float32))
    return np.concatenate(out, axis=0)


def _render_identity(identity, mode: str, std: float, seed: int, donor_npz: str = "") -> np.ndarray:
    if mode in ("clean_prior", "prior_swapped_mesh"):
        rng = np.random.default_rng(seed)
        return rng.normal(0.0, std, size=identity.shape).astype(np.float32)
    if mode == "donor_npz" and donor_npz and os.path.exists(donor_npz):
        return np.load(donor_npz)["identity"].astype(np.float32)
    return identity


def _group_mask(g, names) -> np.ndarray:
    gn = list(g.vertex_group_names)
    m = np.zeros(np.asarray(g.vertex_groups[0]).shape[0], dtype=bool)
    for n in names:
        if n in gn:
            m |= np.asarray(g.vertex_groups[gn.index(n)]) > 0
    return m


def _size_match(g, identity, render_id):
    """Per-axis scale S, centre c and shift d that give `render_id`'s face the size and place of `identity`'s
    face (rest pose), so a clean prior changes the face details but still covers the same face."""
    zero = (np.zeros(g.expression_dim, np.float32), np.zeros((g.num_joints, 3), np.float32), np.zeros(3, np.float32))
    n_o = np.asarray(g(np.asarray(identity, np.float32), *zero), dtype=np.float64)
    n_p = np.asarray(g(np.asarray(render_id, np.float32), *zero), dtype=np.float64)
    face = _group_mask(g, ("hockey_mask",))
    if not face.any():
        face = np.ones(n_o.shape[0], dtype=bool)
    lo_o, hi_o = n_o[face].min(0), n_o[face].max(0)
    lo_p, hi_p = n_p[face].min(0), n_p[face].max(0)
    S = (hi_o - lo_o) / np.maximum(hi_p - lo_p, 1e-6)
    c = (lo_p + hi_p) / 2
    d = (lo_o + hi_o) / 2 - c
    return S, c, d, n_p


def _render_vertices(identity, mode, std, seed, donor_npz, expression, rotations, translation, extrinsics,
                     identity_edit=None):
    """Posed camera-space vertices with the render identity. A clean prior keeps the fitted face's size and
    place in every frame (per axis, in the head's frame): only the shape inside changes, so it never uncovers
    the face. `identity_edit` (MFM Face Editor's shape edit) is added to the rendered identity."""
    render_id = _render_identity(identity, mode, std, seed, donor_npz)
    if identity_edit is not None:
        render_id = (render_id + identity_edit).astype(np.float32)
        if mode not in ("clean_prior", "prior_swapped_mesh"):
            identity = render_id
    verts = _posed_vertices_cam(render_id, expression, rotations, translation, extrinsics)
    if mode not in ("clean_prior", "prior_swapped_mesh"):
        return verts
    fitted = _posed_vertices_cam(identity, expression, rotations, translation, extrinsics)
    g = _get_models(False)["gnm_np"]
    _, _, _, n_p = _size_match(g, identity, render_id)
    face = _group_mask(g, ("hockey_mask",))
    rigid = _group_mask(g, _SKULL_GROUPS)
    if not face.any():
        face = np.ones(n_p.shape[0], dtype=bool)
    if not rigid.any():
        rigid = np.ones(n_p.shape[0], dtype=bool)
    out = np.empty_like(verts)
    for t in range(verts.shape[0]):
        p = verts[t].astype(np.float64)
        r, ca, cb = _kabsch(n_p[rigid], p[rigid])  # rest pose -> this frame: the head's axes
        lp = (p - cb) @ r + ca
        lo = (fitted[t, face].astype(np.float64) - cb) @ r + ca
        lo_p, hi_p = lp[face].min(0), lp[face].max(0)
        lo_o, hi_o = lo.min(0), lo.max(0)
        S = (hi_o - lo_o) / np.maximum(hi_p - lo_p, 1e-6)
        c = (lo_p + hi_p) / 2
        d = (lo_o + hi_o) / 2 - c
        out[t] = p + (((lp - c) * (S - 1.0) + d) @ r.T)
    return out.astype(np.float32)


def _mitsuba_render(verts_cam: np.ndarray, K: np.ndarray, W: int, H: int, bg: np.ndarray | None):
    """Legacy CPU path (exact original look). Returns (mesh_only, overlay) uint8."""
    from mitsuba_legacy import SilkyHeadRenderer

    gnm_np = _get_models(False)["gnm_np"]
    if "mitsuba" not in _MODELS_CACHE:
        _MODELS_CACHE["mitsuba"] = SilkyHeadRenderer(gnm_np)
    r = _MODELS_CACHE["mitsuba"]
    eye = np.eye(4, dtype=np.float32)
    T = verts_cam.shape[0]
    black = np.zeros((H, W, 3), dtype=np.uint8)
    mo, ov = [], []
    for t in range(T):
        a, b = r.render_dual(verts_cam[t], eye, K, W, H, bg[t] if bg is not None else black)
        ov.append(a)
        mo.append(b)
        if t % 8 == 0:
            _progress(0.9 + 0.1 * t / T, "render (mitsuba)")
    return np.stack(mo), np.stack(ov)


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------

def _bucket(n: int, step: int = 32) -> int:
    return max(step, ((n + step - 1) // step) * step)


def _fit_and_save(m, observations, fitted, args, chunk, pad_T, T_orig, W_s, H_s, fps, out_npz, times,
                  progress_span=(0.40, 0.90), extra=None) -> dict:
    """Identity warm start, PnP and the fused fit for one tracked person, then write its params npz."""
    from gnm.prediction.fitter import forward
    from gnm.prediction.fitter.losses import face_losses
    from gnm.prediction.fitter.processors import pnp_initializer

    a, b = progress_span
    gnm_np, gnm_jnp = m["gnm_np"], m["gnm_jnp"]
    t = time.time()
    use_gmr_expr = bool(getattr(args, "gmr_expression_init", False))
    if use_gmr_expr:
        gmr_end = a + 0.10 * (b - a)
        _progress(a, "GMR expression warm start")
        observations, fitted = _warmstart_gmr_full(
            m["gmr_model"], observations, fitted, num_real=T_orig,
            on_progress=lambda f: _progress(a + (gmr_end - a) * f, "GMR expression warm start"),
        )
        pnp_at = gmr_end
        f0 = a + 0.18 * (b - a)
    else:
        _progress(a, "identity warm start")
        observations, fitted = _warmstart_identity_keyframes(m["gmr_model"], observations, fitted, n_keys=3)
        pnp_at = a + 0.05 * (b - a)
        f0 = a + 0.16 * (b - a)
    times["gmr"] = times.get("gmr", 0.0) + time.time() - t
    t = time.time()
    _progress(pnp_at, "pose init (PnP)")
    pnp_pool = futures.ThreadPoolExecutor(max_workers=_num_threads())
    try:
        _install_parallel_pnp(pnp_pool)
        observations, fitted = pnp_initializer.GNMPnPInitializer(gnm_np=gnm_np).process(observations, fitted)
    finally:
        pnp_pool.shutdown(wait=False)
    times["pnp"] = times.get("pnp", 0.0) + time.time() - t

    t = time.time()
    _progress(f0, "fitting")
    stages = _video_stages(args.cal_steps, args.temp_steps, chunk, args.expr_freedom, args.smoothing,
                           args.identity_rigidity)
    if os.environ.get("MFM_UNFUSED_FIT") == "1":  # reference path: the library's own loop
        from gnm.prediction.fitter import first_order_fitter

        fitter = first_order_fitter.FirstOrderFitter(
            stages=stages,
            forward_fn=lambda p, c: forward.landmark_fitting_forward(gnm_jnp=gnm_jnp, parameters=p, collection=c),
            losses=face_losses.build_face_loss(gnm_np=gnm_np),
            verbose=False,
        )
        observations, fitted = fitter.process(observations, fitted)
    else:
        fitted = _fit_fused(
            lambda p, c: forward.landmark_fitting_forward(gnm_jnp=gnm_jnp, parameters=p, collection=c),
            face_losses.build_face_loss(gnm_np=gnm_np),
            stages,
            observations,
            fitted,
            on_progress=lambda f: _progress(f0 + (b - f0) * f, "fitting"),
        )
    times["fit"] = times.get("fit", 0.0) + time.time() - t

    gnm_p = fitted.gnm
    identity = _pval(gnm_p.identity)[0].reshape(-1).astype(np.float32)
    expr_arr = _pval(gnm_p.expression)
    expr_pca = (
        expr_arr[0, :, 0] if expr_arr.ndim == 4 else (expr_arr[0] if expr_arr.ndim == 3 else expr_arr)
    )[:T_orig].astype(np.float32)
    rotations = _pval(gnm_p.rotations)[0].reshape(pad_T, 4, 3)[:T_orig].astype(np.float32)
    translation = _pval(gnm_p.translation)[0].reshape(pad_T, 3)[:T_orig].astype(np.float32)

    ext_jnp, int_jnp = fitted.camera.get_opencv_matrices()
    E = np.broadcast_to(np.asarray(ext_jnp, dtype=np.float32), (1, pad_T, 1, 4, 4))[0, 0, 0]
    K = np.broadcast_to(np.asarray(int_jnp, dtype=np.float32), (1, pad_T, 1, 3, 3))[0, 0, 0]

    lm_pts = np.asarray(observations.landmarks.points, dtype=np.float32)
    lm_pts = (lm_pts[0, :, 0] if lm_pts.ndim == 5 else (lm_pts[0] if lm_pts.ndim == 4 else lm_pts))[:T_orig]
    lm_w = np.asarray(observations.landmarks.weights, dtype=np.float32)
    lm_w = (lm_w[0, :, 0] if lm_w.ndim == 4 else (lm_w[0] if lm_w.ndim == 3 else lm_w))[:T_orig]
    boxes_xyxy = np.asarray(observations.boxes.xyxy, dtype=np.float32)
    boxes_xyxy = (boxes_xyxy[0, :, 0] if boxes_xyxy.ndim == 4 else (boxes_xyxy[0] if boxes_xyxy.ndim == 3 else boxes_xyxy))[:T_orig]

    out = dict(
        identity=identity,
        expression_pca=expr_pca,
        rotations=rotations,
        translation=translation,
        extrinsics=E,
        intrinsics=K,
        landmarks_2d=lm_pts,
        landmarks_weights=lm_w,
        boxes_xyxy=boxes_xyxy,
        fps=np.array([fps], dtype=np.float32),
        size=np.array([W_s, H_s], dtype=np.int32),
        **(extra or {}),
    )
    np.savez_compressed(out_npz, **out)
    return out


PERSON_COLORS = ("blue", "red", "green", "gold")  # left-to-right order in the first frame (training convention)


def _discover_people(frame: np.ndarray, landmark_model, max_people: int, min_conf: float = 0.90) -> list:
    """Up to max_people faces in one frame by masked iterative detection, sorted left to right."""
    from gnm.prediction.predictors.detectors import iterative_detector

    H, W = frame.shape[:2]
    det = iterative_detector.IterativeDetector(model=landmark_model, max_prediction_steps=3)
    probe = frame.copy()
    fill = tuple(int(c) for c in probe.mean(axis=(0, 1)))
    found = []
    for _ in range(max_people):
        boxes = det.predict_from_image(probe)
        if not boxes:
            break
        b = boxes[0]
        if b.confidence < min_conf or b.width < 28 or b.height < 28:
            break
        cx, cy = 0.5 * (b.left + b.right), 0.5 * (b.top + b.bottom)
        if any(((cx - 0.5 * (f.left + f.right)) ** 2 + (cy - 0.5 * (f.top + f.bottom)) ** 2) ** 0.5
               < 0.85 * max(b.width, f.width, b.height, f.height) for f in found):
            break
        found.append(b)
        hw, hh = 1.15 * b.width, 1.25 * b.height
        probe[max(0, int(cy - hh)):min(H, int(cy + hh)), max(0, int(cx - hw)):min(W, int(cx + hw))] = fill
    found.sort(key=lambda b: 0.5 * (b.left + b.right))
    return found


def _shot_starts(frames: np.ndarray, num_real: int, threshold: float = 0.5) -> list[int]:
    """Frames that start a new camera shot (hard cuts and flashes), from small color histograms."""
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
            # a flash (or a few blown frames): the picture comes back to what it was within a few frames
            back = next((j for j in range(i + 1, min(len(hists), i + 9)) if dist(j, i - 1) < 0.6 * threshold), None)
            if back is not None:
                i = back + 1
                continue
            if not starts or i - starts[-1] >= 8:  # a fade or a flicker gives several cuts in a row: keep the first
                starts.append(i)
        i += 1
    return starts


def _appearance(frame: np.ndarray, box) -> np.ndarray:
    """A coarse color signature of a face (the middle of its box): tells two people apart after a loss."""
    H, W = frame.shape[:2]
    cx, cy = 0.5 * (box.left + box.right), 0.5 * (box.top + box.bottom)
    hw, hh = 0.3 * box.width, 0.3 * box.height
    crop = frame[max(0, int(cy - hh)):min(H, int(cy + hh)), max(0, int(cx - hw)):min(W, int(cx + hw))]
    if crop.size == 0:
        return np.full(64, 1 / 64, np.float32)
    q = (crop // 64).reshape(-1, 3).astype(np.int32)
    h = np.bincount(q[:, 0] * 16 + q[:, 1] * 4 + q[:, 2], minlength=64).astype(np.float32)
    return h / max(h.sum(), 1.0)


def _mask_cover(mask: np.ndarray | None, box) -> float:
    """How much of a face box lies inside a person mask (1.0 without a mask)."""
    if mask is None:
        return 1.0
    H, W = mask.shape
    x0, x1 = max(0, int(box.left)), min(W, int(box.right) + 1)
    y0, y1 = max(0, int(box.top)), min(H, int(box.bottom) + 1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return float(mask[y0:y1, x0:x1].mean())


def _centre(b):
    return 0.5 * (b.left + b.right), 0.5 * (b.top + b.bottom)


def _find_seeds(frames: np.ndarray, landmark_model, max_people: int, num_real: int, masks: np.ndarray | None):
    """Where each person is first seen: [(frame, box)].

    Without masks: the faces of the first frame with any face, left to right (up to max_people).
    With masks (one per person): for each mask, the first frame where a face lies inside it.
    """
    if masks is None:
        for fi in range(0, num_real, 2):
            found = _discover_people(frames[fi], landmark_model, max_people)
            if found:
                return [(fi, b) for b in found]
        return []
    seeds = []
    for p in range(masks.shape[0]):
        seed = None
        for fi in range(0, num_real, 2):
            if masks[p, fi].mean() < 0.0005:
                continue
            cands = [b for b in _discover_people(frames[fi], landmark_model, 4, min_conf=0.80) if _mask_cover(masks[p, fi], b) >= 0.25]
            if cands:
                seed = (fi, max(cands, key=lambda b: _mask_cover(masks[p, fi], b)))
                break
        if seed is None:
            raise ValueError(f"MFM: no face found inside person_{p + 1}_mask.")
        seeds.append(seed)
    return seeds


def _track_people(frames: np.ndarray, seeds: list, landmark_model, num_real: int, on_progress=None,
                  masks: np.ndarray | None = None, shot_starts=()) -> tuple[list, np.ndarray]:
    """Joint frame-by-frame tracking with presence.

    Each person's ROI masks the others' current faces (no ID swaps). A person is ABSENT on a frame when the
    tracker loses the face (turned away, out of frame, another shot); every new camera shot starts lost.
    A lost person is searched for in the whole frame and taken back: inside its mask when masks are given,
    else the biggest face for one person, else the face that looks most like it (coarse color signature).
    Returns the per-person boxes and a presence array [P, T].
    """
    import jax.numpy as jnp
    from gnm.prediction.fitter import bounding_box as fitter_bbox
    from gnm.prediction.predictors.core import rectangle as pred_rect
    from gnm.prediction.predictors.detectors import iterative_detector

    T, H, W = frames.shape[:3]
    P = len(seeds)
    img_rect = pred_rect.Rectangle.from_image(frames[0])
    fill = np.array(frames[0].mean(axis=(0, 1)), dtype=np.uint8)
    xyxy = [np.full((1, T, 1, 4), np.nan, np.float32) for _ in range(P)]
    conf = [np.zeros((1, T, 1), np.float32) for _ in range(P)]
    present = np.zeros((P, T), bool)
    cur = [None] * P  # the tracked box, None while lost
    last = [b for _, b in seeds]  # the last box seen (keeps the arrays finite while absent)
    sig = [_appearance(frames[f], b) for f, b in seeds]
    starts = set(shot_starts)
    for fi in range(T):
        if fi >= num_real:  # padded tail: hold the last state
            for p in range(P):
                xyxy[p][0, fi, 0] = last[p].xyxy
                conf[p][0, fi, 0] = conf[p][0, num_real - 1, 0]
                present[p, fi] = present[p, num_real - 1]
            continue
        frame = frames[fi]
        if fi in starts:
            cur = [None] * P
        for p in range(P):
            if seeds[p][0] == fi:
                cur[p] = seeds[p][1]
        nxt = [None] * P
        for p in range(P):
            if cur[p] is None:
                continue
            mk = None if masks is None else masks[p, fi]
            if mk is not None and mk.mean() < 0.0005:
                continue  # the mask says this person is not in the frame
            work = frame
            others = [q for q in range(P) if q != p and cur[q] is not None]
            if others:
                work = frame.copy()
                for q in others:
                    qx, qy = _centre(cur[q])
                    hw, hh = 0.42 * cur[q].width, 0.46 * cur[q].height
                    work[max(0, int(qy - hh)):min(H, int(qy + hh)), max(0, int(qx - hw)):min(W, int(qx + hw))] = fill
            pred = landmark_model.predict_from_rois([work], [landmark_model.roi_from_box(cur[p])], refinement_steps=1)
            nb = iterative_detector._extract_tight_box(
                image_coordinates=pred.image_coordinates[0], normalized_sigmas=pred.normalized_sigmas[0],
                image_rectangle=img_rect, crop_to_image=landmark_model.crop_to_image)
            if nb is None or nb.confidence < 0.40 or _mask_cover(mk, nb) < 0.25:
                continue
            (x0, y0), (x1, y1) = _centre(cur[p]), _centre(nb)
            jump = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
            collides = any(
                ((x1 - _centre(cur[q])[0]) ** 2 + (y1 - _centre(cur[q])[1]) ** 2) ** 0.5
                < 0.55 * max(cur[p].width, cur[q].width) for q in others)
            if not collides and jump < 0.50 * max(cur[p].width, cur[p].height, 40.0):
                nxt[p] = nb
        lost = [p for p in range(P) if nxt[p] is None and seeds[p][0] <= fi]
        if lost:
            taken = [nxt[q] for q in range(P) if nxt[q] is not None]
            cands = [b for b in _discover_people(frame, landmark_model, P + 2, min_conf=0.90)
                     if all(((_centre(b)[0] - _centre(t)[0]) ** 2 + (_centre(b)[1] - _centre(t)[1]) ** 2) ** 0.5
                            > 0.55 * max(b.width, t.width) for t in taken)]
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
                        score = float(np.sqrt(sig[p] * _appearance(frame, b)).sum())  # Bhattacharyya coefficient
                        if score < 0.5:
                            continue
                    pairs.append((score, p, ci))
            used_p, used_c = set(), set()
            for score, p, ci in sorted(pairs, reverse=True):
                if p in used_p or ci in used_c:
                    continue
                nxt[p] = cands[ci]
                used_p.add(p)
                used_c.add(ci)
        for p in range(P):
            if nxt[p] is not None:
                last[p] = nxt[p]
                present[p, fi] = True
                xyxy[p][0, fi, 0] = nxt[p].xyxy
                conf[p][0, fi, 0] = float(nxt[p].confidence)
                if masks is not None or P == 1:
                    continue
                sig[p] = 0.95 * sig[p] + 0.05 * _appearance(frame, nxt[p])
            else:
                xyxy[p][0, fi, 0] = last[p].xyxy
                conf[p][0, fi, 0] = 0.0
        cur = nxt
        if on_progress and fi % 8 == 0:
            on_progress(fi / max(1, num_real))
    boxes = [fitter_bbox.BoundingBox.create(xyxy=jnp.asarray(xyxy[p]), confidence=jnp.asarray(conf[p]),
                                            mask=jnp.asarray(present[p].reshape(1, T, 1)))
             for p in range(P)]
    return boxes, present


def _runs(flags: np.ndarray, value: bool, lo: int, hi: int):
    """(start, end) of the runs of `value` in flags[lo:hi], end exclusive."""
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


def _clean_presence(seen: np.ndarray, shot_starts, num_real: int, min_run: int = 6, max_gap: int = 4,
                    conf: np.ndarray | None = None, min_median_conf: float = 0.85):
    """Steady presence from the raw per-frame tracking result, shot by shot.

    Returns (evidence, drawn): evidence drops visible runs shorter than min_run or whose median detection
    confidence is below min_median_conf (a stray detection on a light, a crowd, a tiny face); drawn also fills gaps of up to max_gap frames between visible runs of the same
    shot (a blink of the tracker), so the mesh does not flicker. Fitting uses evidence, drawing uses drawn.
    """
    evidence = seen.copy()
    drawn = seen.copy()
    bounds = [0, *sorted(s for s in shot_starts if 0 < s < num_real), num_real]
    for p in range(seen.shape[0]):
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            for a, b in _runs(evidence[p], True, lo, hi):
                weak = conf is not None and float(np.median(conf[p, a:b])) < min_median_conf
                if b - a < min_run or weak:  # a stray or doubtful detection (real faces score about 0.95)
                    evidence[p, a:b] = False
            drawn[p, lo:hi] = evidence[p, lo:hi]
            for a, b in _runs(drawn[p], False, lo, hi):
                if a > lo and b < hi and b - a <= max_gap:
                    drawn[p, a:b] = True
    T = seen.shape[1]
    if T > num_real:  # padded tail follows the last real frame
        evidence[:, num_real:] = evidence[:, num_real - 1:num_real]
        drawn[:, num_real:] = drawn[:, num_real - 1:num_real]
    return evidence, drawn


def cmd_extract_multi(args):
    """Several people: discover them in frame 0 (left to right), track jointly, fit each one.

    Writes <out_dir>/person_<k>.npz (same keys as extract, plus color_name) and people.json."""
    from gnm.prediction.fitter import collection as collection_module, parameters as parameters_module
    from gnm.prediction.fitter.processors import (
        image_io, intrinsics, landmark_weights, landmarks as landmarks_processor, pipeline as pipeline_module,
    )
    from gnm.prediction.fitter.scenarios import collection_builder, scenario

    times = {}
    t_all = time.time()
    frames_rgb = np.load(args.frames_npy)
    T_orig, H, W = frames_rgb.shape[:3]
    if T_orig < 2:
        raise ValueError(f"MFM multi-person extract requires at least 2 video frames (got {T_orig}).")
    W_s, H_s = W - (W % 2), H - (H % 2)
    frames_work = np.ascontiguousarray(frames_rgb[:, :H_s, :W_s])
    del frames_rgb
    pad_T = _bucket(T_orig)
    chunk = pad_T
    frames_pad = frames_work
    if pad_T > T_orig:
        frames_pad = np.concatenate([frames_work, np.repeat(frames_work[-1:], pad_T - T_orig, axis=0)], axis=0)

    _progress(0.01, "loading models")
    m = _get_models(need_extract=True, landmark_preset=args.landmark_model)
    gnm_np = m["gnm_np"]
    lm_models = m["landmark_models"]
    lm0 = lm_models[0]

    t = time.time()
    masks = None
    if args.masks_npy:
        masks = np.load(args.masks_npy) > 127  # [P, T, H_s, W_s]
        masks = np.concatenate([masks, np.repeat(masks[:, -1:], pad_T - T_orig, axis=1)], axis=1)
    seeds = _find_seeds(frames_work, lm0, args.max_people, T_orig, masks)
    if not seeds:
        raise ValueError("MFM multi-person extract: no face found in the video.")
    shot_starts = _shot_starts(frames_work, T_orig) if args.shot_cuts else []
    _progress(0.04, f"tracking {len(seeds)} people")
    boxes, present = _track_people(frames_pad, seeds, lm0, T_orig, masks=masks, shot_starts=shot_starts,
                                   on_progress=lambda f: _progress(0.04 + 0.2 * f, "tracking"))
    times["track"] = time.time() - t
    conf = np.stack([np.asarray(b.confidence, np.float32).reshape(-1) for b in boxes])
    present, drawn = _clean_presence(present, shot_starts, T_orig, conf=conf)
    for k in range(len(seeds)):
        if present[k, :T_orig].sum() < 2:
            raise ValueError(f"MFM multi-person extract: person {k + 1} is visible on fewer than 2 frames.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pool = futures.ThreadPoolExecutor(max_workers=len(lm_models))
    img_proc = image_io.ImageProcessor.from_images(list(frames_pad))
    people = []
    try:
        P = len(boxes)
        for k, bx in enumerate(boxes):
            a = 0.25 + 0.7 * k / P
            b = 0.25 + 0.7 * (k + 1) / P
            t = time.time()
            _progress(a, f"person {k + 1}/{P}: landmarks")
            builder = collection_builder.CollectionBuilder.from_scenario(
                scenario.Scenario.SINGLE_PERSON_VIDEO, gnm_np=gnm_np, image_processor=img_proc)
            obs, fit = builder.processors[0].process(collection_module.Collection(), parameters_module.FittingParameters())
            obs = dataclasses.replace(obs, boxes=bx)
            pre = pipeline_module.ProcessorPipeline(processors=(
                landmarks_processor.DenseLandmarksProcessor(
                    model=_dense_landmark_model(m, pool, args.landmark_model), refinement_steps=0 if args.fast_landmarks else 1),
                *builder.processors[1:],
                landmark_weights.OutOfFrameWeightsProcessor(),
                intrinsics.IntrinsicsFromImageSizeProcessor(),
            ))
            obs, fit = pre.process(obs, fit)
            # absent frames carry no landmark evidence: the fit bridges them with its temporal terms
            w = np.asarray(obs.landmarks.weights, dtype=np.float32)
            keep = present[k].reshape((1, pad_T) + (1,) * (w.ndim - 2)).astype(np.float32)
            obs = dataclasses.replace(obs, landmarks=dataclasses.replace(obs.landmarks, weights=jnp.asarray(w * keep)))
            times["landmarks"] = times.get("landmarks", 0.0) + time.time() - t
            color = PERSON_COLORS[k % len(PERSON_COLORS)]
            _fit_and_save(m, obs, fit, args, chunk, pad_T, T_orig, W_s, H_s, float(args.fps),
                          out_dir / f"person_{k}.npz", times, progress_span=(a + 0.1 * (b - a), b),
                          extra={"color_name": np.array([color]), "present": drawn[k, :T_orig].astype(np.uint8),
                                 "seen": present[k, :T_orig].astype(np.uint8),
                                 "shot_starts": np.asarray(shot_starts, np.int32)})
            people.append({"index": k, "color": color, "npz": f"person_{k}.npz"})
    finally:
        pool.shutdown(wait=False)
    (out_dir / "people.json").write_text(json.dumps(people))
    times["total"] = time.time() - t_all
    _progress(1.0, "done")
    print(f"[MFM] Extracted {len(people)} people over {T_orig} frames ({W_s}x{H_s}) in {times['total']:.1f}s: "
          + ", ".join(f"{k} {v:.1f}s" for k, v in times.items() if k != "total"), flush=True)


def cmd_extract(args):
    from gnm.prediction.fitter import collection as collection_module, forward, parameters as parameters_module
    from gnm.prediction.fitter.losses import face_losses
    from gnm.prediction.fitter.processors import (
        box as box_processor,
        image_io,
        intrinsics,
        landmark_weights,
        landmarks as landmarks_processor,
        pipeline as pipeline_module,
        pnp_initializer,
    )
    from gnm.prediction.fitter.scenarios import collection_builder, scenario

    times = {}
    t_all = time.time()
    frames_rgb = np.load(args.frames_npy)
    T_orig, H, W = frames_rgb.shape[:3]
    fps = float(args.fps)
    if T_orig < 2:
        raise ValueError(f"MFM_GNMExtractVideo requires at least 2 video frames (got {T_orig}).")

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

    # Pad to a frame bucket so the fitter compiles once per bucket; the padded
    # frames reuse the last tracked box and are dropped from every output.
    if args.temporal_chunk > 0:
        pad_T = 1 + 64 * (((T_orig - 2) // 64) + 1)  # legacy 65-frame chunks
        chunk = args.temporal_chunk
    else:
        pad_T = _bucket(T_orig)
        chunk = pad_T
    frames_pad = frames_work
    if pad_T > T_orig:
        frames_pad = np.concatenate([frames_work, np.repeat(frames_work[-1:], pad_T - T_orig, axis=0)], axis=0)

    _progress(0.01, "loading models")
    t = time.time()
    m = _get_models(need_extract=True, landmark_preset=args.landmark_model)
    gnm_np, gnm_jnp = m["gnm_np"], m["gnm_jnp"]
    lm_models = m["landmark_models"]
    times["models"] = time.time() - t

    pool = futures.ThreadPoolExecutor(max_workers=len(lm_models))
    try:
        t = time.time()
        _progress(0.02, "tracking")
        tracker = _ParallelTracker(
            lm_models, pool, num_real=T_orig, refinement_steps=args.track_refinement,
            on_progress=lambda f: _progress(0.02 + 0.33 * f, "tracking"),
        )
        dense_model = _dense_landmark_model(m, pool, args.landmark_model)
        img_proc = image_io.ImageProcessor.from_images(list(frames_pad))
        builder = collection_builder.CollectionBuilder.from_scenario(
            scenario.Scenario.SINGLE_PERSON_VIDEO, gnm_np=gnm_np, image_processor=img_proc
        )
        pre_pipe = pipeline_module.ProcessorPipeline(
            processors=(
                builder.processors[0],
                box_processor.DetectorTrackerBoxProcessor(tracker=tracker),
                landmarks_processor.DenseLandmarksProcessor(
                    model=dense_model, refinement_steps=0 if args.fast_landmarks else 1
                ),
                *builder.processors[1:],
                landmark_weights.OutOfFrameWeightsProcessor(),
                intrinsics.IntrinsicsFromImageSizeProcessor(),
            )
        )
        observations, fitted = pre_pipe.process(collection_module.Collection(), parameters_module.FittingParameters())
        times["track+landmarks"] = time.time() - t
    finally:
        pool.shutdown(wait=False)

    out = _fit_and_save(m, observations, fitted, args, chunk, pad_T, T_orig, W_s, H_s, fps, args.out_npz, times,
                        progress_span=(0.40, 0.90))
    t = time.time()
    _progress(0.90, "vertices")
    verts = _render_vertices(out["identity"], args.render_mode, args.prior_std, args.prior_seed, "",
                             out["expression_pca"], out["rotations"], out["translation"], out["extrinsics"])
    np.save(args.out_verts, verts)
    times["verts"] = time.time() - t

    times["total"] = time.time() - t_all
    _progress(1.0, "done")
    print(
        f"[MFM] Extracted {T_orig} frames ({W_s}x{H_s}, bucket {pad_T}, jax={_BACKEND}) in {times['total']:.1f}s: "
        + ", ".join(f"{k} {v:.1f}s" for k, v in times.items() if k != "total"),
        flush=True,
    )


def cmd_rerender(args):
    data = np.load(args.in_npz)
    identity = data["identity"].astype(np.float32)
    expr = data["expression_pca"].astype(np.float32) * float(args.expression_scale)
    rots = data["rotations"].astype(np.float32)
    trans = data["translation"].astype(np.float32)
    E = data["extrinsics"].astype(np.float32)
    K = data["intrinsics"].astype(np.float32)
    W, H = int(data["size"][0]), int(data["size"][1])

    if getattr(args, "expr_delta_npy", ""):  # edits from MFM Face Editor: (T, E) added to the expressions
        delta = np.load(args.expr_delta_npy).astype(np.float32)
        expr = expr + delta[: expr.shape[0]]
    id_edit = data["identity_edit"].astype(np.float32) if "identity_edit" in data.files else None
    _progress(0.05, "vertices")
    verts = _render_vertices(identity, args.identity_mode, args.prior_std, args.prior_seed, args.donor_npz,
                             expr, rots, trans, E, identity_edit=id_edit)
    np.save(args.out_verts, verts)
    _progress(1.0, "done")
    print(f"[MFM] Posed {verts.shape[0]} frames ({args.identity_mode}, expr_scale={args.expression_scale})", flush=True)


_SKULL_GROUPS = ("forehead_region", "left_temple_region", "right_temple_region", "nose_region", "ears",
                 "left_orbital_region", "right_orbital_region", "middle_brow_region")


def _kabsch(a: np.ndarray, b: np.ndarray):
    """Rotation R and centroids so that b ~= R (a - ca) + cb (least squares)."""
    ca, cb = a.mean(0), b.mean(0)
    h = (a - ca).T @ (b - cb)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return r, ca, cb


def _face_track(lm: np.ndarray, wts: np.ndarray, sigma: float = 1.5):
    """Per-frame face centre (T, 2) and size (T,) from 2D landmarks, lightly smoothed in time."""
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


def cmd_retarget(args):
    """Motion of a driving clip on the head fitted from a reference image.

    Head shape, camera, place and size come from the reference fit. From the
    driving clip: expressions, gaze and head orientation (absolute, default) or
    their changes since its first frame (relative: frame 0 then matches the
    reference pose and expression exactly), plus its on-screen movement and zoom.
    """
    ref, drv = np.load(args.ref_npz), np.load(args.drive_npz)
    g = _get_models(False)["gnm_np"]
    e_d = drv["expression_pca"].astype(np.float32)
    r_d = drv["rotations"].astype(np.float32)
    T = e_d.shape[0]
    f0 = min(max(0, args.ref_frame), ref["expression_pca"].shape[0] - 1)
    e_r = ref["expression_pca"][f0].astype(np.float32)
    r_r = ref["rotations"][f0].astype(np.float32)
    t_r = ref["translation"][f0].astype(np.float32)
    s = float(args.expression_scale)

    # blend: starts on the reference's own expression (frame 0 = the reference) and eases into the
    # driving expressions as they are over `blend_frames`.
    tt = np.arange(T, dtype=np.float32)
    wb = np.clip(tt / max(1, int(args.blend_frames)), 0.0, 1.0)
    wb = (wb * wb * (3.0 - 2.0 * wb))[:, None]
    if args.expression == "blend":
        expr = e_r[None] * (1.0 - wb) + e_d * s * wb
    elif args.expression == "relative":
        expr = e_r[None] + (e_d - e_d[:1]) * s
    elif args.expression == "absolute":
        expr = e_d * s
    else:  # "reference": frozen
        expr = np.repeat(e_r[None], T, axis=0)
    rots = np.repeat(r_r[None], T, axis=0)
    if args.eyes == "blend":
        rots[:, 2:] = r_r[None, 2:] * (1.0 - wb[:, :, None]) + r_d[:, 2:] * wb[:, :, None]
    elif args.eyes == "relative":
        rots[:, 2:] = r_r[None, 2:] + (r_d[:, 2:] - r_d[:1, 2:])
    elif args.eyes == "absolute":
        rots[:, 2:] = r_d[:, 2:]
    identity = _render_identity(ref["identity"].astype(np.float32), args.identity_mode, args.prior_std, args.prior_seed,
                                args.donor_npz)
    if args.identity_mode == "driving":
        identity = drv["identity"].astype(np.float32)
    _progress(0.2, "posing")
    if args.identity_mode == "driving":
        verts = _posed_vertices_cam(identity, expr, rots, np.repeat(t_r[None], T, axis=0), ref["extrinsics"])
    else:
        verts = _render_vertices(ref["identity"].astype(np.float32), args.identity_mode, args.prior_std,
                                 args.prior_seed, args.donor_npz, expr, rots, np.repeat(t_r[None], T, axis=0),
                                 ref["extrinsics"])

    if args.head_motion != "off":
        mask = np.zeros(verts.shape[1], dtype=bool)
        names = list(g.vertex_group_names)
        for n in _SKULL_GROUPS:
            if n in names:
                mask |= np.asarray(g.vertex_groups[names.index(n)]) > 0
        # Position and zoom: screen-space motion of the driving face (2D landmarks), in
        # face sizes, anchored on the reference face. (The fit trades head pitch for
        # metric translation, which is not what you see.)
        c_d, s_d = _face_track(drv["landmarks_2d"], drv["landmarks_weights"])
        c_r, s_r = _face_track(ref["landmarks_2d"][f0:f0 + 1], ref["landmarks_weights"][f0:f0 + 1])
        k = float(args.translation_scale)
        shift = (c_d - c_d[:1]) / s_d[0] * k  # (T, 2) in face sizes
        scale = 1.0 + (s_d / s_d[0] - 1.0) * k  # (T,)
        K_r = ref["intrinsics"].astype(np.float64)
        pivot = verts[0, mask].mean(0).astype(np.float64)
        uv0 = pivot[:2] / pivot[2] * K_r[[0, 1], [0, 1]] + K_r[:2, 2]

        def target(t):
            z = pivot[2] / max(scale[t], 0.2)
            uv = uv0 + shift[t] * s_r[0]
            return np.array([(uv[0] - K_r[0, 2]) * z / K_r[0, 0], (uv[1] - K_r[1, 2]) * z / K_r[1, 1], z])

        # Anchor on the visible face (what the 2D landmarks measure), not the skull.
        face = np.zeros(verts.shape[1], dtype=bool)
        for n in ("hockey_mask",):
            if n in names:
                face |= np.asarray(g.vertex_groups[names.index(n)]) > 0
        if face.any():
            pivot = verts[0, face].mean(0).astype(np.float64)
            uv0 = pivot[:2] / pivot[2] * K_r[[0, 1], [0, 1]] + K_r[:2, 2]
        else:
            face = mask

        if args.head_motion == "absolute":
            # The driving head's orientation towards its camera, as is (a head thrown back
            # stays thrown back), with the reference head's shape and place.
            rots_abs = r_d.copy()
            rots_abs[:, 2:] = rots[:, 2:]
            va = _posed_vertices_cam(identity, expr, rots_abs, drv["translation"].astype(np.float32),
                                     drv["extrinsics"])
            for t in range(T):
                verts[t] = va[t] - va[t, face].mean(0) + target(t)
        else:
            # Rotation relative to the driving clip's first frame, around the reference pose.
            rigid_rot = np.zeros_like(r_d)
            rigid_rot[:, :2] = r_d[:, :2]
            vd = _posed_vertices_cam(drv["identity"].astype(np.float32), np.zeros_like(e_d), rigid_rot,
                                     drv["translation"].astype(np.float32), drv["extrinsics"])
            base = vd[0, mask]
            for t in range(T):
                r, _, _ = _kabsch(base, vd[t, mask])
                verts[t] = (verts[t] - pivot) @ r.T + target(t)
    np.save(args.out_verts, verts.astype(np.float32))
    _progress(1.0, "done")
    print(f"[MFM] Retargeted {T} frames onto the reference head (expr {args.expression}, head {args.head_motion})", flush=True)


def cmd_editor_prep(args):
    """Data for MFM Face Editor: the unposed neutral head of an identity and the expression basis.

    GNM is linear in its expressions before skinning, so the editor in the ComfyUI process can turn a
    dragged point into expression offsets without this worker.
    """
    g = _get_models(False)["gnm_np"]
    data = np.load(args.in_npz)
    fitted = data["identity"].astype(np.float32)
    identity = _render_identity(fitted, args.identity_mode, args.prior_std, args.prior_seed, args.donor_npz)
    neutral = np.asarray(g(identity, np.zeros(g.expression_dim, np.float32), np.zeros((g.num_joints, 3), np.float32),
                           np.zeros(3, np.float32)), dtype=np.float32)
    if args.identity_mode in ("clean_prior", "prior_swapped_mesh"):
        S, c, d, _ = _size_match(g, fitted, identity)
        neutral = ((neutral - c) * S + c + d).astype(np.float32)
    basis = _CACHE_ROOT / "expression_basis_f16.npy"
    if not basis.exists():
        tmp = basis.with_name("expression_basis_f16.tmp.npy")
        np.save(tmp, np.asarray(g.expression_basis, dtype=np.float16))
        os.replace(tmp, basis)
    np.save(args.out_neutral, np.asarray(neutral, dtype=np.float32))
    _progress(1.0, "done")


def cmd_mitsuba(args):
    """Legacy: render given camera-space vertices with the original Mitsuba renderer."""
    data = np.load(args.in_npz)
    K = data["intrinsics"].astype(np.float32)
    W, H = int(data["size"][0]), int(data["size"][1])
    verts = np.load(args.verts)
    bg = np.load(args.bg_npy) if args.bg_npy else None
    mo, ov = _mitsuba_render(verts, K, W, H, bg)
    np.save(args.out_mesh_only, mo)
    if args.out_overlay:
        np.save(args.out_overlay, ov)
    _progress(1.0, "done")


def cmd_landmarks(args):
    from gnm.prediction.fitter.visualization import landmarks as vis_lm

    data = np.load(args.in_npz)
    pts_all = data["landmarks_2d"]
    wts_all = data["landmarks_weights"]
    W, H = int(data["size"][0]), int(data["size"][1])
    T = pts_all.shape[0]

    conn = _get_official_connectivity()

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

    def draw(t):
        bg = np.zeros((H, W, 3), dtype=np.uint8) if (bg_frames is None or args.style == "wireframe_black_bg") else np.array(bg_frames[t])
        pts = pts_all[t].copy()
        if sx != 1.0 or sy != 1.0:
            pts[:, 0] *= sx
            pts[:, 1] *= sy
        wts = wts_all[t]
        if args.style == "google_wireframe_green":
            fr = vis_lm.image_with_landmarks(
                image=bg, coordinates=pts, connectivity=conn,
                landmark_color=(0, 255, 0), line_color=(0, 220, 120),
                circle_radius=rad, line_thickness=thick,
            )
        else:
            w_norm = np.clip((wts - np.percentile(wts, 5)) / (np.percentile(wts, 95) - np.percentile(wts, 5) + 1e-6), 0, 1)
            lut = cv2.applyColorMap((w_norm * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)[:, ::-1]
            fr = vis_lm.image_with_landmarks(
                image=bg, coordinates=pts, connectivity=conn,
                landmark_colors=lut,
                circle_radius=rad, line_thickness=thick,
            )
        out[t] = fr

    with futures.ThreadPoolExecutor(max_workers=_num_threads()) as pool:
        for i, _ in enumerate(pool.map(draw, range(T))):
            if i % 16 == 0:
                _progress(i / max(1, T), "drawing landmarks")
    np.save(args.out_npy, out)
    _progress(1.0, "done")
    print(f"[MFM] Rendered {T} landmark wireframe frames ({args.style})", flush=True)


def build_parser() -> argparse.ArgumentParser:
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
    pe.add_argument("--track_refinement", type=int, default=2, help="ROI refinement passes per frame while tracking (official default 2)")
    pe.add_argument("--temporal_chunk", type=int, default=0, help="0 = fit the whole clip at once; 65 = legacy chunks")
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
    px.add_argument("--masks_npy", default="", help="uint8 [P, T, H, W]: one mask per person (person k = mask k)")
    px.add_argument("--shot_cuts", action="store_true", help="re-find every person after each camera cut")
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
    pr.add_argument("--expr_delta_npy", default="", help="(T, E) float32 expression offsets (MFM Face Editor)")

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

    pm = sub.add_parser("mitsuba")
    pm.add_argument("--in_npz", required=True)
    pm.add_argument("--verts", required=True)
    pm.add_argument("--bg_npy", default="")
    pm.add_argument("--out_mesh_only", required=True)
    pm.add_argument("--out_overlay", default="")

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

    sub.add_parser("daemon")
    return p


_COMMANDS = {"extract": cmd_extract, "extract_multi": cmd_extract_multi, "rerender": cmd_rerender, "landmarks": cmd_landmarks, "mitsuba": cmd_mitsuba, "retarget": cmd_retarget, "editor_prep": cmd_editor_prep}


def main():
    p = build_parser()
    args = p.parse_args()
    if args.cmd != "daemon":
        _COMMANDS[args.cmd](args)
        return
    import traceback

    print(f"__MFM_READY__ {_BACKEND}", flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            parsed = p.parse_args(json.loads(line))
            _COMMANDS[parsed.cmd](parsed)
            sys.stdout.write("__MFM_RESULT__" + json.dumps({"ok": True}) + "\n")
        except Exception as e:  # noqa: BLE001 - reported to the node
            sys.stdout.write("__MFM_RESULT__" + json.dumps({"ok": False, "error": f"{e}\n{traceback.format_exc()}"}) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
