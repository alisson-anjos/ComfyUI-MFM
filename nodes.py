"""ComfyUI-MFM (Mesh Face Motion) nodes for Google GNM v4 + MiniMax-H3 FaceMotion LoRA."""
from __future__ import annotations

import atexit
import dataclasses
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
import torch

from . import bake, body, headcut, mfm_render
from .dialogue import MFM_DialogueGuard

log = logging.getLogger("ComfyUI-MFM")

WORKER_SCRIPT = Path(__file__).resolve().parent / "gnm_worker.py"
CACHE_DIR = Path(tempfile.gettempdir()) / "comfyui_mfm_cache"
# The cache keeps fits (small, slow to redo) and posed vertices (big, quick to redo). It is trimmed to this size,
# vertices first, oldest first. MFM_CACHE_MAX_GB=0 keeps nothing but the current job's files.
CACHE_MAX_BYTES = int(float(os.environ.get("MFM_CACHE_MAX_GB", "2")) * 2**30)
_QUICK_TO_REDO = ("verts_", "retarget_", "mitsuba_")


def _is_quick(p: Path) -> bool:
    return any(p.name.startswith(x) or f"_{x}" in p.name for x in _QUICK_TO_REDO)


def _trim_cache(keep=()) -> None:
    """Keep the cache under CACHE_MAX_BYTES: delete posed vertices first, then whole old fits."""
    if not CACHE_DIR.exists():
        return
    keep = {Path(k).resolve() for k in keep}
    kept = lambda p: any(k == p or k in p.parents for k in keep)  # a kept file, or anything inside a kept folder
    files = [p for p in CACHE_DIR.rglob("*") if p.is_file()]
    total = sum(p.stat().st_size for p in files)
    if total <= CACHE_MAX_BYTES:
        return
    for p in sorted((p for p in files if _is_quick(p)), key=lambda p: p.stat().st_mtime):
        if total <= CACHE_MAX_BYTES:
            return
        if kept(p.resolve()):
            continue
        total -= p.stat().st_size
        p.unlink(missing_ok=True)
    dirs = [d for d in CACHE_DIR.iterdir() if d.is_dir()]
    for d in sorted(dirs, key=lambda d: d.stat().st_mtime):
        if total <= CACHE_MAX_BYTES:
            return
        if kept(d.resolve()) or any(d.resolve() in k.parents for k in keep):
            continue
        size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
        shutil.rmtree(d, ignore_errors=True)
        total -= size


def _handoff_dir(nbytes: int) -> Path:
    """Where frames are handed to the GNM worker: RAM (/dev/shm) when it has room, else the cache folder.

    The hand-off files only live while the worker reads them; in RAM they never touch the disk.
    """
    shm = Path("/dev/shm")
    if shm.is_dir():
        try:
            st = os.statvfs(shm)
            if st.f_bavail * st.f_frsize > 2 * nbytes + (1 << 30):
                d = shm / "comfyui_mfm"
                d.mkdir(parents=True, exist_ok=True)
                return d
        except OSError:
            pass
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR


def _store_verts(tmp: Path, out: Path) -> None:
    """Posed vertices on disk as float16: half the size, sub-millimetre precision."""
    np.save(out, np.load(tmp).astype(np.float16))
    Path(tmp).unlink(missing_ok=True)
    _trim_cache(keep=(out,))


def _load_verts(path: Path) -> np.ndarray:
    os.utime(path)  # recently used: trimmed last
    return np.load(path).astype(np.float32)
EXIT_NO_GPU = 17
GPU_START_RETRIES = 3
# VRAM the JAX fitter may need; ComfyUI frees only this much (not every model).
FIT_VRAM_BYTES = 3 * 1024 ** 3


def _cache_root() -> Path:
    try:
        import folder_paths

        root = Path(folder_paths.models_dir) / "mfm_gnm_v4"
    except Exception:
        root = Path(__file__).resolve().parent / "models"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _resolve_gnm_python() -> str:
    env_py = os.environ.get("MFM_GNM_PYTHON", "").strip()
    if env_py and Path(env_py).exists():
        return env_py
    venv = Path.home() / ".venvs" / "gnm_v4"
    for venv_py in (venv / "bin" / "python", venv / "Scripts" / "python.exe"):
        if venv_py.exists():
            return str(venv_py)
    return sys.executable


def _comfy_mm():
    try:
        import comfy.model_management as mm

        return mm
    except Exception:
        return None


def _interrupted() -> bool:
    mm = _comfy_mm()
    try:
        return bool(mm and mm.processing_interrupted())
    except Exception:
        return False


class _Progress:
    """Maps worker progress (0..1) onto a ComfyUI progress bar."""

    def __init__(self, lo: float = 0.0, hi: float = 1.0, steps: int = 1000):
        self.lo, self.hi, self.steps = lo, hi, steps
        try:
            import comfy.utils

            self.bar = comfy.utils.ProgressBar(steps)
        except Exception:
            self.bar = None

    def sub(self, lo: float, hi: float) -> "_Progress":
        child = _Progress.__new__(_Progress)
        child.lo = self.lo + (self.hi - self.lo) * lo
        child.hi = self.lo + (self.hi - self.lo) * hi
        child.steps, child.bar = self.steps, self.bar
        return child

    def __call__(self, frac: float) -> None:
        if self.bar is not None:
            v = self.lo + (self.hi - self.lo) * max(0.0, min(1.0, frac))
            self.bar.update_absolute(int(v * self.steps), self.steps)


class GNMWorker:
    """The GNM v4 worker process (its own venv): start, retry, stream progress, stop."""

    def __init__(self):
        self.proc: subprocess.Popen | None = None
        self.backend = "?"
        self.cpu_only = False
        self.lock = threading.Lock()

    def _env(self) -> dict:
        env = os.environ.copy()
        env.setdefault("OMP_NUM_THREADS", str(max(1, os.cpu_count() or 4)))
        env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        env.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0")
        env["MFM_CACHE_ROOT"] = str(_cache_root())
        env["PYTHONUNBUFFERED"] = "1"
        if self.cpu_only:
            env["MFM_ALLOW_CPU"] = "1"
            env["JAX_PLATFORMS"] = "cpu"
        return env

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self) -> None:
        proc, self.proc = self.proc, None
        if proc is None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def start(self) -> None:
        if self.alive():
            return
        for attempt in range(GPU_START_RETRIES + 1):
            if attempt == GPU_START_RETRIES and not self.cpu_only:
                log.warning("[MFM] JAX could not start on the GPU after %d tries; using the CPU.", attempt)
                self.cpu_only = True
            self.proc = subprocess.Popen(
                [_resolve_gnm_python(), "-u", str(WORKER_SCRIPT), "daemon"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env=self._env(),
                bufsize=1,
            )
            tail: list[str] = []
            assert self.proc.stdout is not None
            for line in self.proc.stdout:
                if line.startswith("__MFM_READY__"):
                    self.backend = line.split()[1] if len(line.split()) > 1 else "?"
                    log.info("[MFM] GNM worker ready (JAX on %s).", self.backend)
                    return
                tail = (tail + [line])[-40:]
            code = self.proc.wait()
            self.proc = None
            if code == EXIT_NO_GPU:
                log.warning("[MFM] JAX CUDA failed to start (attempt %d); restarting the worker.", attempt + 1)
                continue
            raise RuntimeError(f"ComfyUI-MFM worker failed to start (exit {code}):\n" + "".join(tail))
        raise RuntimeError("ComfyUI-MFM worker could not start.")

    def _request(self, cmd_args: list[str], progress: _Progress | None) -> None:
        self.start()
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(cmd_args) + "\n")
        self.proc.stdin.flush()

        stop_watch = threading.Event()

        def watch():  # kill the worker when the user presses Cancel
            while not stop_watch.wait(0.5):
                if _interrupted():
                    self.stop()
                    return

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        tail: list[str] = []
        try:
            for line in self.proc.stdout:
                if line.startswith("__MFM_PROGRESS__"):
                    parts = line.split(maxsplit=2)
                    if progress is not None and len(parts) >= 2:
                        try:
                            progress(float(parts[1]))
                        except ValueError:
                            pass
                    continue
                if line.startswith("__MFM_RESULT__"):
                    res = json.loads(line[len("__MFM_RESULT__"):])
                    if not res.get("ok"):
                        raise RuntimeError(f"ComfyUI-MFM worker failed:\n{res.get('error', '')}")
                    return
                if line.startswith("[MFM]"):
                    log.info(line.rstrip())
                tail = (tail + [line])[-40:]
        finally:
            stop_watch.set()
        mm = _comfy_mm()
        if _interrupted() and mm is not None:
            mm.throw_exception_if_processing_interrupted()
        self.stop()
        raise RuntimeError("ComfyUI-MFM worker exited unexpectedly:\n" + "".join(tail))

    def run(self, cmd_args: list[str], keep_models_loaded: bool, progress: _Progress | None = None) -> None:
        with self.lock:
            mm = _comfy_mm()
            if mm is not None and not self.cpu_only:
                try:  # make room for JAX without unloading every model
                    mm.free_memory(FIT_VRAM_BYTES, mm.get_torch_device())
                except Exception:
                    pass
            try:
                try:
                    self._request(cmd_args, progress)
                except RuntimeError as e:
                    msg = str(e)
                    oom = "RESOURCE_EXHAUSTED" in msg or "out of memory" in msg.lower()
                    if not oom or self.cpu_only:
                        raise
                    log.warning("[MFM] GPU has no room for the GNM fitter; retrying on the CPU.")
                    self.stop()
                    self.cpu_only = True
                    try:
                        self._request(cmd_args, progress)
                    finally:
                        self.cpu_only = False
                        self.stop()
            finally:
                if not keep_models_loaded:
                    self.stop()


class _GNMDispatcher:
    """Runs GNM v4 natively in ComfyUI's PyTorch + LiteRT process by default.

    Falls back to the legacy JAX subprocess worker when:
    - `backend="jax"` or `MFM_BACKEND=jax` is requested,
    - the legacy `mitsuba` CPU renderer is requested, or
    - `ai-edge-litert` is missing in ComfyUI's Python and `~/.venvs/gnm_v4`
      (or `MFM_GNM_PYTHON`) is available.
    """

    def __init__(self):
        from .gnm_native import NativeGNMRunner

        self._native = NativeGNMRunner(_cache_root)
        self._legacy = GNMWorker()
        self._warned_fallback = False

    @staticmethod
    def _has_native_litert() -> bool:
        import importlib.util

        return importlib.util.find_spec("ai_edge_litert") is not None

    @staticmethod
    def _has_legacy_venv() -> bool:
        env_py = os.environ.get("MFM_GNM_PYTHON", "").strip()
        if env_py and Path(env_py).exists():
            return True
        venv = Path.home() / ".venvs" / "gnm_v4"
        return any(p.exists() for p in (venv / "bin" / "python", venv / "Scripts" / "python.exe"))

    def _use_legacy(self, cmd_args: list[str] | None = None, backend: str | None = None) -> bool:
        if cmd_args and cmd_args[0] == "mitsuba":
            return True
        req = (backend or "").strip().lower()
        if req == "jax":
            return True
        if req == "":
            req = os.environ.get("MFM_BACKEND", "pytorch").strip().lower()
        if req == "jax":
            return True
        if self._has_native_litert():
            return False
        if self._has_legacy_venv():
            if not self._warned_fallback:
                self._warned_fallback = True
                log.warning(
                    "[MFM] ai-edge-litert is not installed in ComfyUI's Python; falling back to legacy JAX venv. "
                    "Install 'pip install ai-edge-litert scipy' in ComfyUI's Python to use the native PyTorch backend."
                )
            return True
        raise RuntimeError(
            "ComfyUI-MFM native PyTorch backend requires 'ai-edge-litert' and 'scipy'. "
            "Run: pip install ai-edge-litert scipy (or set backend='jax' with a legacy ~/.venvs/gnm_v4 venv)."
        )

    @property
    def backend(self) -> str:
        return self._legacy.backend if self._use_legacy() else self._native.backend

    def alive(self) -> bool:
        return self._native.alive() or self._legacy.alive()

    def stop(self) -> None:
        self._native.stop()
        self._legacy.stop()

    def run(self, cmd_args: list[str], keep_models_loaded: bool, progress: _Progress | None = None,
            backend: str | None = None) -> None:
        if self._use_legacy(cmd_args, backend=backend):
            self._legacy.run(cmd_args, keep_models_loaded, progress)
        else:
            self._native.run(cmd_args, keep_models_loaded, progress)


_WORKER = _GNMDispatcher()
atexit.register(_WORKER.stop)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _tensor_to_uint8(images: torch.Tensor, size: tuple[int, int] | None = None, chunk: int = 4) -> np.ndarray:
    """IMAGE -> uint8 numpy, a few frames at a time (a 4K clip as one float op needs several full copies of
    the video in RAM). `size` = (W, H) also resizes each chunk, so the full-size uint8 video is never held."""
    T, H, W = images.shape[:3]
    W_o, H_o = size or (W, H)
    out = np.empty((T, H_o, W_o) + tuple(images.shape[3:]), dtype=np.uint8)
    for i in range(0, T, chunk):
        c = images[i:i + chunk].detach()
        c = c.cpu().numpy() if c.dtype == torch.uint8 else (c.clamp(0, 1) * 255.0).round_().to(torch.uint8).cpu().numpy()
        out[i:i + len(c)] = _resize_frames(c, W_o, H_o) if size else c
    return out


def _uint8_to_tensor(arr) -> torch.Tensor:
    t = arr if isinstance(arr, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(arr))
    return t.to(torch.float32).div_(255.0)


def _work_size(W: int, H: int, max_width: int) -> tuple[int, int]:
    if max_width > 0 and W > max_width:
        scale = max_width / float(W)
        W_s, H_s = max(64, int(round(W * scale))), max(64, int(round(H * scale)))
        return W_s - W_s % 2, H_s - H_s % 2
    return W - W % 2, H - H % 2


def _resize_frames(frames: np.ndarray, W_s: int, H_s: int) -> np.ndarray:
    T, H, W = frames.shape[:3]
    if (W, H) == (W_s, H_s):
        return frames
    if W_s <= W and H_s <= H and (W > W_s or H > H_s) and (W - W_s > 1 or H - H_s > 1):
        import cv2

        out = np.empty((T, H_s, W_s, 3), dtype=np.uint8)
        for i in range(T):
            out[i] = cv2.resize(frames[i], (W_s, H_s), interpolation=cv2.INTER_AREA)
        return out
    return np.ascontiguousarray(frames[:, :H_s, :W_s])


def _hash_frames(frames: np.ndarray) -> "hashlib._Hash":
    h = hashlib.blake2b(digest_size=16)
    h.update(str(frames.shape).encode())
    h.update(memoryview(np.ascontiguousarray(frames)).cast("B"))
    return h


_TOPOLOGY: mfm_render.MeshTopology | None = None
_RENDERERS: dict[tuple, mfm_render.GNMRenderer] = {}


def _topology(need_uvs: bool = False) -> mfm_render.MeshTopology:
    global _TOPOLOGY
    if _TOPOLOGY is None or (need_uvs and _TOPOLOGY.triangle_uvs is None):
        _TOPOLOGY = mfm_render.MeshTopology.load(str(_cache_root() / "topology.npz"))
    return _TOPOLOGY


def _render(verts: np.ndarray, npz_path: str, opts: mfm_render.RenderOptions, background: np.ndarray | None,
            progress: _Progress | None, size: tuple[int, int] | None = None, texture: dict | None = None):
    """Rasterize on ComfyUI's GPU; fall back to the CPU only if the GPU has no room.

    `size` (W, H) renders at another resolution than the fit (same framing).
    """
    data = np.load(npz_path)
    fx = float(data["intrinsics"][0, 0])
    W, H = int(data["size"][0]), int(data["size"][1])
    if size is not None and tuple(size) != (W, H):
        fx *= size[0] / float(W)
        W, H = int(size[0]), int(size[1])
    v = torch.from_numpy(verts)
    bg = torch.from_numpy(background) if background is not None else None
    mm = _comfy_mm()
    devices = []
    if mm is not None:
        devices.append(mm.get_torch_device())
    elif torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    devices.append(torch.device("cpu"))
    cb = (lambda done, total: progress(done / total)) if progress is not None else None
    last_err = None
    for dev in dict.fromkeys(devices):
        try:
            key = (opts.key(), str(dev), texture["id"] if texture else "")
            r = _RENDERERS.get(key)
            if r is None:
                r = mfm_render.GNMRenderer(_topology(texture is not None), opts, dev, texture)
                _RENDERERS.clear()
                _RENDERERS[key] = r
            return r.render(v, fx, W, H, bg, progress=cb)
        except torch.OutOfMemoryError as e:
            last_err = e
            _RENDERERS.clear()
            if mm is not None:
                try:
                    mm.free_memory(2 * 1024 ** 3, dev)
                    mm.soft_empty_cache()
                    return mfm_render.GNMRenderer(_topology(texture is not None), opts, dev, texture).render(v, fx, W, H, bg, progress=cb)
                except torch.OutOfMemoryError as e2:
                    last_err = e2
            log.warning("[MFM] No room on %s for the mesh renderer; trying the next device.", dev)
            torch.cuda.empty_cache()
    raise RuntimeError(f"ComfyUI-MFM render failed: {last_err}")


_TRACKING = {"accurate": 2, "balanced": 1, "fast": 0}


def _fit_clip(frames_work: np.ndarray, fps: float, cal_steps: int, temp_steps: int, fast_landmarks: bool,
              tracking: str, keep_models_loaded: bool, progress: _Progress | None,
              expression_freedom: float = 1.0, temporal_smoothing: float = 1.0,
              landmark_model: str = "edge_xxs", gmr_expression_init: bool = False,
              backend: str = "pytorch") -> Path:
    """Track + fit a clip (uint8 frames already at working size); cached by content and settings."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    h = _hash_frames(frames_work)
    track_refinement = _TRACKING.get(tracking, 1)
    h.update(f"v2_{fps:.3f}_{cal_steps}_{temp_steps}_{fast_landmarks}_{track_refinement}".encode())
    if expression_freedom != 1.0 or temporal_smoothing != 1.0:  # default keeps the old cache keys
        h.update(f"_ef{expression_freedom:.3f}_sm{temporal_smoothing:.3f}".encode())
    if landmark_model != "edge_xxs" or gmr_expression_init:
        h.update(f"_lm{landmark_model}_gmre{int(bool(gmr_expression_init))}".encode())
    if backend != "pytorch":
        h.update(f"_bk{backend}".encode())
    work_dir = CACHE_DIR / f"fit_{h.hexdigest()}"
    work_dir.mkdir(parents=True, exist_ok=True)
    out_npz = work_dir / "gnm_params.npz"
    if out_npz.exists():
        os.utime(work_dir)
        return out_npz
    in_npy = _handoff_dir(frames_work.nbytes) / f"frames_{work_dir.name}.npy"
    np.save(in_npy, frames_work)
    try:
        _WORKER.run(
            [
                "extract",
                "--frames_npy", str(in_npy),
                "--out_npz", str(work_dir / "gnm_params.tmp.npz"),
                "--out_verts", str(work_dir / "verts_original_x1.000.npy"),
                "--fps", str(fps),
                "--cal_steps", str(cal_steps),
                "--temp_steps", str(temp_steps),
                "--max_width", "0",
                *(["--fast_landmarks"] if fast_landmarks else []),
                "--track_refinement", str(track_refinement),
                "--expr_freedom", str(expression_freedom),
                "--smoothing", str(temporal_smoothing),
                "--landmark_model", str(landmark_model),
                *(["--gmr_expression_init"] if gmr_expression_init else []),
            ],
            keep_models_loaded=keep_models_loaded,
            progress=progress,
            backend=backend,
        )
        os.replace(work_dir / "gnm_params.tmp.npz", out_npz)
        first = work_dir / "verts_original_x1.000.npy"
        if first.exists() and np.load(first, mmap_mode="r").dtype != np.float16:
            tmp = first.with_name("verts_original_x1.000.f32.npy")
            os.replace(first, tmp)
            _store_verts(tmp, first)
    finally:
        in_npy.unlink(missing_ok=True)
    _trim_cache(keep=(out_npz,))
    return out_npz


def _opts(render_options) -> mfm_render.RenderOptions:
    return mfm_render.RenderOptions.from_dict(render_options)


def _texture(render_options) -> dict | None:
    """Baked face texture attached by MFM GNM v4 Mesh Options (None = the usual colors)."""
    return (render_options or {}).get("texture")


def _identity_args(mode: str, prior_std: float, prior_seed: int, donor: str = "") -> tuple[str, str]:
    """(worker identity mode, cache signature)."""
    if mode in ("clean_prior", "prior_swapped_mesh"):
        return "clean_prior", f"prior_sized_{prior_std:.3f}_{prior_seed}"  # face kept at the fitted size
    if mode in ("donor", "donor_npz") and donor:
        return "donor_npz", f"donor_{hashlib.blake2b(donor.encode(), digest_size=8).hexdigest()}"
    return "original", "original"


def _pose_vertices(npz: str, identity_mode: str, prior_std: float, prior_seed: int, expression_scale: float,
                   donor: str, keep_models_loaded: bool, progress: _Progress | None) -> np.ndarray:
    """Posed camera-space vertices for an identity, cached next to the params."""
    mode, sig = _identity_args(identity_mode, prior_std, prior_seed, donor)
    stem = Path(npz).stem
    prefix = "" if stem == "gnm_params" else f"{stem}_"  # several people share one folder; single keeps old names
    out = Path(npz).with_name(f"{prefix}verts_{sig}_x{expression_scale:.3f}.npy")
    if not out.exists():
        tmp = out.with_suffix(".tmp.npy")
        _WORKER.run(
            [
                "rerender", "--in_npz", npz, "--out_verts", str(tmp),
                "--identity_mode", mode, "--prior_std", str(prior_std), "--prior_seed", str(prior_seed),
                "--donor_npz", donor, "--expression_scale", str(expression_scale),
            ],
            keep_models_loaded=keep_models_loaded,
            progress=progress,
        )
        _store_verts(tmp, out)
    return _load_verts(out)


# --------------------------------------------------------------------------
# Nodes
# --------------------------------------------------------------------------

class MFM_GNMMeshOptions:
    """Choose which parts of the GNM v4 head mesh are drawn, and how."""

    CATEGORY = "MFM / FaceMotion"
    FUNCTION = "build"
    RETURN_TYPES = ("MFM_RENDER_OPTS",)
    RETURN_NAMES = ("render_options",)

    @classmethod
    def INPUT_TYPES(cls):
        d = mfm_render.RenderOptions()
        return {
            "required": {
                "head_cut": (list(mfm_render.HEAD_CUTS), {"default": d.head_cut, "tooltip": "head: head without neck for Face Motion V3 512. head_and_neck: full GNM head mesh with neck. face_only: face mask + eyes + mouth only."}),
                "show_eyes": ("BOOLEAN", {"default": d.show_eyes, "tooltip": "Eyeballs: sclera, iris and pupil."}),
                "show_eye_shells": ("BOOLEAN", {"default": d.show_eye_shells, "tooltip": "Transparent cornea/eye exterior shells (hidden by default because they cover the pupils)."}),
                "show_mouth_interior": ("BOOLEAN", {"default": d.show_mouth_interior, "tooltip": "Teeth, gums, tongue and the inner mouth."}),
                "show_ears": ("BOOLEAN", {"default": d.show_ears, "tooltip": "Ears."}),
                "color_mode": (list(mfm_render.COLOR_MODES), {"default": d.color_mode, "tooltip": "For Face Motion V3 512, select gnm_studio for the same studio blue on every head. silky_blue uses the default blue material. regions colors each facial region. normals shows unlit camera-space normals. flat_gray gives a neutral clay finish."}),
                "shadows": ("BOOLEAN", {"default": d.shadows, "tooltip": "Cast shadows from the key light (enabled by default)."}),
                "supersample": ("INT", {"default": d.supersample, "min": 1, "max": 4, "tooltip": "Anti-aliasing samples per pixel side (3 = 9 samples). Higher is smoother and slower."}),
                "renderer": (["gpu", "mitsuba_cpu"], {"default": "gpu", "tooltip": "gpu: PyTorch rasterizer on ComfyUI's GPU (fast, matches the original look). mitsuba_cpu: the original Mitsuba CPU renderer (slow; ignores every option above)."}),
            },
            "optional": {
                "texture": ("MFM_TEXTURE", {"tooltip": "Optional baked face (MFM GNM v4 Bake Face Texture): the mesh is drawn with that person's skin instead of color_mode. GPU renderer only."}),
            },
        }

    def build(self, head_cut, show_eyes, show_eye_shells, show_mouth_interior, show_ears, color_mode, shadows, supersample, renderer,
              texture=None):
        opts = {
            "head_cut": head_cut, "show_eyes": show_eyes, "show_eye_shells": show_eye_shells,
            "show_mouth_interior": show_mouth_interior, "show_ears": show_ears, "color_mode": color_mode,
            "shadows": shadows, "supersample": supersample, "renderer": renderer,
        }
        if texture is not None:
            opts["texture"] = texture
        return (opts,)


def _mitsuba_requested(render_options) -> bool:
    return bool(render_options) and render_options.get("renderer") == "mitsuba_cpu"


class MFM_GNMExtractVideo:
    """Extract a GNM v4 head mesh video, 729 2D landmarks and .npz params from a ComfyUI IMAGE batch."""

    CATEGORY = "MFM / FaceMotion"
    FUNCTION = "extract"
    RETURN_TYPES = ("IMAGE", "IMAGE", "MFM_PARAMS", "MESH")
    RETURN_NAMES = ("mesh_only", "mesh_overlay", "mfm_params", "mesh")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "Input driving video frames (e.g. from VHS Load Video)."}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.5, "tooltip": "Frame rate of the driving video (used for temporal smoothness)."}),
                "render_mode": (
                    ["mesh_only", "prior_swapped_mesh"],
                    {
                        "default": "mesh_only",
                        "tooltip": "mesh_only: fitted head shape. prior_swapped_mesh: replaces head shape with a clean random prior N(0, prior_std) while keeping 100% of expressions/pose (reduces head-shape bias!).",
                    },
                ),
                "prior_std": ("FLOAT", {"default": 0.80, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "Standard deviation of the Gaussian prior identity when render_mode=prior_swapped_mesh (0.80 = clean natural variation)."}),
                "prior_seed": ("INT", {"default": 42, "min": 0, "max": 2147483647, "tooltip": "Random seed for sampling the clean prior head shape."}),
                "cal_steps": ("INT", {"default": 150, "min": 50, "max": 1000, "step": 50, "tooltip": "Calibration fitting steps (identity + camera on 32 keyframes). 100–150 is enough with the GMR warm start; 300 for extreme profiles."}),
                "temp_steps": ("INT", {"default": 200, "min": 50, "max": 1200, "step": 50, "tooltip": "Temporal fitting steps. The whole clip is fitted at once on the GPU, so the cost barely grows with the number of frames."}),
                "max_width": ("INT", {"default": 768, "min": 0, "max": 3840, "step": 64, "tooltip": "Max processing/render width in pixels (0 = native). 512–768 suits 480p/512p H3 video."}),
                "fast_landmarks": ("BOOLEAN", {"default": True, "tooltip": "ON (recommended): skips the second landmark refinement pass. Turn OFF only for extreme micro-expressions."}),
                "keep_models_loaded": ("BOOLEAN", {"default": False, "tooltip": "ON: keeps the GNM v4 models (PyTorch / LiteRT) loaded between runs, saving ~4–15 s per video. OFF: unloads them after each run to free RAM/VRAM."}),
                "tracking": (["balanced", "fast", "accurate"], {"default": "balanced", "tooltip": "Landmark ROI refinement passes per frame while tracking. accurate: 2 (Google default). balanced: 1, ~40% faster tracking, landmarks within ~0.1 px median. fast: 0."}),
            },
            "optional": {
                "render_options": ("MFM_RENDER_OPTS", {"tooltip": "Defaults to silky_blue. For Face Motion V3 512, connect Mesh Options and select gnm_studio."}),
                "expression_freedom": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 100.0, "step": 0.5, "tooltip": "Divides the expression prior weight. 1 = official. 10 lets the fit follow extreme expressions (grimaces, wide mouths) at the cost of a little more jitter."}),
                "temporal_smoothing": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 5.0, "step": 0.1, "tooltip": "Scales the temporal vertex velocity/acceleration terms. 1 = official. 0.3-0.5 keeps fast changes (quick mouth/brow moves); higher = smoother."}),
                "landmark_model": (["edge_xxs", "vit_large"], {"default": "edge_xxs", "tooltip": "GLR 729-landmark model. edge_xxs (~33 MB, default): fast. vit_large (~1.6 GB, auto-downloaded on first use): Google's high-accuracy model, much stronger on the 66 intraoral tongue landmarks, wide mouths, eyelids, and profiles."}),
                "gmr_expression_init": ("BOOLEAN", {"default": False, "tooltip": "OFF (default): fast 3-keyframe GMR identity warm start. ON: runs Google's GMR ViT-Large per frame to initialize all 383 expression dims (including the 32 tongue-out coefficients) and eye gaze before fitting — unlocks sticking tongue out and extreme mouth shapes past lip/teeth collision barriers (slower on CPU)."}),
                "backend": (["pytorch", "jax"], {"default": "pytorch", "tooltip": "pytorch (default): runs 100% natively in ComfyUI's PyTorch + ai-edge-litert (no separate venv). jax: legacy separate ~/.venvs/gnm_v4 subprocess worker."}),
                "mesh_frames": ("STRING", {"default": "", "tooltip": "Mesh export: frames for the MESH output. '' = all frames, '-1' = last, or a list like '0,50,100'."}),
                "mesh_yup": ("BOOLEAN", {"default": True, "tooltip": "Mesh export: convert OpenCV camera space (+Y down, +Z forward) to glTF/Blender Y-up."}),
                "mesh_center": ("BOOLEAN", {"default": True, "tooltip": "Mesh export: center the mesh on frame 0 bounding box (root motion kept)."}),
            },
        }

    def extract(self, images, fps, render_mode, prior_std, prior_seed, cal_steps, temp_steps, max_width,
                fast_landmarks=True, keep_models_loaded=False, tracking="balanced", render_options=None,
                expression_freedom=1.0, temporal_smoothing=1.0, landmark_model="edge_xxs", gmr_expression_init=False,
                backend="pytorch", mesh_frames="", mesh_yup=True, mesh_center=True):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        progress = _Progress()
        T, H, W = images.shape[:3]
        W_s, H_s = _work_size(W, H, max_width)
        frames_work = _tensor_to_uint8(images, (W_s, H_s))
        if T == 1:  # a single picture: the fit needs two frames, so it sees the picture twice (outputs keep one)
            frames_work = np.concatenate([frames_work, frames_work])

        mitsuba = _mitsuba_requested(render_options)
        id_mode = "clean_prior" if render_mode == "prior_swapped_mesh" else "original"
        out_npz = _fit_clip(frames_work, fps, cal_steps, temp_steps, fast_landmarks, tracking,
                            keep_models_loaded or mitsuba, progress.sub(0.0, 0.9),
                            float(expression_freedom), float(temporal_smoothing),
                            landmark_model=str(landmark_model), gmr_expression_init=bool(gmr_expression_init),
                            backend=str(backend))

        verts = _pose_vertices(str(out_npz), id_mode, prior_std, prior_seed, 1.0, "", keep_models_loaded or mitsuba, progress.sub(0.9, 0.92))
        if mitsuba:
            mo, ov = self._mitsuba(out_npz, verts, frames_work, keep_models_loaded)
        else:
            mo, ov = _render(verts, str(out_npz), _opts(render_options), frames_work, progress.sub(0.92, 1.0),
                             texture=_texture(render_options))
        progress(1.0)
        # MFM_MESH_EXPORT_PATCH_V1: native ComfyUI MESH (GNM v4 Head, camera space -> Y-up)
        _mesh_out = None
        try:
            _mesh_out = _mfm_mesh_to_comfy(
                np.asarray(verts)[:int(T)], _topology().triangles,
                _mfm_mesh_frames(int(T), mesh_frames),
                yup=bool(mesh_yup), center=bool(mesh_center),
            )
        except Exception as _e:
            print(f"[MFM] mesh export skipped: {_e}")
        return (_uint8_to_tensor(mo[:T]), _uint8_to_tensor(ov[:T]), {"npz_path": str(out_npz)}, _mesh_out)

    @staticmethod
    def _mitsuba(out_npz: Path, verts: np.ndarray, frames: np.ndarray, keep_models_loaded: bool):
        d = _handoff_dir(verts.nbytes + 3 * frames.nbytes)
        tag = out_npz.parent.name
        vp, bg, mo, ov = (d / f"mitsuba_verts_{tag}.npy", d / f"mitsuba_bg_{tag}.npy", d / f"mitsuba_mo_{tag}.npy",
                          d / f"mitsuba_ov_{tag}.npy")
        np.save(vp, verts)
        np.save(bg, frames)
        try:
            _WORKER.run(["mitsuba", "--in_npz", str(out_npz), "--verts", str(vp), "--bg_npy", str(bg),
                         "--out_mesh_only", str(mo), "--out_overlay", str(ov)], keep_models_loaded=keep_models_loaded)
            return np.load(mo), np.load(ov)
        finally:
            for p in (vp, bg, mo, ov):
                p.unlink(missing_ok=True)


class MFM_GNMIdentitySwap:
    """Fast re-render from MFM_PARAMS: swap head shape to a clean prior or donor identity, and scale expression."""

    CATEGORY = "MFM / FaceMotion"
    FUNCTION = "rerender"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("mesh_only",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mfm_params": ("MFM_PARAMS", {"tooltip": "Connect from MFM GNM v4 Extract (re-renders in seconds without re-running tracking or fitting)."}),
                "identity_mode": (
                    ["clean_prior", "original", "donor"],
                    {
                        "default": "clean_prior",
                        "tooltip": "clean_prior: neutral synthetic head shape N(0, prior_std) to avoid head-shape bias, scaled to the fitted face (same size and place, only the details change). original: fitted head. donor: borrow head shape from donor_params.",
                    },
                ),
                "prior_std": ("FLOAT", {"default": 0.80, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "Gaussian spread for clean_prior head shape (0.0 = mean template head, 0.80 = natural random head)."}),
                "prior_seed": ("INT", {"default": 42, "min": 0, "max": 2147483647, "tooltip": "Random seed for clean_prior identity."}),
                "expression_scale": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.5, "step": 0.05, "tooltip": "Multiplier for facial expression intensity (1.0 = original, 1.2–1.4 = more expressive, 0.7 = subtler)."}),
                "keep_models_loaded": ("BOOLEAN", {"default": False, "tooltip": "ON: keeps the GNM v4 models loaded for instant re-renders when tweaking seeds/expression_scale. OFF: unloads them after each run."}),
            },
            "optional": {
                "donor_params": ("MFM_PARAMS", {"tooltip": "Optional second MFM_PARAMS to borrow head shape from when identity_mode=donor."}),
                "render_options": ("MFM_RENDER_OPTS", {"tooltip": "Optional: which mesh parts to draw and how (MFM GNM v4 Mesh Options)."}),
            },
        }

    def rerender(self, mfm_params, identity_mode, prior_std, prior_seed, expression_scale,
                 keep_models_loaded=False, donor_params=None, render_options=None):
        progress = _Progress()
        npz = mfm_params["npz_path"]
        donor = donor_params["npz_path"] if (donor_params and "npz_path" in donor_params) else ""
        mitsuba = _mitsuba_requested(render_options)
        verts = _pose_vertices(npz, identity_mode, prior_std, prior_seed, expression_scale, donor,
                               keep_models_loaded or mitsuba, progress.sub(0.0, 0.5))
        if mitsuba:
            mo, _ = self._mitsuba_black(npz, verts, keep_models_loaded)
        else:
            mo, _ = _render(verts, npz, _opts(render_options), None, progress.sub(0.5, 1.0),
                            texture=_texture(render_options))
        progress(1.0)
        return (_uint8_to_tensor(mo),)

    @staticmethod
    def _mitsuba_black(npz: str, verts: np.ndarray, keep_models_loaded: bool):
        d = np.load(npz)
        W, H = int(d["size"][0]), int(d["size"][1])
        black = np.zeros((verts.shape[0], H, W, 3), dtype=np.uint8)
        return MFM_GNMExtractVideo._mitsuba(Path(npz), verts, black, keep_models_loaded)


class MFM_GNMFaceEditor:
    """Edit the mesh of a fitted clip by hand: drag points on the face at chosen frames (open the editor
    from the node), e.g. pull the tongue out or open the mouth at specific moments."""

    CATEGORY = "MFM / FaceMotion"
    FUNCTION = "edit"
    OUTPUT_NODE = True  # the editor panel lives on the node: its Load runs only this node
    RETURN_TYPES = ("IMAGE", "IMAGE", "MFM_PARAMS", "MFM_PEOPLE")
    RETURN_NAMES = ("mesh_only", "mesh_overlay", "mfm_params", "people")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "edits": ("STRING", {"default": "{}", "multiline": True, "tooltip": "Written by the editor (button on the node). Clear to {} to remove every edit."}),
                "identity_mode": (["original", "clean_prior"], {"default": "original", "tooltip": "Head shape of the output mesh, as in Identity Swap."}),
                "prior_std": ("FLOAT", {"default": 0.80, "min": 0.0, "max": 2.0, "step": 0.05}),
                "prior_seed": ("INT", {"default": 42, "min": 0, "max": 2147483647}),
                "keep_models_loaded": ("BOOLEAN", {"default": True, "tooltip": "Keep the GNM v4 models loaded between edits."}),
            },
            "optional": {
                "mfm_params": ("MFM_PARAMS", {"tooltip": "One face from Extract or Split People. Connect this OR people."}),
                "images": ("IMAGE", {"tooltip": "The original video: shown beside the mesh in the editor and used for mesh_overlay."}),
                "render_options": ("MFM_RENDER_OPTS", {"tooltip": "Optional: MFM GNM v4 Mesh Options (same look as the guide)."}),
                "people": ("MFM_PEOPLE", {"tooltip": "Connect Mesh Picker here. Switch faces in the editor. Both image outputs include all faces."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    def edit(self, mfm_params=None, edits="{}", identity_mode="original", prior_std=0.8, prior_seed=42,
             keep_models_loaded=True, images=None, render_options=None, unique_id=None, people=None):
        from . import editor

        if (mfm_params is None) == (people is None):
            raise ValueError("Connect either mfm_params for one face or people from Mesh Picker.")
        group = people if people is not None else _group([mfm_params])
        parts = _split_people(group) if people is not None else [mfm_params]
        try:
            state = json.loads(edits or "{}")
        except json.JSONDecodeError:
            state = {}
        if not isinstance(state, dict):
            state = {}
        tracks = state.get("tracks") or {"1": state}
        load = state.get("run") == "load"
        active = max(1, min(len(parts), int(state.get("person", 1))))
        sessions, updated, meshes = [], [], []
        progress = _Progress()
        options = render_options if render_options is not None else group.get("render_options")
        for i, part in enumerate(parts):
            step = progress.sub(.8*i/len(parts), .8*(i+1)/len(parts))
            npz = str(part["npz_path"])
            seed = int(prior_seed) + part.get("slot", i)
            sess, posed, frames, data = _editor_session(
                npz, identity_mode, prior_std, seed, images if not i else None, options, step.sub(0, .4))
            if i:
                if sess.size != sessions[0].size or len(posed) != len(meshes[0]):
                    raise ValueError("People must have the same frame size and duration.")
                sess.frames, sess.frames_full = sessions[0].frames, sessions[0].frames_full
            if (options or {}).get("color_mode") == "per_person":
                sess.vertex_colors = mfm_render.person_vertex_colors(_topology(), part.get("slot", i))
            sess.edits_text = json.dumps(tracks.get(str(i+1), {}))
            sess.person_count = len(parts)
            sessions.append(sess)
            if load:
                updated.append(part)
                meshes.append(posed)
                continue
            keys = editor.parse_edits(sess.edits_text)
            ident = editor.parse_identity(sess.edits_text)
            out_npz, verts = _edit_fit(npz, data, posed, keys, ident, identity_mode, prior_std, seed, step)
            previous_pose = part.get("pose_keys", [])
            if previous_pose and not any(k.get("pose") for k in keys):
                verts = _apply_pose_keys(verts, previous_pose)
                keys = previous_pose
            updated.append({**part, "npz_path": out_npz, "pose_keys": keys,
                            "identity_args": (identity_mode, prior_std, seed)})
            meshes.append(verts)
        if unique_id is not None:
            sessions[0].other_faces = sessions[1:]
            sessions[0].edits_text = edits
            editor.SESSIONS[str(unique_id)] = sessions[0]
        ui = {"mfm_face_editor": [{"sid": f"{sessions[0].npz}|{id(sessions[0])}", "frames": len(meshes[0])}]}
        result = _group(updated)
        if load:
            mo = ov = torch.zeros((1, 64, 64, 3))
        else:
            if not keep_models_loaded:
                _WORKER.stop()
            background = sessions[0].frames_full
            if people is not None:
                mo, ov = _render_people(result, meshes, background, options)
            else:
                mo, ov = _render(meshes[0], updated[0]["npz_path"], _opts(options), background,
                                 progress.sub(.8, 1), texture=_texture(options))
                mo, ov = _uint8_to_tensor(mo), _uint8_to_tensor(mo if ov is None else ov)
        progress(1.)
        return {"ui": ui, "result": (mo, ov, updated[active-1], result)}


def _edit_fit(npz, data, posed, keys, ident, identity_mode, prior_std, prior_seed, progress):
    from . import editor

    out_npz = npz
    verts = posed
    if keys or ident:
        delta = editor.edits_delta(keys, len(posed), data["expression_pca"].shape[1], _control_directions())
        stem = Path(npz).stem
        sig = editor.edits_signature(keys + ([{"identity": ident}] if ident else []))
        out_npz = str(Path(npz).with_name(f"{stem}_edit_{sig}.npz"))
        if not Path(out_npz).exists():
            from .face_controls import apply_joints, joints_at

            edited = dict(data)
            edited["expression_pca"] = (data["expression_pca"] + delta).astype(np.float32)
            if any(k.get("joints") for k in keys):  # GNM's own joints: eyes, head, neck, root translation
                rots, trans = data["rotations"].astype(np.float32).copy(), data["translation"].astype(np.float32).copy()
                for t in range(len(rots)):
                    rots[t], trans[t] = apply_joints(rots[t], trans[t], joints_at(keys, t, editor.key_weight))
                edited["rotations"], edited["translation"] = rots, trans
            if ident:  # the clip's shape: the worker adds it to whichever identity it renders
                edited["identity_edit"] = editor.identity_vector(ident, data["identity"].shape[-1])
            tmp = Path(out_npz).with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **edited)
            os.replace(tmp, out_npz)
        verts = _pose_vertices(out_npz, identity_mode, prior_std, prior_seed, 1.0, "", True,
                               progress.sub(0.3, 0.6))
    return out_npz, _apply_pose_keys(verts, keys)


def _apply_pose_keys(verts, keys):
    if not any(k.get("pose") for k in keys):
        return verts
    from . import editor
    from .face_controls import apply_pose, pose_at
    centre = _editor_centre_mask()
    return np.stack([apply_pose(v, pose_at(keys, t, editor.key_weight), centre) for t, v in enumerate(verts)])


_BASIS: dict = {}


def _editor_session(npz: str, identity_mode: str, prior_std: float, prior_seed: int, images, render_options,
                    progress: _Progress | None):
    """An editor Session for a fit (Face Editor and Face Tools). Returns (session, posed, frames at fit size, npz data)."""
    from . import editor

    data = dict(np.load(npz))
    W, H = int(data["size"][0]), int(data["size"][1])
    posed = _pose_vertices(npz, identity_mode, prior_std, prior_seed, 1.0, "", True, progress)
    frames = _tensor_to_uint8(images, (W, H)) if images is not None else None
    if frames is not None and len(frames) < len(posed):
        frames = np.concatenate([frames, np.repeat(frames[-1:], len(posed) - len(frames), axis=0)])
    opts, texture = _opts(render_options), _texture(render_options)
    sess = editor.Session(
        npz=npz, posed=posed, neutral=_editor_neutral(npz, identity_mode, prior_std, prior_seed),
        expr=data["expression_pca"].astype(np.float32), basis=_expression_basis(),
        K=data["intrinsics"].astype(np.float32), size=(W, H), fps=float(data["fps"][0]),
        handles=_editor_handles(), rigid_mask=_editor_rigid_mask(),
        render_frame=lambda v, bg, w, h, fx: _render_one(v, bg, w, h, fx, opts, texture),
        directions=_control_directions(), centre_mask=_editor_centre_mask(),
    )
    sess.landmarks, sess.landmark_edges = _editor_landmarks()
    topo = _topology()
    sess.triangles = np.asarray(topo.triangles, np.uint32)
    sess.vertex_colors = np.asarray(topo.vertex_colors(opts), np.float32)
    gnm = _gnm_forward()
    if gnm is not None and "rotations" in data and "translation" in data and "extrinsics" in data:
        sess.gnm = gnm
        sess.identity = data["identity"].astype(np.float32)
        sess.rotations = data["rotations"].astype(np.float32)
        sess.translation = data["translation"].astype(np.float32)
        sess.extrinsics = np.asarray(data["extrinsics"], np.float32).reshape(4, 4)
    parts = np.zeros(len(topo.template), np.uint8)
    for code, names in ((1, ("left_eye", "right_eye")), (2, ("upper_teeth_and_gums", "lower_teeth_and_gums")), (3, ("tongue",))):
        for n in names:
            g = topo.groups.get(n)
            if g is not None:
                parts[g] = code
    sess.parts = parts
    if frames is not None:
        pw, ph = sess.preview_size
        sess.frames = _resize_frames(frames[: len(posed)], pw, ph)
    sess.frames_full = frames
    return sess, posed, frames, data


def _gnm_forward():
    """GNM v4 in this process (numpy), for the editor's exact preview; None if the model file is not there yet."""
    if "gnm" not in _BASIS:
        path = _cache_root() / "gnm_cache" / "v4_0" / "gnm_head.npz"
        if not path.exists():
            return None
        from .gnm_forward import GNMForward

        _BASIS["gnm"] = GNMForward(str(path))
    return _BASIS["gnm"]


def _expression_basis() -> np.ndarray:
    path = _cache_root() / "expression_basis_f16.npy"
    if "b" not in _BASIS:
        if not path.exists():
            raise RuntimeError("[MFM] expression basis missing: the editor prep did not run.")
        _BASIS["b"] = np.load(path).astype(np.float32)
    return _BASIS["b"]


def _editor_neutral(npz: str, identity_mode: str, prior_std: float, prior_seed: int) -> np.ndarray:
    mode, sig = _identity_args(identity_mode, prior_std, prior_seed)
    stem = Path(npz).stem
    out = Path(npz).with_name(f"{stem}_neutral_{sig}.npy")
    if not out.exists() or not (_cache_root() / "expression_basis_f16.npy").exists():
        tmp = out.with_suffix(".tmp.npy")
        _WORKER.run(["editor_prep", "--in_npz", npz, "--out_neutral", str(tmp), "--identity_mode", mode,
                     "--prior_std", str(prior_std), "--prior_seed", str(prior_seed)], keep_models_loaded=True)
        os.replace(tmp, out)
    return np.load(out)


def _editor_handles() -> list:
    from . import editor

    topo = _topology()
    return editor.pick_handles(topo.template, topo.groups)


def _editor_landmarks() -> tuple[list, list]:
    """GNM v4's 729 landmarks as editor points: (vertex index, region of the nearest named handle) and the
    landmark wireframe edges. Empty when the landmark model metadata is not downloaded yet."""
    if "landmarks" in _BASIS:
        return _BASIS["landmarks"]
    out: tuple[list, list] = ([], [])
    try:
        root = _cache_root()
        cache = Path(os.environ.get("GNM_CACHE_DIR") or root / "gnm_cache")
        meta = cache / "prediction/v4_0/landmarks/head/edge_xxs/metadata.json"
        tasks = json.loads(meta.read_text(encoding="utf-8"))["signatures"][0]["tasks"]
        lm = next((t["landmarks"] for t in tasks if "landmarks" in t), {})
        idx = [int(i) for i in lm.get("landmark_indices", [])]
        edges = [[int(e["first"]), int(e["second"])] for e in lm.get("connectivity", [])]
        if not edges and (root / "connectivity_729.npy").is_file():
            edges = np.load(root / "connectivity_729.npy").astype(int).tolist()
        if idx:
            topo = _topology()
            hs = [h for h in _editor_handles() if h["region"] != "gaze"]
            hp = topo.template[[h["vertex"] for h in hs]]
            pts = []
            for v in idx:
                d = np.linalg.norm(hp - topo.template[v], axis=1)
                j = int(np.argmin(d))
                pts.append({"vertex": v, "region": hs[j]["region"] if d[j] < 0.03 else "other"})
            out = (pts, edges)
    except Exception as e:
        print(f"[MFM] Face Editor: no dense landmarks ({e})")
    _BASIS["landmarks"] = out
    return out


def _control_directions() -> dict:
    """Named expression controls (tongue_out, jaw_open, ...) as directions in GNM's expression space."""
    if "dirs" not in _BASIS:
        from . import face_controls

        topo = _topology()
        gnm = _gnm_forward()
        _BASIS["dirs"] = face_controls.expression_directions(_expression_basis(), topo.template, _editor_handles(),
                                                             topo.groups, gnm.expression_names if gnm is not None else None)
    return _BASIS["dirs"]


def _editor_centre_mask() -> np.ndarray:
    topo = _topology()
    m = topo.groups.get("hockey_mask")
    return m if m is not None and m.any() else _editor_rigid_mask()


def _editor_rigid_mask() -> np.ndarray:
    topo = _topology()
    m = np.zeros(len(topo.template), dtype=bool)
    for n in ("forehead_region", "left_temple_region", "right_temple_region", "ears", "middle_brow_region"):
        g = topo.groups.get(n)
        if g is not None:
            m |= g
    return m


def _render_one(verts: np.ndarray, bg: np.ndarray | None, W: int, H: int, fx: float, opts, texture):
    mm = _comfy_mm()
    dev = mm.get_torch_device() if mm is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    key = ("editor", opts.key(), str(dev), texture["id"] if texture else "")
    r = _RENDERERS.get(key)
    if r is None:
        r = mfm_render.GNMRenderer(_topology(texture is not None), opts, dev, texture)
        _RENDERERS[key] = r
    b = torch.from_numpy(bg[None]) if bg is not None else None
    mo, ov = r.render(torch.from_numpy(np.ascontiguousarray(verts[None])), fx, W, H, b)
    return mo[0].numpy(), (ov[0].numpy() if ov is not None else None)


class MFM_FaceTools:
    """The Face Editor's controls as tools for an agent (MFM VLM Agent): look at a frame, set named controls,
    align the mesh to points found in the video. Starts from the edits given (e.g. the Face Editor's)."""

    CATEGORY = "MFM / Agent"
    FUNCTION = "build"
    RETURN_TYPES = ("MFM_AGENT_TOOLS",)
    RETURN_NAMES = ("tools",)

    @classmethod
    def INPUT_TYPES(cls):
        from .face_controls import EXPRESSION_CONTROLS

        return {
            "required": {
                "mfm_params": ("MFM_PARAMS", {"tooltip": "From MFM GNM v4 Extract."}),
                "images": ("IMAGE", {"tooltip": "The original video: the agent compares the mesh with it."}),
                "edits": ("STRING", {"default": "{}", "multiline": True, "tooltip": "Edits to start from (Face Editor format, with its marked frames)."}),
                "controls": ("STRING", {"default": "all", "tooltip": "Expression controls the agent may use, comma separated, or all. Available: " + ", ".join(EXPRESSION_CONTROLS)}),
                "allow_head_pose": ("BOOLEAN", {"default": True, "tooltip": "Let the agent move, scale and turn the whole head (fixes a mesh off the head)."}),
                "marked_frames": ("STRING", {"default": "", "tooltip": "Frames to fix in mode 'marked', e.g. 12, 40-55 (added to the frames marked in the editor)."}),
                "identity_mode": (["original", "clean_prior"], {"default": "original"}),
                "prior_std": ("FLOAT", {"default": 0.80, "min": 0.0, "max": 2.0, "step": 0.05}),
                "prior_seed": ("INT", {"default": 42, "min": 0, "max": 2147483647}),
            },
            "optional": {
                "render_options": ("MFM_RENDER_OPTS", {"tooltip": "Same look as the guide (what the agent sees)."}),
            },
        }

    def build(self, mfm_params, images, edits, controls, allow_head_pose, marked_frames, identity_mode, prior_std,
              prior_seed, render_options=None):
        from . import editor
        from .face_tools import FaceTools, parse_frames

        sess, posed, _, _ = _editor_session(str(mfm_params["npz_path"]), identity_mode, prior_std, prior_seed,
                                            images, render_options, None)
        try:
            data = json.loads(edits or "{}")
        except json.JSONDecodeError:
            data = {}
        keys = editor.parse_edits(edits)
        marks = sorted(set(int(m) for m in (data.get("marks") or []) if 0 <= int(m) < len(posed))
                       | set(parse_frames(marked_frames, len(posed))))
        allowed = None if controls.strip().lower() in ("", "all") else [c.strip() for c in controls.split(",") if c.strip()]
        return (FaceTools(sess, keys, allowed, bool(allow_head_pose), marks),)


class MFM_VLMAgent:
    """A vision-language model fixes the mesh with the tools, turn by turn, live on the node (Stop / Pause).
    Molmo-3 (SuperSAM Load Molmo-3) is the default: it watches video and finds positions. Any VLM from Load CLIP
    works too (it judges and moves the sliders; no pointing)."""

    CATEGORY = "MFM / Agent"
    FUNCTION = "run"
    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("edits", "log", "spans")
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        from .agent import DEFAULT_TEMPLATE

        return {
            "required": {
                "tools": ("MFM_AGENT_TOOLS",),
                "mode": (["auto", "marked", "scan"], {"default": "auto", "tooltip": "auto: find the wrong spans, then fix them. marked: fix only the marked frames. scan: only find and mark the spans (review them in the editor)."}),
                "task": ("STRING", {"default": "", "multiline": True, "tooltip": "Extra instructions, e.g. 'Only fix the tongue.'"}),
                "prompt_template": ("STRING", {"default": DEFAULT_TEMPLATE, "multiline": True, "tooltip": "Prompt of each fix turn. Fields: {task} {span_start} {span_end} {frames} {frame} {state} {problems} {measures} (the mesh's mouth gap, eyes and tongue, measured in 3D) {tools} {history}."}),
                "max_steps": ("INT", {"default": 40, "min": 1, "max": 1000, "tooltip": "Model turns in total (fix phase)."}),
                "steps_per_span": ("INT", {"default": 6, "min": 1, "max": 50}),
                "max_spans": ("INT", {"default": 12, "min": 1, "max": 200}),
                "max_new_tokens": ("INT", {"default": 768, "min": 32, "max": 16384, "tooltip": "Longest reply per turn. A reply cut in the middle of its JSON is asked again once with twice as many. With thinking on, at least 4096 are used (the thinking counts too)."}),
                "temperature": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "top_p": ("FLOAT", {"default": 0.95, "min": 0.0, "max": 1.0, "step": 0.01}),
                "top_k": ("INT", {"default": 0, "min": 0, "max": 1000}),
                "repetition_penalty": ("FLOAT", {"default": 1.05, "min": 0.8, "max": 2.0, "step": 0.01}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2147483647}),
            },
            "optional": {
                "molmo3": ("MOLMO3_VLM", {"tooltip": "SuperSAM Load Molmo-3 (VLM only). Default model: sees video and points; enables the align tool."}),
                "clip": ("CLIP", {"tooltip": "Or any vision-language model from Load CLIP (Qwen3.5...)."}),
                "thinking": ("BOOLEAN", {"default": False, "tooltip": "Thinking mode of CLIP models that have one (Qwen3.5...): the model reasons before each answer. Slower, often more careful; max_new_tokens grows to at least 4096. Molmo-3 has no thinking mode."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    def run(self, tools, mode, task, prompt_template, max_steps, steps_per_span, max_spans, max_new_tokens, temperature,
            top_p, top_k, repetition_penalty, seed, molmo3=None, clip=None, thinking=False, unique_id=None):
        from . import agent

        vlm = agent.as_vlm(molmo3, clip, thinking)
        pointer = molmo3 if molmo3 is not None else None
        gen = dict(max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p, top_k=top_k,
                   repetition_penalty=repetition_penalty, seed=seed)
        if thinking and molmo3 is None and clip is not None:
            gen["max_new_tokens"] = max(int(max_new_tokens), 4096)
        send = None
        try:
            from server import PromptServer

            send = PromptServer.instance.send_sync
        except Exception:
            pass
        edits, log_text, spans = agent.run_agent(
            vlm, tools, mode=mode, task=task, template=prompt_template, gen=gen, max_steps=max_steps,
            steps_per_span=steps_per_span, max_spans=max_spans, pointer=pointer, node_id=unique_id, send=send)
        return {"ui": {"text": [log_text]}, "result": (edits, log_text, json.dumps(spans))}


class MFM_GNMRetargetToImage:
    """Fit the head in a reference image, then drive it with the motion of another video.

    The mesh video comes out at the reference image's size and framing, and its
    first frame lines up with the reference: the guide an FFP (first-frame)
    LoRA needs.
    """

    CATEGORY = "MFM / FaceMotion"
    FUNCTION = "retarget"
    RETURN_TYPES = ("IMAGE", "IMAGE", "MFM_PARAMS")
    RETURN_NAMES = ("mesh_only", "mesh_overlay", "reference_params")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "reference_image": ("IMAGE", {"tooltip": "The image whose head (identity, position, size, pose) the mesh keeps. For FFP: the first frame of the video to generate. Only the first image of the batch is used."}),
                "driving_params": ("MFM_PARAMS", {"tooltip": "mfm_params of the driving video, from MFM GNM v4 Extract."}),
                "expression": (["blend", "absolute", "relative", "reference"], {"default": "blend", "tooltip": "blend (FFP default): frame 0 has the reference's own expression, then it eases into the driving expressions as they are over blend_frames (an open mouth in the guide opens). absolute: the driving expressions from frame 0. relative: the reference's own expression plus the driving changes since its first frame (frame 0 matches the reference, but an expression already present at the start is lost). reference: frozen reference expression."}),
                "expression_scale": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.5, "step": 0.05, "tooltip": "Multiplier for the transferred expression changes."}),
                "head_motion": (["relative", "absolute", "off"], {"default": "relative", "tooltip": "relative (FFP default): frame 0 is exactly the reference's head pose, place and size; the guide's rotation, movement and zoom since its first frame are applied from there. absolute: the guide's head orientation as is (frame 0 will not match a tilted reference). off: the head stays in the reference pose."}),
                "translation_scale": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05, "tooltip": "Multiplier for the head movement (metric, camera space). 0 = rotate in place."}),
                "eyes": (["blend", "absolute", "relative", "reference"], {"default": "blend", "tooltip": "Eye rotation (gaze): blend (from the reference's gaze into the guide's), absolute, relative to the guide's first frame, or frozen."}),
                "identity_mode": (["original", "clean_prior", "driving"], {"default": "original", "tooltip": "Head shape: original = fitted from the reference image; clean_prior = random neutral shape N(0, prior_std); driving = the driving person's shape."}),
                "prior_std": ("FLOAT", {"default": 0.80, "min": 0.0, "max": 2.0, "step": 0.05}),
                "prior_seed": ("INT", {"default": 42, "min": 0, "max": 2147483647}),
                "max_width": ("INT", {"default": 768, "min": 0, "max": 3840, "step": 64, "tooltip": "Max width for fitting the reference image (0 = native). The output is always rendered at the reference image's own size."}),
                "cal_steps": ("INT", {"default": 300, "min": 50, "max": 1000, "step": 50, "tooltip": "Fitting steps for the reference image (one image: cheap, more steps = better shape)."}),
                "keep_models_loaded": ("BOOLEAN", {"default": False, "tooltip": "Keep the GNM v4 models loaded between runs."}),
                "blend_frames": ("INT", {"default": 12, "min": 1, "max": 120, "tooltip": "With blend: frames to go from the reference's expression/gaze to the guide's."}),
            },
            "optional": {
                "render_options": ("MFM_RENDER_OPTS", {"tooltip": "Optional: which mesh parts to draw and how (MFM GNM v4 Mesh Options)."}),
            },
        }

    def retarget(self, reference_image, driving_params, expression, expression_scale, head_motion, translation_scale,
                 eyes, identity_mode, prior_std, prior_seed, max_width, cal_steps, keep_models_loaded=False,
                 blend_frames=12, render_options=None):
        progress = _Progress()
        ref = reference_image[:1]
        H0, W0 = ref.shape[1:3]
        # Video models need sizes divisible by 32 (MiniMax-H3: 16x VAE x 2x2 patches); round the
        # reference to the nearest valid size so the guide never breaks the sampler.
        Hr, Wr = max(32, round(H0 / 32) * 32), max(32, round(W0 / 32) * 32)
        if (Hr, Wr) != (H0, W0):
            log.info("[MFM] Retarget: reference %dx%d resized to %dx%d (multiple of 32)", W0, H0, Wr, Hr)
            ref = torch.nn.functional.interpolate(ref.movedim(-1, 1).float(), size=(Hr, Wr), mode="bicubic",
                                                  align_corners=False, antialias=True).movedim(1, -1).clamp(0, 1)
            H0, W0 = Hr, Wr
        ref_u8 = _tensor_to_uint8(ref)
        W_s, H_s = _work_size(W0, H0, max_width)
        ref_work = _resize_frames(ref_u8, W_s, H_s)
        # A still is fitted as a 2-frame clip; the fitter machinery is shared with videos.
        ref_npz = _fit_clip(np.repeat(ref_work, 2, axis=0), 24.0, cal_steps, 50, False, "accurate",
                            True, progress.sub(0.0, 0.7))
        drive_npz = driving_params["npz_path"]
        sig = hashlib.blake2b(
            f"{drive_npz}|{expression}|{expression_scale:.3f}|{head_motion}|{translation_scale:.3f}|{eyes}|"
            f"{identity_mode}|{prior_std:.3f}|{prior_seed}|{blend_frames}|v2".encode(), digest_size=10).hexdigest()
        out = ref_npz.with_name(f"retarget_{sig}.npy")
        if not out.exists():
            tmp = out.with_suffix(".tmp.npy")
            mode = {"clean_prior": "clean_prior", "driving": "driving"}.get(identity_mode, "original")
            _WORKER.run(
                ["retarget", "--ref_npz", str(ref_npz), "--drive_npz", drive_npz, "--out_verts", str(tmp),
                 "--expression", expression, "--expression_scale", str(expression_scale),
                 "--head_motion", head_motion, "--translation_scale", str(translation_scale), "--eyes", eyes,
                 "--blend_frames", str(blend_frames),
                 "--identity_mode", mode, "--prior_std", str(prior_std), "--prior_seed", str(prior_seed)],
                keep_models_loaded=keep_models_loaded,
                progress=progress.sub(0.7, 0.8),
            )
            _store_verts(tmp, out)
        elif not keep_models_loaded:
            _WORKER.stop()
        verts = _load_verts(out)
        bg = np.repeat(ref_u8, verts.shape[0], axis=0)
        mo, ov = _render(verts, str(ref_npz), _opts(render_options), bg, progress.sub(0.8, 1.0), size=(W0, H0),
                         texture=_texture(render_options))
        progress(1.0)
        return (_uint8_to_tensor(mo), _uint8_to_tensor(ov), {"npz_path": str(ref_npz)})


class MFM_GNMLandmarks2D:
    """Render official Google GNM v4 729-point wireframe landmarks (with 637 edges + TURBO confidence)."""

    CATEGORY = "MFM / FaceMotion"
    FUNCTION = "render"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("landmarks_image",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mfm_params": ("MFM_PARAMS", {"tooltip": "Connect from MFM GNM v4 Extract (renders 729 dense landmarks + 637 official Google wireframe edges)."}),
                "style": (
                    ["wireframe_confidence_turbo", "google_wireframe_green", "wireframe_black_bg"],
                    {
                        "default": "wireframe_confidence_turbo",
                        "tooltip": "wireframe_confidence_turbo: TURBO confidence heatmap. google_wireframe_green: classic Google green wireframe. wireframe_black_bg: pure black background guide.",
                    },
                ),
                "circle_radius": ("FLOAT", {"default": 1.8, "min": 0.5, "max": 6.0, "step": 0.2, "tooltip": "Landmark dot radius (auto-scales with image resolution)."}),
                "line_thickness": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 4.0, "step": 0.5, "tooltip": "Wireframe edge thickness (auto-scales with image resolution)."}),
            },
            "optional": {
                "images": ("IMAGE", {"tooltip": "Optional original video frames to draw the wireframe over. Leave disconnected for a pure black background."}),
            },
        }

    def render(self, mfm_params, style, circle_radius, line_thickness, images=None):
        params_path = mfm_params["npz_path"]
        with tempfile.TemporaryDirectory(dir=_handoff_dir(images.numel() if images is not None else 0)) as td:
            bg_npy = ""
            if images is not None and style != "wireframe_black_bg":
                bg_npy = str(Path(td) / "bg.npy")
                np.save(bg_npy, _tensor_to_uint8(images))
            out_npy = str(Path(td) / "lm.npy")
            _WORKER.run(
                [
                    "landmarks",
                    "--in_npz", params_path,
                    "--bg_npy", bg_npy,
                    "--out_npy", out_npy,
                    "--style", style,
                    "--circle_radius", str(circle_radius),
                    "--line_thickness", str(line_thickness),
                ],
                keep_models_loaded=_WORKER.alive(),
                progress=_Progress(),
            )
            return (_uint8_to_tensor(np.load(out_npy)),)


class MFM_H3FaceMotionPrompt:
    """Build MiniMax-H3 compliant Ref2VA or FFP prompts matching the exact FaceMotion LoRA training format."""

    CATEGORY = "MFM / FaceMotion"
    FUNCTION = "build"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mode": (["Ref2VA", "FFP"], {"default": "Ref2VA", "tooltip": "Ref2VA: studio reference portrait as <Picture 1>. FFP: first video frame as <Picture 1>."}),
                "trigger": ("STRING", {"default": "face_motion:", "tooltip": "LoRA trigger prefix trained on the FaceMotion dataset (default: face_motion:)."}),
                "subject_1_desc": (
                    "STRING",
                    {
                        "default": "the person in <Picture 1>",
                        "multiline": True,
                        "tooltip": "Concise description of <Subject 1> (keep generic like 'the person in <Picture 1>' to let the reference image drive appearance).",
                    },
                ),
                "scene_action": (
                    "STRING",
                    {
                        "default": "A medium close-up shot with natural lighting, holding a static shot. <Subject 1> performs natural facial expressions and head movements.",
                        "multiline": True,
                        "tooltip": "Shot framing, lighting, camera motion, and high-level action (keep short so the 3D mesh guide drives expressions).",
                    },
                ),
                "spoken_dialogue": ("STRING", {"default": "", "multiline": True, "tooltip": "Optional verbatim spoken line — automatically wrapped in MiniMax-H3 <d>[Language] ...</d> tags."}),
                "language": ("STRING", {"default": "English", "tooltip": "Spoken language tag for <d>[Language] ...</d> (e.g. English, Portuguese, Spanish)."}),
                "soundscape": ("STRING", {"default": "N/A", "tooltip": "Brief ambient sound description, or N/A if silent."}),
                "music": ("STRING", {"default": "N/A", "tooltip": "Brief non-diegetic background music description, or N/A if none."}),
            }
        }

    def build(self, mode, trigger, subject_1_desc, scene_action, spoken_dialogue, language, soundscape, music):
        trig = trigger.strip()
        action = scene_action.strip()
        dlg = spoken_dialogue.strip()
        if dlg:
            speaker = "<Subject 1> (S1)" if mode == "Ref2VA" else "The person (S1)"
            action = f"{action} {speaker} says: <d>[{language.strip()}] {dlg}</d>"

        snd = soundscape.strip() or "N/A"
        mus = music.strip() or "N/A"

        if mode == "Ref2VA":
            sub = subject_1_desc.strip()
            if not sub.startswith("<Subject 1>"):
                sub = f"<Subject 1> is {sub}."
            prompt = (
                f"{trig}\n"
                f"subject_definitions:\n{sub}\n"
                f"detailed_description: Live-action. [Shot 1] {action}\n"
                f"overall_soundscape: {snd}\n"
                f"non_diegetic_music: {mus}\n"
            )
        else:
            prompt = (
                f"{trig}\n"
                f"For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n\n"
                f"integrated_multimodal_description: [Shot 1] Live-action, {action}\n"
                f"overall_soundscape: {snd}\n"
                f"non_diegetic_music: {mus}\n"
            )
        return (prompt,)


class MFM_HeadCutoutOverlay:
    """Original video with the person's head erased and the GNM mesh drawn in its place."""

    CATEGORY = "MFM / FaceMotion"
    FUNCTION = "compose"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("guide", "head_mask")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The original video frames (the same clip the mesh came from)."}),
                "mesh_only": ("IMAGE", {"tooltip": "mesh_only from MFM GNM v4 Extract / Identity Swap (black background). Resized to the video if needed."}),
                "fill": (list(headcut.FILLS), {"default": "gray", "tooltip": "What replaces the erased head. gray/black: a flat hole (clearest for a model that has to generate the head). blur: a heavy blur of the original. background: median of the frames where the head is elsewhere (static cameras), inpainted where never visible. none: nothing is erased, the mesh is drawn straight over the original head."}),
                "head_margin": ("FLOAT", {"default": 0.06, "min": 0.0, "max": 0.5, "step": 0.01, "tooltip": "Dilation around the mesh, as a fraction of the head height (face contour, beard, ears)."}),
                "hair_extent": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.5, "step": 0.05, "tooltip": "How far the mask grows up and sideways to cover hair, as a fraction of the head height. 0 = mesh outline only."}),
                "below_chin": ("FLOAT", {"default": 0.03, "min": 0.0, "max": 0.5, "step": 0.01, "tooltip": "How far under the mesh's lowest point the mask may reach (keeps the neck and body)."}),
                "temporal_smooth": ("INT", {"default": 2, "min": 0, "max": 8, "tooltip": "Averages the mask over +-N frames to stop flicker."}),
                "feather": ("INT", {"default": 4, "min": 0, "max": 64, "tooltip": "Soft edge of the erased area, in pixels."}),
                "gray_level": ("INT", {"default": 128, "min": 0, "max": 255, "tooltip": "Gray value for fill=gray."}),
            },
            "optional": {
                "extra_mask": ("MASK", {"tooltip": "Optional head/hair mask (e.g. from SAM) added to the computed one; catches long hair, hats, etc."}),
                "overlay_mesh": ("IMAGE", {"tooltip": "Optional mesh drawn on top instead of mesh_only, e.g. mesh_only of MFM Body + GNM Head (whole body). The head area is still found from mesh_only (head mesh); the overlay mesh's own outline (dilated by body_margin) is erased too."}),
                "mesh_edge_blur": ("INT", {"default": 2, "min": 0, "max": 32, "tooltip": "Soft edge of the mesh over the video, in pixels (fades inside the mesh outline, no dark halo). 0 = hard edge."}),
                "body_margin": ("FLOAT", {"default": 0.015, "min": 0.0, "max": 0.2, "step": 0.005, "tooltip": "Dilation around overlay_mesh, as a fraction of the frame height (covers clothes around the body mesh)."}),
            },
        }

    def compose(self, images, mesh_only, fill, head_margin, hair_extent, below_chin, temporal_smooth, feather,
                gray_level, extra_mask=None, overlay_mesh=None, body_margin=0.015, mesh_edge_blur=2):
        frames = _tensor_to_uint8(images)
        T, H, W = frames.shape[:3]
        mesh = _tensor_to_uint8(mesh_only)
        if len(mesh) != T:
            raise ValueError(f"MFM Head Cutout: {T} video frames but {len(mesh)} mesh frames; use the same clip.")
        if mesh.shape[1:3] != (H, W):
            import cv2
            mesh = np.stack([cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR) for m in mesh])
        sil = headcut.mesh_silhouette(mesh)
        masks = headcut.head_masks(sil, head_margin, hair_extent, below_chin)
        if extra_mask is not None:
            em = extra_mask.detach().float().cpu().numpy()
            if em.ndim == 2:
                em = em[None]
            if em.shape[1:] != (H, W):
                import cv2
                em = np.stack([cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR) for m in em])
            em = np.broadcast_to(em, (T, H, W)) if len(em) == 1 else em[:T]
            masks = np.maximum(masks, (em > 0.5).astype(np.float32))
        if overlay_mesh is not None:
            import cv2
            over = _tensor_to_uint8(overlay_mesh)
            if len(over) != T:
                raise ValueError(f"MFM Head Cutout: {T} video frames but {len(over)} overlay_mesh frames; use the same clip.")
            if over.shape[1:3] != (H, W):
                over = np.stack([cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR) for m in over])
            r = max(1, int(round(body_margin * H)))
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
            bsil = headcut.mesh_silhouette(over)
            masks = np.maximum(masks, np.stack([cv2.dilate(b.astype(np.uint8), k) for b in bsil]).astype(np.float32))
            mesh = over
        masks = headcut.smooth_time(masks, temporal_smooth)
        out = headcut.compose(frames, mesh, masks, fill, gray_level, feather, mesh_edge_blur)
        return (_uint8_to_tensor(out), torch.from_numpy(headcut.feather(masks, feather)))


class MFM_GNMBakeTexture:
    """Fit the head in a photo and bake that face into a GNM v4 UV texture (optional textured meshes)."""

    CATEGORY = "MFM / FaceMotion"
    FUNCTION = "bake"
    RETURN_TYPES = ("MFM_TEXTURE", "IMAGE", "IMAGE", "MFM_PARAMS")
    RETURN_NAMES = ("texture", "uv_map", "preview", "reference_params")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "reference_image": ("IMAGE", {"tooltip": "A photo of the face to bake (frontal works best; the unseen side is mirrored)."}),
                "uv_size": ("INT", {"default": 1024, "min": 256, "max": 4096, "step": 256, "tooltip": "Texture size (the official GNM UV map is 1024)."}),
                "mirror_fill": ("BOOLEAN", {"default": True, "tooltip": "Fill the side of the face the photo does not see with the mirrored visible side."}),
                "max_width": ("INT", {"default": 1024, "min": 0, "max": 3840, "step": 64, "tooltip": "Fit/bake resolution (0 = native). Higher keeps more skin detail."}),
                "cal_steps": ("INT", {"default": 300, "min": 50, "max": 1000, "step": 50, "tooltip": "Fitting steps for the photo."}),
                "keep_models_loaded": ("BOOLEAN", {"default": False, "tooltip": "Keep the GNM v4 models loaded between runs."}),
            },
        }

    def bake(self, reference_image, uv_size, mirror_fill, max_width, cal_steps, keep_models_loaded=False):
        progress = _Progress()
        ref_u8 = _tensor_to_uint8(reference_image[:1])
        H0, W0 = ref_u8.shape[1:3]
        W_s, H_s = _work_size(W0, H0, max_width)
        ref_work = _resize_frames(ref_u8, W_s, H_s)
        npz = _fit_clip(np.repeat(ref_work, 2, axis=0), 24.0, cal_steps, 50, False, "accurate", True, progress.sub(0.0, 0.7))
        verts = _pose_vertices(str(npz), "original", 0.8, 42, 1.0, "", keep_models_loaded, progress.sub(0.7, 0.8))
        d = np.load(npz)
        fx = float(d["intrinsics"][0, 0])
        tex = bake.bake(ref_work[0], verts[0], fx, _topology(True), uv_size, mirror_fill)
        tex["id"] = hashlib.blake2b(tex["uv"].tobytes()[::97] + f"{npz}".encode(), digest_size=8).hexdigest()
        progress(0.9)
        opts = mfm_render.RenderOptions()
        mo, ov = _render(verts[:1], str(npz), opts, ref_work[:1], None, texture=tex)
        preview = np.concatenate([ref_work[0], ov[0].numpy(), mo[0].numpy()], axis=1)
        progress(1.0)
        return (tex, _uint8_to_tensor(tex["uv"][None]), _uint8_to_tensor(preview[None]), {"npz_path": str(npz)})


def _render_mesh(topo: mfm_render.MeshTopology, verts: np.ndarray, focal: np.ndarray, W: int, H: int,
                 opts: mfm_render.RenderOptions, background: np.ndarray | None, texture: dict | None = None):
    """Render any mesh topology with a per-frame focal (frames sharing a focal are batched)."""
    mm = _comfy_mm()
    dev = mm.get_torch_device() if mm is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    r = mfm_render.GNMRenderer(topo, opts, dev, texture)
    T = len(verts)
    mo = torch.empty((T, H, W, 3), dtype=torch.uint8)
    ov = torch.empty((T, H, W, 3), dtype=torch.uint8) if background is not None else None
    keys = np.round(focal, 2)
    for f in np.unique(keys):
        idx = np.where(keys == f)[0]
        bg = torch.from_numpy(background[idx]) if background is not None else None
        m, o = r.render(torch.from_numpy(verts[idx]), float(f), W, H, bg)
        mo[idx] = m
        if ov is not None:
            ov[idx] = o
    return mo, ov


class MFM_BodyHeadMerge:
    """Full-body MHR mesh (SAM 3D Body) with the GNM v4 head (detailed expression) in place of its head."""

    CATEGORY = "MFM / FaceMotion"
    FUNCTION = "merge"
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("mesh_only", "mesh_overlay", "body_only")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mhr_pose_data": ("MHR_POSE_DATA", {"tooltip": "From Run SAM3D Body Prediction (optionally smoothed) on the same video."}),
                "mfm_params": ("MFM_PARAMS", {"tooltip": "From MFM GNM v4 Extract on the same video. The output uses its working size."}),
                "person_index": ("INT", {"default": 0, "min": 0, "max": 16, "tooltip": "Which SAM 3D Body detection is the person the GNM head belongs to."}),
                "mode": (["unified_3d", "overlay_2d"], {"default": "unified_3d", "tooltip": "unified_3d: the GNM head is moved into the body's camera space and both are rendered as one mesh (one depth buffer: hands in front of the face work, one shadow map). overlay_2d: head drawn over the body render."}),
                "identity_mode": (["original", "clean_prior"], {"default": "original", "tooltip": "Head shape: the fitted one, or a neutral prior N(0, prior_std)."}),
                "prior_std": ("FLOAT", {"default": 0.80, "min": 0.0, "max": 2.0, "step": 0.05}),
                "prior_seed": ("INT", {"default": 42, "min": 0, "max": 2147483647}),
                "expression_scale": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.5, "step": 0.05}),
                "keep_models_loaded": ("BOOLEAN", {"default": False, "tooltip": "GNM v4 only (landmarks, GMR, PyTorch fitter — or legacy JAX worker when backend='jax'). ON: keeps the models loaded between runs to skip reloading. OFF: unloads them after the run to free RAM/VRAM. The picker's SAM model is controlled by unload_model."}),
                "neck_from": (["mhr", "gnm"], {"default": "mhr", "tooltip": "mhr: the GNM head is cut along the jaw and the MHR neck meets it (cleanest seam). gnm: keeps the head cut from Mesh Options (the GNM neck stub)."}),
                "neck_cut": ("FLOAT", {"default": 1.60, "min": 1.40, "max": 1.70, "step": 0.01, "tooltip": "Height (rest-pose metres) above which the MHR head is removed. Lower = less MHR neck; raise it if a gap shows between the GNM head and the body."}),
            },
            "optional": {
                "images": ("IMAGE", {"tooltip": "Original frames for mesh_overlay (resized to the output size)."}),
                "render_options": ("MFM_RENDER_OPTS", {"tooltip": "Head look (MFM GNM v4 Mesh Options, texture included). The body uses the same color mode and shadows."}),
                "body_render_options": ("MFM_RENDER_OPTS", {"tooltip": "Optional separate look for the body (only color_mode, shadows and supersample apply)."}),
            },
        }

    def merge(self, mhr_pose_data, mfm_params, person_index, mode, identity_mode, prior_std, prior_seed, expression_scale,
              keep_models_loaded=False, neck_from="mhr", neck_cut=1.60, images=None, render_options=None,
              body_render_options=None):
        progress = _Progress()
        npz = mfm_params["npz_path"]
        d = np.load(npz)
        W, H = int(d["size"][0]), int(d["size"][1])
        head = _pose_vertices(npz, identity_mode, prior_std, prior_seed, expression_scale, "", keep_models_loaded,
                              progress.sub(0.0, 0.4))
        bverts, bfocal, valid = body.person_tracks(mhr_pose_data, int(person_index))
        T = min(len(head), len(bverts))
        if len(head) != len(bverts):
            log.warning("[MFM] Body+Head: %d GNM frames vs %d SAM 3D Body frames; using %d.", len(head), len(bverts), T)
        head, bverts, bfocal, valid = head[:T], bverts[:T], bfocal[:T], valid[:T]
        Hm, Wm = mhr_pose_data["image_size"]
        if abs(Wm / Hm - W / H) > 0.02:
            raise ValueError(f"MFM Body+Head: SAM 3D Body ran on {Wm}x{Hm} but the GNM fit is {W}x{H}; use the same video.")
        bfocal = bfocal * (W / float(Wm))

        frames = None
        if images is not None:
            frames = _tensor_to_uint8(images[:T], (W, H))
        ho = _opts(render_options)
        if neck_from == "mhr":
            ho = mfm_render.RenderOptions.from_dict({**(render_options or {}), "head_cut": "jaw"})
        # GNM-specific cuts do not apply to the MHR mesh
        bo = mfm_render.RenderOptions.from_dict({**(render_options or {}), **(body_render_options or {}),
                                                 "head_cut": "head_and_neck", "two_sided": True})
        topo = body.body_topology(mhr_pose_data, drop_head=True, neck_cut=float(neck_cut))
        tex = _texture(render_options)
        if mode == "unified_3d":
            canon = mhr_pose_data.get("canonical_colors") or {}
            hmask = np.asarray(canon.get("head_mask"), bool) if canon.get("head_mask") is not None else None
            if hmask is not None and hmask.any():
                return self._unified(head, float(d["intrinsics"][0, 0]), bverts, bfocal, hmask, topo, ho, bo, tex,
                                     frames, W, H, progress)
            log.warning("[MFM] Body+Head: pose data has no MHR head mask; falling back to overlay_2d.")
        body_mo, _ = _render_mesh(topo, bverts, bfocal, W, H, bo, None)
        body_mo[torch.from_numpy(~valid)] = 0
        progress(0.7)
        if frames is not None:
            _, body_ov = _render_mesh(topo, bverts, bfocal, W, H, bo, frames)
            body_ov[torch.from_numpy(~valid)] = torch.from_numpy(frames[~valid])
        _, mo = _render(head, npz, ho, body_mo.numpy(), progress.sub(0.7, 0.85), texture=tex)
        ov = mo
        if frames is not None:
            _, ov = _render(head, npz, ho, body_ov.numpy(), progress.sub(0.85, 1.0), texture=tex)
        progress(1.0)
        return (_uint8_to_tensor(mo), _uint8_to_tensor(ov), _uint8_to_tensor(body_mo))

    @staticmethod
    def _unified(head, fx_head, bverts, bfocal, hmask, body_topo, ho, bo, tex, frames, W, H, progress):
        head_topo = _topology(tex is not None)
        ids = head_topo.select_triangle_ids(ho)
        g = body.head_into_body_camera(head, fx_head, bverts, bfocal, hmask)
        utopo = body.unified_topology(body_topo, head_topo, ids)
        verts = np.concatenate([bverts, g], axis=1)
        uo = mfm_render.RenderOptions.from_dict({**dataclasses.asdict(ho), "head_cut": "head_and_neck", "two_sided": True})
        utex = None
        if tex is not None:
            vm = len(body_topo.template)
            skin = np.median(np.asarray(tex["vcol"], np.float32), axis=0)
            utex = {"uv": tex["uv"], "vcol": np.concatenate([np.tile(skin, (vm, 1)), tex["vcol"]]), "id": tex["id"] + "_u"}
        progress(0.5)
        mo, ov = _render_mesh(utopo, verts, bfocal, W, H, uo, frames, utex)
        progress(0.85)
        body_mo, _ = _render_mesh(body_topo, bverts, bfocal, W, H, bo, None)
        progress(1.0)
        return (_uint8_to_tensor(mo), _uint8_to_tensor(ov if ov is not None else mo), _uint8_to_tensor(body_mo))


def _fit_people(frames_work: np.ndarray, fps: float, max_people: int, cal_steps: int, temp_steps: int,
                fast_landmarks: bool, expression_freedom: float, temporal_smoothing: float,
                keep_models_loaded: bool, progress: _Progress | None, masks: np.ndarray | None = None,
                shot_cuts: bool = True, landmark_model: str = "edge_xxs",
                gmr_expression_init: bool = False, backend: str = "pytorch") -> list[Path]:
    """Multi-person track + fit, cached by content and settings. Returns person npz paths (person 1 first).

    masks: optional uint8 [P, T, H, W] at the work size, one per person (person k = mask k).
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    h = _hash_frames(frames_work)
    h.update(f"multi_v2_{fps:.3f}_{max_people}_{cal_steps}_{temp_steps}_{fast_landmarks}_"
             f"{expression_freedom:.3f}_{temporal_smoothing:.3f}_{shot_cuts}".encode())
    if landmark_model != "edge_xxs" or gmr_expression_init:
        h.update(f"_lm{landmark_model}_gmre{int(bool(gmr_expression_init))}".encode())
    if backend != "pytorch":
        h.update(f"_bk{backend}".encode())
    if masks is not None:
        h.update(hashlib.blake2b(np.ascontiguousarray(masks[:, :, ::4, ::4]).tobytes(), digest_size=16).digest())
    work_dir = CACHE_DIR / f"multi_{h.hexdigest()}"
    done = work_dir / "people.json"
    if done.exists():
        os.utime(work_dir)
    else:
        work_dir.mkdir(parents=True, exist_ok=True)
        hand = _handoff_dir(frames_work.nbytes + (masks.nbytes if masks is not None else 0))
        in_npy = hand / f"frames_{work_dir.name}.npy"
        mask_npy = hand / f"masks_{work_dir.name}.npy"
        np.save(in_npy, frames_work)
        if masks is not None:
            np.save(mask_npy, masks)
        try:
            _WORKER.run(["extract_multi", "--frames_npy", str(in_npy), "--out_dir", str(work_dir), "--fps", str(fps),
                         "--max_people", str(max_people), "--cal_steps", str(cal_steps), "--temp_steps", str(temp_steps),
                         *(["--fast_landmarks"] if fast_landmarks else []),
                         *(["--masks_npy", str(mask_npy)] if masks is not None else []),
                         *(["--shot_cuts"] if shot_cuts else []),
                         "--expr_freedom", str(expression_freedom), "--smoothing", str(temporal_smoothing),
                         "--landmark_model", str(landmark_model),
                         *(["--gmr_expression_init"] if gmr_expression_init else [])],
                        keep_models_loaded=keep_models_loaded, progress=progress, backend=backend)
        finally:
            in_npy.unlink(missing_ok=True)
            mask_npy.unlink(missing_ok=True)
        _trim_cache(keep=(work_dir,))
    return [work_dir / p["npz"] for p in json.loads(done.read_text())]


def _person_masks(masks: list, T: int, W_s: int, H_s: int) -> np.ndarray | None:
    """ComfyUI MASKs (one per person, [B, H, W] or [H, W]) as uint8 [P, T, H_s, W_s]; one frame = every frame."""
    masks = [m for m in masks if m is not None]
    if not masks:
        return None
    import cv2

    out = np.zeros((len(masks), T, H_s, W_s), np.uint8)
    for p, m in enumerate(masks):
        a = m.detach().float().cpu().numpy() if torch.is_tensor(m) else np.asarray(m, np.float32)
        if a.ndim == 2:
            a = a[None]
        if a.shape[0] not in (1, T):
            raise ValueError(f"person {p + 1}'s mask has {a.shape[0]} frames, the video has {T}.")
        for t in range(T):
            out[p, t] = cv2.resize((a[min(t, a.shape[0] - 1)] > 0.5).astype(np.uint8) * 255, (W_s, H_s),
                                   interpolation=cv2.INTER_NEAREST)
    return out


def _hide_absent(verts: np.ndarray, npz: str | Path) -> np.ndarray:
    """Frames where the person was not seen: every vertex on one point, so nothing is drawn."""
    d = np.load(npz)
    if "present" not in d.files:
        return verts
    present = d["present"].astype(bool)[: len(verts)]
    if present.all():
        return verts
    verts = verts.copy()
    gone = np.nonzero(~present)[0]
    verts[gone] = verts[gone].mean(axis=1, keepdims=True)
    return verts


class MFM_GNMExtractMultiPerson:
    """Track multiple people and render their head meshes together using Mesh Options."""

    CATEGORY = "MFM / FaceMotion"
    FUNCTION = "extract"
    RETURN_TYPES = ("IMAGE", "IMAGE", "MFM_PEOPLE", "INT")
    RETURN_NAMES = ("mesh_only", "mesh_overlay", "people", "people_count")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "Video frames with up to max_people visible faces."}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.001}),
                "max_people": ("INT", {"default": 2, "min": 1, "max": 4, "tooltip": "People are found in the FIRST frame and numbered left to right: person 1 = <Picture 1> / <Subject 1>, person 2 = <Picture 2> / <Subject 2>. Every person is drawn in the Mesh Options color_mode."}),
                "cal_steps": ("INT", {"default": 150, "min": 50, "max": 1000, "step": 50}),
                "temp_steps": ("INT", {"default": 200, "min": 50, "max": 1200, "step": 50}),
                "max_width": ("INT", {"default": 768, "min": 0, "max": 3840, "step": 64}),
                "fast_landmarks": ("BOOLEAN", {"default": True}),
                "keep_models_loaded": ("BOOLEAN", {"default": False, "tooltip": "GNM v4 only (landmarks, GMR, PyTorch fitter — or legacy JAX worker when backend='jax'). ON: keeps the models loaded between runs to skip reloading. OFF: unloads them after the run to free RAM/VRAM. The picker's SAM model is controlled by unload_model."}),
            },
            "optional": {
                "render_options": ("MFM_RENDER_OPTS", {"tooltip": "Connect Mesh Options to set the style for all heads. For Face Motion V3 512, use gnm_studio even with multiple people."}),
                "expression_freedom": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 100.0, "step": 0.5}),
                "temporal_smoothing": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 5.0, "step": 0.1}),
                "person_1_mask": ("MASK", {"tooltip": "Optional: where person 1 is on each frame (e.g. Super SAM Segment with person 1's picture as reference_image, then Super SAM Video Track). Picks whose face gets mesh 1, follows them through exits and cuts, and hides the mesh on frames where the mask is empty. With masks, the number of people = the number of masks."}),
                "person_2_mask": ("MASK", {"tooltip": "Optional: the same for person 2 (<Picture 2>)."}),
                "when_lost": (["hide", "estimate"], {"default": "hide", "tooltip": "Frames where a person is not seen (turned away, out of frame, another shot): hide = draw no mesh there; estimate = draw the pose the fit bridges from the frames around."}),
                "shot_cuts": ("BOOLEAN", {"default": True, "tooltip": "Find camera cuts and look for every person again after each one (a person may come back elsewhere in the frame)."}),
                "identity_mode": (["original", "clean_prior"], {"default": "original", "tooltip": "Head shape of the meshes. original: each person's fitted head. clean_prior: a random synthetic head (nose, jaw, lips, brows) with the same motion, kept at the fitted face's size and place so it still covers the face, so the generated face follows the reference pictures and not the shape of the people in the video (the Face Motion LoRA was trained with both)."}),
                "prior_std": ("FLOAT", {"default": 0.80, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "clean_prior: how far the head is from the average head (0 = average, 0.8 = natural variety)."}),
                "prior_seed": ("INT", {"default": 42, "min": 0, "max": 2147483647, "tooltip": "clean_prior: which random head. Person k uses prior_seed + k - 1."}),
                "mhr_pose_data": ("MHR_POSE_DATA", {"tooltip": "Optional: Run SAM3D Body Prediction on the same video. Each person then gets the full MHR body with the GNM head on it, all in one mesh (one depth buffer: hands in front of faces and people in front of each other are drawn right). Bodies are matched to heads on every frame by where their heads are."}),
                "body_neck_cut": ("FLOAT", {"default": 1.60, "min": 1.40, "max": 1.70, "step": 0.01, "tooltip": "With mhr_pose_data: height (rest-pose metres) above which the MHR head is removed. Raise it if a gap shows between the GNM head and the body."}),
                "body_mode": (["head_only", "gnm_body", "mhr_merge"], {"default": "head_only", "tooltip": "head_only: GNM Head only (unless mhr_pose_data is connected). gnm_body: 100% unified GNM v4 Body + Face fitted in PyTorch (auto-runs SAM 3D Body if mhr_pose_data is not connected; zero neck seam). mhr_merge: legacy MHR body + GNM head cut merge."}),
                "hands_mode": (["full", "auto", "relaxed_down"], {"default": "full", "tooltip": "GNM Body hand/arm handling. full (default): tracks both arms and hands with anatomical finger limits and 2-stage palm/finger alignment. auto: relaxes arms straight down when elbows/hands are off-screen or hugging the bottom border (prevents phantom hands in bust/podcast close-ups). relaxed_down: always keeps arms relaxed straight down at sides for clean head+shoulders+chest close-ups."}),
                "landmark_model": (["edge_xxs", "vit_large"], {"default": "edge_xxs", "tooltip": "GLR 729-landmark model. edge_xxs (~33 MB, default): fast. vit_large (~1.6 GB, auto-downloaded on first use): Google's high-accuracy model, much stronger on the 66 intraoral tongue landmarks, wide mouths, eyelids, and profiles."}),
                "gmr_expression_init": ("BOOLEAN", {"default": False, "tooltip": "OFF (default): fast 3-keyframe GMR identity warm start. ON: runs Google's GMR ViT-Large per frame to initialize all 383 expression dims (including the 32 tongue-out coefficients) and eye gaze before fitting — unlocks sticking tongue out and extreme mouth shapes past lip/teeth collision barriers (slower on CPU)."}),
                "backend": (["pytorch", "jax"], {"default": "pytorch", "tooltip": "pytorch (default): runs 100% natively in ComfyUI's PyTorch + ai-edge-litert (no separate venv). jax: legacy separate ~/.venvs/gnm_v4 subprocess worker."}),
            },
        }

    def extract(self, images, fps, max_people, cal_steps, temp_steps, max_width, fast_landmarks,
                keep_models_loaded=False, render_options=None, expression_freedom=1.0, temporal_smoothing=1.0,
                person_1_mask=None, person_2_mask=None, when_lost="hide", shot_cuts=True,
                identity_mode="original", prior_std=0.80, prior_seed=42, mhr_pose_data=None, body_neck_cut=1.60,
                body_mode="head_only", hands_mode="full", landmark_model="edge_xxs", gmr_expression_init=False,
                backend="pytorch",
                person_masks=None, person_colors=False, person_hues=False, frames_work=None,
                progress=None, body_fit_steps=80, sam3d_body_model=None, run_hand_refinement=True):
        """`person_masks` (Python callers, e.g. the Mesh Picker): up to 4 masks instead of person_1/2_mask.
        `person_colors`: each person in its own palette (blue, red, green, gold) instead of the color_mode.
        `person_hues`: tint silky_blue or flat_gray by person. Studio blue stays uniform."""
        progress = progress or _Progress()
        T, H, W = images.shape[:3]
        W_s, H_s = _work_size(W, H, max_width)
        if frames_work is None:
            frames_work = _tensor_to_uint8(images, (W_s, H_s))
        T_out = T
        if frames_work.shape[0] == 1:  # a single picture: the fit needs two frames
            frames_work, T = np.concatenate([frames_work, frames_work]), 2
            images = images[:1].expand(2, *images.shape[1:])
            person_masks = [m if m is None or m.ndim == 2 or m.shape[0] != 1 else m.expand(2, *m.shape[1:]) for m in (person_masks or [])] or None
        masks = _person_masks(list(person_masks) if person_masks else [person_1_mask, person_2_mask], T, W_s, H_s)
        paths = _fit_people(frames_work, fps, max_people if masks is None else len(masks), cal_steps, temp_steps,
                            fast_landmarks, float(expression_freedom), float(temporal_smoothing), True,
                            progress.sub(0.0, 0.70 if body_mode == "gnm_body" else 0.85), masks=masks, shot_cuts=bool(shot_cuts),
                            landmark_model=str(landmark_model), gmr_expression_init=bool(gmr_expression_init),
                            backend=str(backend))
        verts = [_pose_vertices(str(p), identity_mode, float(prior_std), int(prior_seed) + k, 1.0, "", True, None)
                 for k, p in enumerate(paths)]
        if when_lost == "hide":
            verts = [_hide_absent(v, p) for v, p in zip(verts, paths)]
        if not keep_models_loaded:
            _WORKER.stop()
        d = np.load(paths[0])
        fx = float(d["intrinsics"][0, 0])
        opts = _opts(render_options)
        if body_mode == "gnm_body":
            mo, ov = _draw_people_gnm_body(
                paths, verts, fx, W_s, H_s, frames_work, opts, person_colors, person_hues,
                mhr_pose_data=mhr_pose_data, masks=masks, identity_mode=identity_mode,
                prior_std=float(prior_std), prior_seed=int(prior_seed), fit_steps=int(body_fit_steps),
                sam3d_body_model=sam3d_body_model, run_hand_refinement=bool(run_hand_refinement),
                hands_mode=hands_mode, progress=progress.sub(0.70, 0.99),
            )
        elif mhr_pose_data is not None or body_mode == "mhr_merge":
            if mhr_pose_data is None:
                from . import gnm_body as _gnm_body
                mhr_pose_data = _gnm_body.run_sam3d_body(frames_work, masks=masks, model_file=sam3d_body_model,
                                                         run_hand_refinement=bool(run_hand_refinement))
            mo, ov = _draw_people_with_bodies(verts, fx, W_s, H_s, frames_work, opts, person_colors, person_hues,
                                              mhr_pose_data, float(body_neck_cut))
        else:
            mo, ov = _draw_people(verts, fx, W_s, H_s, frames_work, opts, person_colors, person_hues)
        progress(1.0)
        people = {"npz_paths": [str(p) for p in paths], "colors": [mfm_render.PERSON_PALETTES[k % 4]["name"] for k in range(len(paths))],
                  "present": [np.load(p)["present"].astype(bool).tolist() if "present" in np.load(p).files else None for p in paths]}
        if opts.color_mode == "gnm_studio" and not person_colors:
            people["colors"] = ["blue"] * len(paths)
            person_hues = False
        people.update(frame_count=T_out, person_colors=person_colors, person_hues=person_hues,
                      when_lost=when_lost, render_options=render_options,
                      identity_args=[(identity_mode, prior_std, prior_seed + i) for i in range(len(paths))])
        return (_uint8_to_tensor(mo[:T_out]), _uint8_to_tensor(ov[:T_out]), people, len(paths))


def _people_head_colors(topo1, n, opts, person_colors, person_hues):
    """(opts, per-person (V, 3) linear colors or None) exactly as _draw_people colors the heads."""
    if person_colors:
        # Person k in palette k under the soft key light: the look of the multi-person training guides.
        opts = dataclasses.replace(opts, color_mode="silky_blue")
        return opts, [mfm_render.person_vertex_colors(topo1, k) for k in range(n)]
    if opts.color_mode == "gnm_studio":
        return opts, None
    if person_hues:  # one hue per person for silky_blue and flat_gray
        return opts, [mfm_render.person_look_colors(topo1, k, opts) for k in range(n)]
    return opts, [topo1.vertex_colors(opts)] * n


def _draw_people_with_bodies(verts, fx, W_s, H_s, frames_work, opts, person_colors, person_hues, pose_data, neck_cut):
    """Every person as one mesh: the MHR body (SAM 3D Body) without its head + the GNM head cut at the jaw, in the
    body's camera. All people share one depth buffer and one focal per frame (person 1's)."""
    from . import body

    head_topo = _topology()
    n = len(verts)
    opts, cols = _people_head_colors(head_topo, n, opts, person_colors, person_hues)
    if cols is None:
        cols = [head_topo.vertex_colors(opts)] * n
    hmask = np.asarray(pose_data["canonical_colors"]["head_mask"], bool) if (pose_data.get("canonical_colors") or {}).get("head_mask") is not None else None
    tracks = body.match_bodies(pose_data, verts, fx, W_s, H_s)
    body_topo = body.body_topology(pose_data, drop_head=True, neck_cut=neck_cut)
    ids = head_topo.select_triangle_ids(dataclasses.replace(opts, head_cut="jaw"))
    utopo1 = body.unified_topology(body_topo, head_topo, ids)
    vm = len(body_topo.template)
    T = len(tracks[0][0])
    F = tracks[0][1].copy()
    blocks, vcol = [], []
    for j, (bv, bf, valid) in enumerate(tracks):
        head = body.head_into_body_camera(verts[j][:T], fx, bv, bf, hmask)
        both = np.concatenate([bv, head], axis=1)
        both[..., 2] *= (F / bf)[:, None]  # person j drawn with focal F: same projection
        gone = ~valid | (np.ptp(verts[j][:T], axis=1).max(axis=1) < 1e-6)
        both[gone] = both[gone].mean(axis=1, keepdims=True)
        blocks.append(both)
        if person_colors:
            skin = mfm_render.PERSON_PALETTES[j % len(mfm_render.PERSON_PALETTES)]["skin"]
        else:
            skin = np.median(cols[j][head_topo._group("skin")], axis=0)
        vcol.append(np.concatenate([np.tile(np.asarray(skin, np.float32), (vm, 1)), np.asarray(cols[j], np.float32)]))
    topo = mfm_render.repeat_topology(utopo1, n)
    uo = dataclasses.replace(opts, head_cut="head_and_neck", two_sided=True)
    mm = _comfy_mm()
    dev = mm.get_torch_device() if mm is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    r = mfm_render.GNMRenderer(topo, uo, dev, vertex_colors=np.concatenate(vcol))
    allv = np.concatenate(blocks, axis=1).astype(np.float32)
    mo = torch.empty((T, H_s, W_s, 3), dtype=torch.uint8)
    ov = torch.empty((T, H_s, W_s, 3), dtype=torch.uint8) if frames_work is not None else None
    keys = np.round(F, 2)
    for f in np.unique(keys):
        idx = np.where(keys == f)[0]
        bg = torch.from_numpy(frames_work[idx]) if frames_work is not None else None
        m, o = r.render(torch.from_numpy(allv[idx]), float(f), W_s, H_s, bg, vertices_per_head=len(utopo1.template))
        mo[idx] = m
        if ov is not None:
            ov[idx] = o
    return mo, (ov if ov is not None else mo)


def _draw_people(verts, fx, W_s, H_s, frames_work, opts, person_colors, person_hues):
    topo1 = _topology()
    mm = _comfy_mm()
    dev = mm.get_torch_device() if mm is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    topo = mfm_render.repeat_topology(topo1, len(verts))
    opts, cols = _people_head_colors(topo1, len(verts), opts, person_colors, person_hues)
    vcol = None if cols is None else np.concatenate(cols, axis=0)
    r = mfm_render.GNMRenderer(topo, opts, dev, vertex_colors=vcol)
    allv = torch.from_numpy(np.concatenate(verts, axis=1))
    mo, ov = r.render(allv, fx, W_s, H_s, torch.from_numpy(frames_work) if frames_work is not None else None, vertices_per_head=len(topo1.template))
    return mo, ov if ov is not None else mo


def _split_people(group):
    paths = group.get("npz_paths", [])
    if not 1 <= len(paths) <= 4:
        raise ValueError("Run Mesh Picker or Multi-Person Extract to fit one to four faces first.")
    shared = {k: group[k] for k in ("frame_count", "person_colors", "person_hues", "when_lost", "render_options")
              if k in group}
    parts = []
    for i, path in enumerate(paths):
        part = dict(shared, npz_path=path, slot=i)
        for key in ("present", "colors", "pose_keys", "identity_args"):
            if group.get(key) and i < len(group[key]):
                part[key] = group[key][i]
        parts.append(part)
    return parts


def _group(parts):
    first = parts[0]
    group = {k: first[k] for k in ("frame_count", "person_colors", "person_hues", "when_lost", "render_options")
             if k in first}
    group.update(npz_paths=[str(p["npz_path"]) for p in parts],
                 colors=[p.get("colors", mfm_render.PERSON_PALETTES[i]["name"]) for i, p in enumerate(parts)],
                 present=[p.get("present") for p in parts], pose_keys=[p.get("pose_keys", []) for p in parts],
                 identity_args=[p.get("identity_args", ("original", .8, 42+i)) for i, p in enumerate(parts)])
    return group


def _render_people(group, meshes, background, options):
    paths = group["npz_paths"]
    with np.load(paths[0]) as data:
        w, h = map(int, data["size"])
        fx = float(data["intrinsics"][0, 0])
    count = group.get("frame_count", len(meshes[0]))
    if group.get("when_lost", "hide") == "hide":
        meshes = [_hide_absent(v, p) for v, p in zip(meshes, paths)]
    opts = _opts(options)
    if (options or {}).get("color_mode") == "per_person":
        group.update(colors=[mfm_render.PERSON_PALETTES[i]["name"] for i in range(len(paths))],
                     person_colors=True, person_hues=False, render_options=options)
    elif opts.color_mode == "gnm_studio":
        group.update(colors=["blue"] * len(paths), person_colors=False, person_hues=False, render_options=options)
    mo, ov = _draw_people([v[:count] for v in meshes], fx, w, h,
                          None if background is None else background[:count], opts,
                          group.get("person_colors", True), group.get("person_hues", False))
    return _uint8_to_tensor(mo), _uint8_to_tensor(ov)


class MFM_SplitPeople:
    CATEGORY = "MFM / FaceMotion"
    FUNCTION = "split"
    RETURN_TYPES = ("MFM_PARAMS",) * 4
    RETURN_NAMES = ("person_1", "person_2", "person_3", "person_4")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"people": ("MFM_PEOPLE",)}}

    def split(self, people):
        parts = _split_people(people)
        return tuple(parts + [None] * (4 - len(parts)))


class MFM_MergePeople:
    CATEGORY = "MFM / FaceMotion"
    FUNCTION = "merge"
    RETURN_TYPES = ("IMAGE", "IMAGE", "MFM_PEOPLE", "INT")
    RETURN_NAMES = ("mesh_only", "mesh_overlay", "people", "people_count")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"person_1": ("MFM_PARAMS",), "person_2": ("MFM_PARAMS",)},
                "optional": {"person_3": ("MFM_PARAMS",), "person_4": ("MFM_PARAMS",),
                             "images": ("IMAGE",), "render_options": ("MFM_RENDER_OPTS",)}}

    def merge(self, person_1, person_2, person_3=None, person_4=None, images=None, render_options=None):
        if not person_1 or not person_2 or (person_4 and not person_3):
            raise ValueError("Connect at least two fitted faces in order.")
        parts = [p for p in (person_1, person_2, person_3, person_4) if p]
        group = _group(parts)
        meshes = []
        for i, part in enumerate(parts):
            path = str(part["npz_path"])
            with np.load(path) as data:
                signature = (tuple(data["size"]), len(data["expression_pca"]), float(data["fps"][0]),
                             part.get("frame_count", len(data["expression_pca"])))
                if not i:
                    expected, camera = signature, data["intrinsics"].copy()
                elif signature != expected or not np.allclose(data["intrinsics"], camera):
                    raise ValueError("Merge faces from the same clip, camera, frame size and frame rate.")
            verts = _pose_vertices(path, *group["identity_args"][i], 1., "", True, None)
            meshes.append(_apply_pose_keys(verts, group["pose_keys"][i]))
        if images is not None and len(images) != expected[-1]:
            raise ValueError("Connect the original video with the same frame count.")
        background = _tensor_to_uint8(images, expected[0]) if images is not None else None
        options = render_options if render_options is not None else group.get("render_options")
        mo, ov = _render_people(group, meshes, background, options)
        return mo, ov, group, len(parts)


class MFM_KeyFrames:
    """A few key frames of a video (where it changes most, spread over time) for a VLM, as single images."""

    CATEGORY = "MFM / FaceMotion"
    FUNCTION = "select"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("key_frames", "indices")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "count": ("INT", {"default": 3, "min": 1, "max": 32, "tooltip": "How many frames, evenly spread: 3 = first, middle, last."}),
                "method": (["uniform", "motion"], {"default": "uniform", "tooltip": "motion: frames where the picture changes most, one per time segment. uniform: evenly spaced."}),
                "max_side": ("INT", {"default": 448, "min": 64, "max": 2048, "step": 32, "tooltip": "Longest side of the returned frames."}),
            }
        }

    def select(self, images, count, method, max_side):
        T = images.shape[0]
        k = min(count, T)
        if k <= 2 or method == "uniform":
            idx = sorted({round(i * (T - 1) / max(1, k - 1)) for i in range(k)})
        else:
            small = torch.nn.functional.interpolate(images.movedim(-1, 1)[:, :3].float(), size=(36, 64), mode="area")
            diff = torch.zeros(T)
            diff[1:] = (small[1:] - small[:-1]).abs().mean(dim=(1, 2, 3))
            cum = torch.cumsum(diff, 0)
            idx = [0, T - 1]
            edges = torch.linspace(1, T - 2, k - 1)
            for a, b in zip(edges[:-1], edges[1:]):
                a, b = int(a), max(int(a) + 1, int(b))
                # the frame at the middle of the change inside this segment (peaks of motion are blurry)
                seg = cum[a:b]
                target = (seg[0] + seg[-1]) / 2
                idx.append(a + int(torch.argmin((seg - target).abs())))
            idx = sorted(set(idx))
        frames = images[idx][..., :3]
        H, W = frames.shape[1:3]
        sc = min(1.0, max_side / max(H, W))
        if sc < 1.0:
            frames = torch.nn.functional.interpolate(frames.movedim(-1, 1), size=(max(1, round(H * sc)), max(1, round(W * sc))),
                                                     mode="area").movedim(1, -1)
        return (frames, ",".join(str(i) for i in idx))


class MFM_MarkerCaption:
    CATEGORY = "MFM / FaceMotion"
    FUNCTION = "bind"
    RETURN_TYPES = ("STRING",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"caption": ("STRING", {"forceInput": True}), "people": ("MFM_PEOPLE",)},
                "optional": {"reference_count": ("INT", {"forceInput": True, "tooltip": "How many reference pictures there are (MFM Reference Pictures count). With 1, the caption keeps only <Subject 1> / <Picture 1>: a second subject the VLM saw in the guide is folded into <Subject 1>, and its definition is removed."})}}

    @staticmethod
    def one_subject(caption: str) -> str:
        """Only <Subject 1>: drop the <Subject 2> / <Picture 2> definition and fold <Subject 2> into <Subject 1>."""
        import re
        sections = re.split(r"(?i)(?=detailed_description:)", caption, maxsplit=1)
        head = sections[0]
        out = []
        for line in head.split("\n"):
            if re.search(r"<(?:Subject|Picture) 2>", line):
                parts = re.split(r"(?<=[.!?])\s+(?=<Subject \d>)", line)
                kept = [x for x in parts if not re.search(r"<(?:Subject|Picture) 2>", x)]
                line = " ".join(kept)
            out.append(line)
        sections[0] = "\n".join(out)
        if len(sections) > 1:
            body = sections[1].replace("<Subject 2>", "<Subject 1>").replace("(S2)", "(S1)")
            body = re.sub(r"<Subject 1> and <Subject 1>", "<Subject 1>", body)
            sections[1] = body
        return "".join(sections)

    def bind(self, caption, people, reference_count=None):
        import re
        if reference_count is not None and int(reference_count) == 1:
            caption = self.one_subject(caption)
        mode = people.get("identity_marker", "off")
        slots = people.get("marker_slots", ())
        mapping = {}
        for slot in slots:
            if mode == "numbering":
                mapping[slot] = f"the head mesh marked with the number {slot}"
            elif mode == "edge":
                color = "yellow" if slot == 1 else "red"
                mapping[slot] = f"the head mesh with the {color} outline"
        def replace(m):
            tag = m[1]
            target = mapping.get(int(m[2]))
            return tag + (", following " + target if target else "")
        # Restrict edits to subject definitions, preserving dialogue and shot text.
        sections = re.split(r"(?i)(?=detailed_description:)", caption, maxsplit=1)
        sections[0] = re.sub(r"(<Picture ([12])>)(?:, following the (?:(?:blue|red) head mesh|head mesh (?:marked with the number [12]|with the (?:yellow|red) outline)))?(?=\s*[.;]|\s*$)", replace, sections[0], flags=re.I|re.M)
        return ("".join(sections),)


class MFM_ReferenceBackground:
    """Replace the background of a reference photo while preserving its framing."""
    CATEGORY = "MFM / FaceMotion"
    FUNCTION = "apply"
    RETURN_TYPES = ("IMAGE",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "bg_model": ("BACKGROUND_REMOVAL", {"lazy": True}),
            "background": (["white", "black", "original"], {"tooltip": "Select original to skip segmentation. White and black preserve the framing and soft edges of the subject."}),
        }}

    def check_lazy_status(self, image, background, bg_model=None):
        return ["bg_model"] if background != "original" and bg_model is None else []

    def apply(self, image, background, bg_model=None):
        if background == "original":
            return (image,)
        rgb = image[..., :3]
        mask = bg_model.encode_image(rgb).to(rgb).unsqueeze(-1).clamp(0, 1)
        return (torch.lerp(torch.full_like(rgb, float(background == "white")), rgb, mask),)


class MFM_ReferencePictures:
    """One or two reference pictures -> one batch (letterboxed to a common size) for a VLM, plus the count."""

    CATEGORY = "MFM / FaceMotion"
    FUNCTION = "combine"
    RETURN_TYPES = ("IMAGE", "INT", "IMAGE")
    RETURN_NAMES = ("pictures", "count", "pictures_and_key_frames")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"picture_1": ("IMAGE", {"tooltip": "Reference for person 1. Match the first Picker selection or identify the subject by starting position in the prompt."})},
            "optional": {"picture_2": ("IMAGE", {"tooltip": "Reference for person 2. Match the second Picker selection. Leave empty for one person."}),
                         "key_frames": ("IMAGE", {"tooltip": "Optional key frames (MFM Key Frames) appended after the pictures in pictures_and_key_frames."})},
        }

    @staticmethod
    def _letterbox(pics):
        H = max(p.shape[1] for p in pics)
        W = max(p.shape[2] for p in pics)
        out = []
        for p in pics:
            h, w = p.shape[1], p.shape[2]
            canvas = torch.full((1, H, W, 3), 0.5, dtype=torch.float32)
            y, x = (H - h) // 2, (W - w) // 2
            canvas[:, y:y + h, x:x + w] = p[..., :3].float()
            out.append(canvas)
        return torch.cat(out, 0)

    def combine(self, picture_1, picture_2=None, key_frames=None):
        pics = [picture_1[:1]] + ([picture_2[:1]] if picture_2 is not None else [])
        both = pics + ([key_frames[i:i + 1] for i in range(key_frames.shape[0])] if key_frames is not None else [])
        return (self._letterbox(pics), len(pics), self._letterbox(both))


def _draw_people_gnm_body(paths, head_verts, fx, W_s, H_s, frames_work, opts, person_colors, person_hues,
                          mhr_pose_data=None, masks=None, identity_mode="original", prior_std=0.80, prior_seed=42,
                          fit_steps=80, expression_scale=1.0, sam3d_body_model=None, run_hand_refinement=True,
                          hands_mode="full", progress=None):
    """Fit and render 1..N people as 100% unified GNM v4 Body + Face meshes in PyTorch."""
    from . import gnm_body

    progress = progress or _Progress()
    if mhr_pose_data is None:
        mhr_pose_data = gnm_body.run_sam3d_body(
            frames_work, masks=masks, model_file=sam3d_body_model,
            run_hand_refinement=run_hand_refinement, progress=progress.sub(0.0, 0.45),
        )
    mm = _comfy_mm()
    dev = mm.get_torch_device() if mm is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    body_model = gnm_body.load_gnm_body(CACHE_DIR, device=dev)
    head_topo = _topology()
    tracks = gnm_body.match_mhr_tracks(mhr_pose_data, head_verts, fx, W_s, H_s)
    bverts_list, bfocal_list, bvalid_list = [], [], []
    n = len(paths)
    for k, (p, hv, tr) in enumerate(zip(paths, head_verts, tracks)):
        p_sub = progress.sub(0.45 + 0.50 * k / max(1, n), 0.45 + 0.50 * (k + 1) / max(1, n))
        bv, _ = gnm_body.fit_gnm_body(
            body_model, tr, W_s, H_s,
            head_npz_path=str(p), head_verts_cam=hv, head_topo=head_topo,
            fit_steps=fit_steps, identity_mode=identity_mode, prior_std=prior_std,
            prior_seed=int(prior_seed) + k, expression_scale=expression_scale,
            hands_mode=hands_mode, progress=p_sub,
        )
        bverts_list.append(bv)
        bfocal_list.append(tr["focal"])
        bvalid_list.append(tr["valid"])
    mo, ov = gnm_body.draw_people_gnm_body(
        body_model, bverts_list, bfocal_list, bvalid_list, W_s, H_s, frames_work,
        opts, person_colors=person_colors, person_hues=person_hues, device=dev,
    )
    progress(1.0)
    return mo, ov


class MFM_GNMBodyFaceExtract:
    """Extract a 100% unified GNM v4 Body + Face mesh video in native PyTorch (auto-runs SAM 3D Body if needed)."""

    CATEGORY = "MFM / FaceMotion"
    FUNCTION = "extract"
    RETURN_TYPES = ("IMAGE", "IMAGE", "MFM_PARAMS", "MFM_BODY_PARAMS", "FLOAT", "MESH")
    RETURN_NAMES = ("mesh_only", "mesh_overlay", "mfm_params", "body_params", "fps", "mesh")

    @classmethod
    def INPUT_TYPES(cls):
        from . import gnm_body

        color_modes = list(dict.fromkeys(["gnm_studio", "per_person", *mfm_render.COLOR_MODES]))
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "Driving video frames (e.g. from VHS Load Video)."}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.001}),
                "color_mode": (color_modes, {"default": "gnm_studio", "tooltip": "gnm_studio: uniform studio blue (Face Motion 512p look). per_person: pastel blue palette."}),
                "cal_steps": ("INT", {"default": 150, "min": 50, "max": 1000, "step": 50}),
                "temp_steps": ("INT", {"default": 200, "min": 50, "max": 1200, "step": 50}),
                "body_fit_steps": ("INT", {"default": 80, "min": 20, "max": 600, "step": 20, "tooltip": "PyTorch GPU fitting steps for GNM Body skeleton, joints and translation."}),
                "max_width": ("INT", {"default": 768, "min": 0, "max": 3840, "step": 64}),
                "fast_landmarks": ("BOOLEAN", {"default": True}),
                "keep_models_loaded": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "sam3d_body_model": (gnm_body.sam3d_body_choices(), {"tooltip": "Built-in ComfyUI SAM 3D Body checkpoint used when mhr_pose_data is not connected."}),
                "mhr_pose_data": ("MHR_POSE_DATA", {"tooltip": "Optional precomputed SAM 3D Body prediction on the same video (skips auto-running SAM 3D Body)."}),
                "render_options": ("MFM_RENDER_OPTS", {"tooltip": "Optional mesh look overrides (head_cut is always kept full-body)."}),
                "identity_mode": (["original", "clean_prior"], {"default": "original", "tooltip": "original: fitted skeleton with neutral surface shape. clean_prior: randomizes body/face/hand/teeth/eyes surface modes with N(0, prior_std)."}),
                "prior_std": ("FLOAT", {"default": 0.80, "min": 0.0, "max": 2.0, "step": 0.05}),
                "prior_seed": ("INT", {"default": 42, "min": 0, "max": 2147483647}),
                "expression_freedom": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 100.0, "step": 0.5}),
                "temporal_smoothing": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 5.0, "step": 0.1}),
                "expression_scale": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.5, "step": 0.05}),
                "run_hand_refinement": ("BOOLEAN", {"default": True, "tooltip": "Run SAM 3D Body hand refinement when auto-extracting body pose."}),
                "mesh_background": (["black", "white", "gray"], {"default": "black"}),
                "person_mask": ("MASK", {"tooltip": "Optional tracking mask for the subject (selects both face and body)."}),
                "hands_mode": (["full", "auto", "relaxed_down"], {"default": "full", "tooltip": "GNM Body hand/arm handling. full (default): tracks both arms and hands with anatomical finger limits and 2-stage palm/finger alignment. auto: relaxes arms straight down when elbows/hands are off-screen or hugging the bottom border (prevents phantom hands in bust/podcast close-ups). relaxed_down: always keeps arms relaxed straight down at sides for clean head+shoulders+chest close-ups."}),
                "landmark_model": (["edge_xxs", "vit_large"], {"default": "edge_xxs", "tooltip": "GLR 729-landmark model. edge_xxs (~33 MB, default): fast. vit_large (~1.6 GB, auto-downloaded on first use): Google's high-accuracy model, much stronger on the 66 intraoral tongue landmarks, wide mouths, eyelids, and profiles."}),
                "gmr_expression_init": ("BOOLEAN", {"default": False, "tooltip": "OFF (default): fast 3-keyframe GMR identity warm start. ON: runs Google's GMR ViT-Large per frame to initialize all 383 expression dims (including the 32 tongue-out coefficients) and eye gaze before fitting — unlocks sticking tongue out and extreme mouth shapes past lip/teeth collision barriers (slower on CPU)."}),
                "backend": (["pytorch", "jax"], {"default": "pytorch", "tooltip": "pytorch (default): runs 100% natively in ComfyUI's PyTorch + ai-edge-litert (no separate venv). jax: legacy separate ~/.venvs/gnm_v4 subprocess worker."}),
                "mesh_frames": ("STRING", {"default": "", "tooltip": "Mesh export: frames for the MESH output. '' = all frames, '-1' = last, or a list like '0,50,100'."}),
                "mesh_yup": ("BOOLEAN", {"default": True, "tooltip": "Mesh export: convert OpenCV camera space (+Y down, +Z forward) to glTF/Blender Y-up."}),
                "mesh_center": ("BOOLEAN", {"default": True, "tooltip": "Mesh export: center the mesh on frame 0 bounding box (root motion kept)."}),
            },
        }

    def extract(self, images, fps, color_mode="gnm_studio", cal_steps=150, temp_steps=200, body_fit_steps=80,
                max_width=768, fast_landmarks=True, keep_models_loaded=False, sam3d_body_model=None,
                mhr_pose_data=None, render_options=None, identity_mode="original", prior_std=0.80, prior_seed=42,
                expression_freedom=1.0, temporal_smoothing=1.0, expression_scale=1.0, run_hand_refinement=True,
                mesh_background="black", person_mask=None, hands_mode="full",
                landmark_model="edge_xxs", gmr_expression_init=False, backend="pytorch",
                mesh_frames="", mesh_yup=True, mesh_center=True):
        from . import gnm_body

        progress = _Progress()
        T_out, H, W = images.shape[:3]
        W_s, H_s = _work_size(W, H, max_width)
        frames_work = _tensor_to_uint8(images, (W_s, H_s))
        T = T_out
        if frames_work.shape[0] == 1:
            frames_work, T = np.concatenate([frames_work, frames_work]), 2
            if person_mask is not None and person_mask.ndim == 3 and person_mask.shape[0] == 1:
                person_mask = person_mask.expand(2, *person_mask.shape[1:])
        masks = _person_masks([person_mask], T, W_s, H_s) if person_mask is not None else None

        paths = _fit_people(
            frames_work, fps, 1, cal_steps, temp_steps, fast_landmarks,
            float(expression_freedom), float(temporal_smoothing), True,
            progress.sub(0.0, 0.55), masks=masks, shot_cuts=True,
            landmark_model=str(landmark_model), gmr_expression_init=bool(gmr_expression_init),
            backend=str(backend),
        )
        head_verts = _pose_vertices(str(paths[0]), identity_mode, float(prior_std), int(prior_seed),
                                    float(expression_scale), "", True, None)
        if not keep_models_loaded:
            _WORKER.stop()

        if mhr_pose_data is None:
            mhr_pose_data = gnm_body.run_sam3d_body(
                frames_work, masks=masks, model_file=sam3d_body_model,
                run_hand_refinement=bool(run_hand_refinement), progress=progress.sub(0.55, 0.78),
            )
        d = np.load(paths[0])
        fx = float(d["intrinsics"][0, 0])
        mm = _comfy_mm()
        dev = mm.get_torch_device() if mm is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        body_model = gnm_body.load_gnm_body(CACHE_DIR, device=dev)
        tracks = gnm_body.match_mhr_tracks(mhr_pose_data, [head_verts], fx, W_s, H_s)
        bverts, bparams = gnm_body.fit_gnm_body(
            body_model, tracks[0], W_s, H_s,
            head_npz_path=str(paths[0]), head_verts_cam=head_verts, head_topo=_topology(),
            fit_steps=int(body_fit_steps), identity_mode=identity_mode, prior_std=float(prior_std),
            prior_seed=int(prior_seed), expression_scale=float(expression_scale),
            hands_mode=hands_mode, progress=progress.sub(0.78, 0.96),
        )
        opts_dict = {**(render_options or {}), "color_mode": color_mode, "mesh_background": mesh_background}
        opts = _opts(opts_dict)
        mo, ov = gnm_body.draw_people_gnm_body(
            body_model, [bverts], [tracks[0]["focal"]], [tracks[0]["valid"]],
            W_s, H_s, frames_work, opts, person_colors=(color_mode == "per_person"),
            person_hues=False, device=dev,
        )
        out_npz = Path(paths[0]).with_name("gnm_body_params.npz")
        np.savez_compressed(out_npz, **{k: v for k, v in bparams.items() if isinstance(v, np.ndarray)})
        mfm_params = {"npz_path": str(paths[0]), "frame_count": T_out, "size": (W_s, H_s), "fps": float(fps)}
        body_params = {
            "npz_path": str(out_npz),
            "frame_count": T_out,
            "size": (W_s, H_s),
            "fps": float(fps),
            "mean_core_joint_error_cm": float(bparams["mean_core_joint_error_cm"]),
        }
        progress(1.0)
        # MFM_MESH_EXPORT_PATCH_V1: native ComfyUI MESH (unified GNM v4 Body + Face, camera space -> Y-up)
        _mesh_out = None
        try:
            _bT = int(T_out)
            _bv = np.asarray(bverts[:min(_bT, len(bverts))], dtype=np.float32).copy()
            _F_ref = float(max(W_s, H_s))
            _fp = np.asarray(tracks[0]["focal"], dtype=np.float32)[:len(_bv)]
            _fp = np.where(_fp > 1.0, _fp, _F_ref)
            _bv[..., 2] *= (_F_ref / _fp)[:, None]
            _mesh_out = _mfm_mesh_to_comfy(
                _bv, body_model.mesh_topology().triangles,
                _mfm_mesh_frames(len(_bv), mesh_frames),
                yup=bool(mesh_yup), center=bool(mesh_center),
                valid=np.asarray(tracks[0]["valid"], dtype=bool)[:len(_bv)],
            )
        except Exception as _e:
            print(f"[MFM] mesh export skipped: {_e}")
        return (_uint8_to_tensor(mo[:T_out]), _uint8_to_tensor(ov[:T_out]), mfm_params, body_params, float(fps), _mesh_out)


# --- MFM_MESH_EXPORT_PATCH_V1: native ComfyUI MESH output (head + body/face) ---
def _mfm_mesh_frames(num_frames, spec=""):
    """Frame indices for the MESH output. '' = all frames; '-1' = last; '0,50,100' = explicit list."""
    spec = str(spec or "").strip()
    if not spec:
        return list(range(int(num_frames)))
    out = []
    for tok in spec.replace(";", ",").split(","):
        tok = tok.strip()
        if not tok:
            continue
        i = int(tok)
        if i < 0:
            i += int(num_frames)
        if 0 <= i < int(num_frames) and i not in out:
            out.append(i)
    return out or list(range(int(num_frames)))


def _mfm_mesh_to_comfy(verts, triangles, frame_ids, yup=True, center=True, valid=None):
    """Posed vertices (T, N, 3) in OpenCV camera space -> comfy_api MESH (B, N, 3)."""
    try:
        from comfy_api.latest._util import geometry_types as _cg
    except Exception as _e:  # ComfyUI too old for native 3D types
        print(f"[MFM] mesh export: comfy_api geometry_types unavailable ({_e})")
        return None
    v = np.asarray(verts, dtype=np.float32)
    tris = np.asarray(triangles, dtype=np.int64)
    if v.ndim != 3 or tris.ndim != 2:
        return None
    if tris.shape[1] != 3:
        tris = tris[:, :3]
    ids = [int(i) for i in frame_ids if 0 <= int(i) < v.shape[0]]
    if not ids:
        return None
    v = v[ids].copy()
    if yup:  # 180 deg around X: OpenCV (+Y down, +Z fwd) -> glTF/Blender Y-up, winding kept
        v[..., 1] *= -1.0
        v[..., 2] *= -1.0
    if center:
        lo = v[0].min(axis=0)
        hi = v[0].max(axis=0)
        v -= (0.5 * (lo + hi)).astype(np.float32)
    if valid is not None:
        val = np.asarray(valid, dtype=bool)
        for k, i in enumerate(ids):
            if i < val.shape[0] and not bool(val[i]):
                v[k] = 0.0
    vt = torch.from_numpy(np.ascontiguousarray(v)).float()
    ft = torch.from_numpy(np.ascontiguousarray(tris)).long().unsqueeze(0).expand(v.shape[0], -1, -1)
    try:
        return _cg.MESH(vertices=vt, faces=ft)
    except Exception as _e:
        print(f"[MFM] mesh export: MESH() failed ({_e})")
        return None



NODE_CLASS_MAPPINGS = {
    "MFM_DialogueGuard": MFM_DialogueGuard,
    "MFM_SplitPeople": MFM_SplitPeople,
    "MFM_MergePeople": MFM_MergePeople,
    "MFM_GNMExtractVideo": MFM_GNMExtractVideo,
    "MFM_GNMBodyFaceExtract": MFM_GNMBodyFaceExtract,
    "MFM_GNMIdentitySwap": MFM_GNMIdentitySwap,
    "MFM_GNMLandmarks2D": MFM_GNMLandmarks2D,
    "MFM_GNMMeshOptions": MFM_GNMMeshOptions,
    "MFM_GNMRetargetToImage": MFM_GNMRetargetToImage,
    "MFM_H3FaceMotionPrompt": MFM_H3FaceMotionPrompt,
    "MFM_HeadCutoutOverlay": MFM_HeadCutoutOverlay,
    "MFM_GNMBakeTexture": MFM_GNMBakeTexture,
    "MFM_BodyHeadMerge": MFM_BodyHeadMerge,
    "MFM_GNMExtractMultiPerson": MFM_GNMExtractMultiPerson,
    "MFM_MarkerCaption": MFM_MarkerCaption,
    "MFM_ReferenceBackground": MFM_ReferenceBackground,
    "MFM_ReferencePictures": MFM_ReferencePictures,
    "MFM_KeyFrames": MFM_KeyFrames,
    "MFM_GNMFaceEditor": MFM_GNMFaceEditor,
    "MFM_FaceTools": MFM_FaceTools,
    "MFM_VLMAgent": MFM_VLMAgent,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MFM_DialogueGuard": "MFM H3 Dialogue Guard",
    "MFM_SplitPeople": "MFM Split People",
    "MFM_MergePeople": "MFM Merge People",
    "MFM_GNMExtractVideo": "MFM GNM v4 Extract (Video → Mesh + Params)",
    "MFM_GNMBodyFaceExtract": "MFM GNM v4 Body + Face Extract (100% GNM)",
    "MFM_GNMIdentitySwap": "MFM GNM v4 Identity Swap / Re-Render",
    "MFM_GNMLandmarks2D": "MFM GNM v4 Wireframe Landmarks 2D",
    "MFM_GNMMeshOptions": "MFM GNM v4 Mesh Options",
    "MFM_GNMRetargetToImage": "MFM GNM v4 Retarget Motion to Image (FFP guide)",
    "MFM_H3FaceMotionPrompt": "MFM H3 FaceMotion Prompt Builder",
    "MFM_HeadCutoutOverlay": "MFM Head Cutout + Mesh Overlay (head swap guide)",
    "MFM_GNMBakeTexture": "MFM GNM v4 Bake Face Texture (textured mesh)",
    "MFM_BodyHeadMerge": "MFM Body (SAM 3D Body / MHR) + GNM Head",
    "MFM_GNMExtractMultiPerson": "MFM GNM v4 Extract Multi-Person (head meshes)",
    "MFM_MarkerCaption": "MFM Mesh Marker Caption",
    "MFM_ReferenceBackground": "MFM Reference Background",
    "MFM_ReferencePictures": "MFM Reference Pictures (1-2, for the VLM)",
    "MFM_KeyFrames": "MFM Key Frames (for the VLM)",
    "MFM_GNMFaceEditor": "MFM Face Editor (3D, every GNM parameter)",
    "MFM_FaceTools": "MFM Face Tools (for the VLM agent)",
    "MFM_VLMAgent": "MFM VLM Agent (auto-refine the mesh)",
}
