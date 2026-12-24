"""Pure Python + ai-edge-litert predictors for Google GNM v4.

Replaces the `google-gnm` / `jax` predictor stack so ComfyUI-MFM runs directly
inside ComfyUI's own Python environment using lightweight CPU/XNNPACK LiteRT
inference, NumPy, OpenCV, and SciPy.

Covers:
- Automatic model downloading & caching (reusing existing `gnm_cache/` files)
- Rectangle / BoundingBox / ROI framing, prescaling, and OpenCV warpAffine
- LiteRT CompiledModel runner with dynamic batch resizing & buffer caching
- LandmarkModel (`edge_xxs`, `vit_large`) & GMRModel (`vit_large`)
- IterativeDetector & LandmarkTracker (forward/backward sigma spike filter)
- Multi-instance thread-pool ParallelLandmarkModel & ParallelTracker
- Landmark precision weights, out-of-frame zeroing, and normalization
- Dense 729-landmark wireframe renderer matching `google-gnm` visualization
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import concurrent.futures as futures
import dataclasses
import functools
import json
import logging
import math
import os
from pathlib import Path
import threading
import time
from typing import Any
import urllib.request

import cv2
import numpy as np
from scipy.spatial import transform as scipy_transform

log = logging.getLogger("ComfyUI-MFM")

_OPENCV_MAX_SIZE = int(np.iinfo(np.short).max)
_PRESCALE_FACTOR = 2.0
_SIGMA_FLOOR = 1e-3
_MIN_LANDMARKS_FOR_BOX = 2
_MIN_BOX_SIZE = 1.0
_MAXIMUM_UPSCALE_FACTOR = 8

# Official Google Hugging Face CDN artifacts (exact match to google-gnm catalog)
_MODEL_FILES: dict[str, tuple[str, tuple[tuple[str, str], ...]]] = {
    "gnm_head": (
        "v4_0",
        (("gnm_head.npz", "https://huggingface.co/google/gnm-v4/resolve/main/v4_0/gnm_head.npz"),),
    ),
    "landmarks_edge_xxs": (
        "prediction/v4_0/landmarks/head/edge_xxs",
        (
            (
                "metadata.json",
                "https://huggingface.co/google/glr-v4/resolve/main/v4_0/tflite/glr_head_small/metadata.json",
            ),
            (
                "model.tflite",
                "https://huggingface.co/google/glr-v4/resolve/main/v4_0/tflite/glr_head_small/model.tflite",
            ),
        ),
    ),
    "landmarks_vit_large": (
        "prediction/v4_0/landmarks/head/vit_large",
        (
            (
                "metadata.json",
                "https://huggingface.co/google/glr-v4/resolve/main/v4_0/tflite/glr_head_large/metadata.json",
            ),
            (
                "model.tflite",
                "https://huggingface.co/google/glr-v4/resolve/main/v4_0/tflite/glr_head_large/model.tflite",
            ),
        ),
    ),
    "gmr_vit_large": (
        "prediction/v4_0/gmr/head/vit_large",
        (
            (
                "metadata.json",
                "https://huggingface.co/google/gmr-v4/resolve/main/v4_0/tflite/gmr_head/metadata.json",
            ),
            (
                "model.tflite",
                "https://huggingface.co/google/gmr-v4/resolve/main/v4_0/tflite/gmr_head/model.tflite",
            ),
        ),
    ),
}

_DOWNLOAD_LOCK = threading.Lock()


# --------------------------------------------------------------------------
# Model download & cache resolution
# --------------------------------------------------------------------------

def get_gnm_cache_dir(cache_root: str | Path | None = None) -> Path:
    env_cache = os.environ.get("GNM_CACHE_DIR", "").strip()
    if env_cache:
        return Path(env_cache)
    if cache_root is not None:
        return Path(cache_root) / "gnm_cache"
    return Path(__file__).resolve().parent / "models" / "gnm_cache"


def _download_file(url: str, destination: Path, timeout: int = 300) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(f"{destination.suffix}.tmp.{os.getpid()}")
    msg = f"[MFM] Downloading a GNM v4 model (first use, once): {url} -> {destination}"
    print(msg, flush=True)
    log.info(msg)
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "comfyui-mfm-python"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out_f:
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, destination)
    mb = destination.stat().st_size / 2**20
    done_msg = f"[MFM] Downloaded {destination.name} ({mb:.0f} MB) in {time.time() - t0:.0f}s"
    print(done_msg, flush=True)
    log.info(done_msg)
    return destination


def _ensure_bundle(key: str, cache_root: str | Path | None = None) -> Path:
    subdir, files = _MODEL_FILES[key]
    target_dir = get_gnm_cache_dir(cache_root) / subdir
    with _DOWNLOAD_LOCK:
        for fname, url in files:
            dest = target_dir / fname
            if not dest.exists():
                _download_file(url, dest)
    return target_dir


def ensure_gnm_head(cache_root: str | Path | None = None) -> Path:
    return _ensure_bundle("gnm_head", cache_root) / "gnm_head.npz"


def ensure_landmark_model(preset: str = "edge_xxs", cache_root: str | Path | None = None) -> Path:
    if preset == "vit_large":
        return _ensure_bundle("landmarks_vit_large", cache_root)
    if preset == "edge_xxs":
        return _ensure_bundle("landmarks_edge_xxs", cache_root)
    raise ValueError(f"Unsupported landmark model preset: {preset!r}")


def ensure_gmr_model(cache_root: str | Path | None = None) -> Path:
    return _ensure_bundle("gmr_vit_large", cache_root)


def load_landmark_metadata(preset: str = "edge_xxs", cache_root: str | Path | None = None) -> dict[str, Any]:
    path = ensure_landmark_model(preset, cache_root) / "metadata.json"
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# Geometry: Rectangle, BoundingBox, ROI, Pinhole intrinsics crop
# --------------------------------------------------------------------------

def _padding_mode_to_border_mode(padding_mode: str) -> int:
    match (padding_mode or "").strip().lower():
        case "" | "replicate":
            return cv2.BORDER_REPLICATE
        case "constant":
            return cv2.BORDER_CONSTANT
        case "reflect":
            return cv2.BORDER_REFLECT
        case _:
            raise ValueError(f"Unsupported padding mode: {padding_mode!r}")


@dataclasses.dataclass(frozen=True, kw_only=True)
class Rectangle:
    top_left: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(2, dtype=np.float32))
    size: np.ndarray = dataclasses.field(default_factory=lambda: np.ones(2, dtype=np.float32))

    def __post_init__(self) -> None:
        tl = np.asarray(self.top_left, dtype=np.float32)
        sz = np.asarray(self.size, dtype=np.float32)
        if tl.shape != (2,) or sz.shape != (2,):
            raise ValueError("Expecting top_left and size to be 2D.")
        object.__setattr__(self, "top_left", tl)
        object.__setattr__(self, "size", sz)

    @property
    def top(self) -> float:
        return float(self.top_left[1])

    @property
    def left(self) -> float:
        return float(self.top_left[0])

    @property
    def bottom(self) -> float:
        return self.top + self.height

    @property
    def right(self) -> float:
        return self.left + self.width

    @property
    def width(self) -> float:
        return float(self.size[0])

    @property
    def height(self) -> float:
        return float(self.size[1])

    @property
    def center(self) -> np.ndarray:
        return self.top_left + self.size / 2.0

    @property
    def bottom_right(self) -> np.ndarray:
        return self.top_left + self.size

    @property
    def xyxy(self) -> np.ndarray:
        return np.concatenate([self.top_left, self.bottom_right], axis=0).astype(np.float32)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def is_empty(self) -> bool:
        return self.width <= 0 or self.height <= 0

    def intersection(self, other: "Rectangle") -> "Rectangle":
        tl = np.maximum(self.top_left, other.top_left)
        br = np.minimum(self.bottom_right, other.bottom_right)
        return Rectangle(top_left=tl, size=np.maximum(br - tl, 0.0))

    def clip_to_image(self, image_width: float, image_height: float) -> "Rectangle":
        tl = np.maximum(self.top_left, 0.0)
        br = np.minimum(self.bottom_right, np.array([float(image_width), float(image_height)], dtype=np.float32))
        return Rectangle(top_left=tl, size=np.maximum(br - tl, 0.0))

    def iou(self, other: "Rectangle") -> float:
        if self.is_empty or other.is_empty:
            return 0.0
        inter = self.intersection(other).area
        union = self.area + other.area - inter
        return 0.0 if union <= 0.0 else float(inter / union)

    def expand(self, factor: float) -> "Rectangle":
        new_size = self.size * (1.0 + factor)
        return Rectangle(top_left=self.center - new_size / 2.0, size=new_size)

    def set_aspect_ratio(self, aspect_ratio: float) -> "Rectangle":
        new_h1 = self.width * (1.0 / aspect_ratio)
        area1 = self.width * new_h1
        new_w2 = self.height * aspect_ratio
        area2 = new_w2 * self.height
        new_w = self.width if area2 < area1 else new_w2
        new_h = new_h1 if area2 < area1 else self.height
        new_size = np.array([new_w, new_h], dtype=np.float32)
        return Rectangle(top_left=self.center - new_size / 2.0, size=new_size)

    def get_affine_transform_to(self, other: "Rectangle") -> np.ndarray:
        scale = other.size / self.size
        delta = -self.top_left * scale + other.top_left
        return np.hstack([np.diag(scale), delta[:, np.newaxis]])

    def contains(self, points: np.ndarray) -> np.ndarray:
        return np.all(points >= self.top_left, axis=-1) & np.all(points <= self.bottom_right, axis=-1)

    @classmethod
    def from_points(cls, points: np.ndarray) -> "Rectangle":
        if not (points.ndim == 2 and points.shape[-1] == 2):
            raise ValueError("points must be shaped (N, 2).")
        return cls(top_left=np.min(points, axis=0), size=np.ptp(points, axis=0))

    @classmethod
    def from_image(cls, image: np.ndarray) -> "Rectangle":
        h, w = image.shape[:2]
        return cls(top_left=np.zeros(2, dtype=np.float32), size=(w, h))


@dataclasses.dataclass(frozen=True, kw_only=True)
class BoundingBox(Rectangle):
    confidence: float = 1.0

    @classmethod
    def from_points(cls, points: np.ndarray, confidence: float = 1.0) -> "BoundingBox":  # type: ignore[override]
        if not (points.ndim == 2 and points.shape[-1] == 2):
            raise ValueError("points must be shaped (N, 2).")
        return cls(top_left=np.min(points, axis=0), size=np.ptp(points, axis=0), confidence=float(confidence))


@dataclasses.dataclass(frozen=True, kw_only=True)
class ROI:
    source_rectangle: Rectangle
    destination_rectangle: Rectangle

    @property
    def destination_size(self) -> tuple[int, int]:
        return (int(self.destination_rectangle.width), int(self.destination_rectangle.height))

    def validate(self) -> None:
        if (
            not np.all(np.isfinite(self.source_rectangle.top_left))
            or not np.all(np.isfinite(self.source_rectangle.size))
            or self.source_rectangle.is_empty
        ):
            raise ValueError(f"ROI has an invalid or empty source rectangle: {self.source_rectangle}.")
        if (
            not np.all(np.isfinite(self.destination_rectangle.top_left))
            or not np.all(np.isfinite(self.destination_rectangle.size))
            or self.destination_rectangle.is_empty
        ):
            raise ValueError(f"ROI has an invalid or empty destination rectangle: {self.destination_rectangle}.")
        dw, dh = self.destination_size
        if dw < 1 or dh < 1:
            raise ValueError(f"ROI destination size must be at least 1x1 pixels, got {self.destination_rectangle.size}.")

    @property
    def source_to_roi_transform(self) -> np.ndarray:
        return self.source_rectangle.get_affine_transform_to(self.destination_rectangle)

    @property
    def roi_to_source_transform(self) -> np.ndarray:
        return self.destination_rectangle.get_affine_transform_to(self.source_rectangle)

    @property
    def roi_scale(self) -> float:
        return float(np.mean(self.destination_rectangle.size / self.source_rectangle.size))

    @property
    def is_source_empty(self) -> bool:
        return self.source_rectangle.is_empty

    @property
    def exceeds_opencv_max_size(self) -> bool:
        dw, dh = self.destination_rectangle.size
        return dh >= _OPENCV_MAX_SIZE or dw >= _OPENCV_MAX_SIZE

    def _prescaled_height_width(self, hw: tuple[int, int]) -> tuple[int, int] | None:
        scale = self.roi_scale * _PRESCALE_FACTOR
        if scale < 1.0:
            h, w = hw
            return (int(round(scale * h)), int(round(scale * w)))
        return None

    def will_prescale_to_empty(self, hw: tuple[int, int]) -> bool:
        prescaled = self._prescaled_height_width(hw)
        if prescaled is None:
            return False
        sh, sw = prescaled
        return sh <= 0 or sw <= 0

    def will_trigger_opencv_error(self, hw: tuple[int, int]) -> bool:
        if self.exceeds_opencv_max_size:
            return True
        prescaled = self._prescaled_height_width(hw)
        if prescaled is not None:
            sh, sw = prescaled
            return sh <= 0 or sw <= 0 or sh >= _OPENCV_MAX_SIZE or sw >= _OPENCV_MAX_SIZE
        h, w = hw
        return h >= _OPENCV_MAX_SIZE or w >= _OPENCV_MAX_SIZE

    def extract_image(self, source_image: np.ndarray, border_mode: int = cv2.BORDER_REPLICATE) -> np.ndarray:
        if self.will_trigger_opencv_error(source_image.shape[:2]):
            h, w = source_image.shape[:2]
            raise ValueError(
                f"Image or ROI size too large for OpenCV warpAffine: image=({h}, {w}), "
                f"dest={self.destination_rectangle.size}, max={_OPENCV_MAX_SIZE}."
            )
        transform = self.source_to_roi_transform
        scale = self.roi_scale * _PRESCALE_FACTOR
        if scale < 1.0:
            src = cv2.resize(source_image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            transform = transform @ np.diag([1.0 / scale, 1.0 / scale, 1.0])
        else:
            src = source_image
        return cv2.warpAffine(
            src,
            transform,
            self.destination_size,
            flags=cv2.INTER_LINEAR,
            borderMode=border_mode,
        )

    @classmethod
    def from_box(cls, box: Rectangle, roi_size: tuple[int, int], expansion_factor: float = 0.0) -> "ROI":
        rw, rh = roi_size
        src = box.set_aspect_ratio(rw / rh).expand(expansion_factor)
        return cls(source_rectangle=src, destination_rectangle=Rectangle(size=(rw, rh)))

    @classmethod
    def from_points(
        cls,
        points: np.ndarray,
        roi_size: tuple[int, int],
        expansion_factor: float = 0.0,
        *,
        image_size: tuple[int, int] | None = None,
        weights: np.ndarray | None = None,
        mask: np.ndarray | None = None,
        clip_to_image: bool | None = None,
    ) -> "ROI":
        if clip_to_image is None:
            clip_to_image = image_size is not None
        if clip_to_image and image_size is None:
            raise ValueError("image_size must be provided when clip_to_image is True.")
        pts = np.asarray(points, dtype=np.float32)
        valid = np.all(np.isfinite(pts), axis=-1)
        if weights is not None:
            w = np.asarray(weights, dtype=np.float32)
            valid = valid & np.isfinite(w) & (w > 0.0)
        if mask is not None:
            valid = valid & np.asarray(mask, dtype=bool)
        if not np.any(valid):
            raise ValueError("At least one finite valid point is required to compute an ROI.")
        pts = pts[valid]
        if clip_to_image:
            assert image_size is not None
            iw, ih = image_size
            pts = np.clip(pts, (0.0, 0.0), (float(iw), float(ih)))
        box = Rectangle.from_points(pts)
        if box.is_empty:
            raise ValueError(f"Valid points produce a degenerate zero-area bounding box: {tuple(box.size)}.")
        return cls.from_box(box, roi_size, expansion_factor)

    @classmethod
    def from_image(cls, image: np.ndarray, roi_size: tuple[int, int], expansion_factor: float = 0.0) -> "ROI":
        return cls.from_box(Rectangle.from_image(image), roi_size, expansion_factor)


def crop_intrinsics(camera_to_image: np.ndarray, rois: Sequence[ROI]) -> np.ndarray:
    k = np.asarray(camera_to_image, dtype=np.float32)
    if k.shape[0] != len(rois):
        raise ValueError(f"Expected {k.shape[0]} rois, got {len(rois)}.")
    s2r = np.stack([np.vstack([roi.source_to_roi_transform, [0.0, 0.0, 1.0]]) for roi in rois], axis=0)
    return np.asarray(s2r @ k, dtype=np.float32)


# --------------------------------------------------------------------------
# LiteRT Runner (exact parity with google-gnm TFLiteBackend)
# --------------------------------------------------------------------------

def _extract_signature_shapes(model_bytes: bytes) -> dict[str, tuple[dict[str, tuple[int | None, ...]], dict[str, tuple[int | None, ...]]]]:
    from ai_edge_litert.tools import flatbuffer_utils

    if len(model_bytes) < 8:
        return {}
    model = flatbuffer_utils.Model.GetRootAs(model_bytes, 0)
    num_subgraphs = model.SubgraphsLength()
    result: dict[str, tuple[dict[str, tuple[int | None, ...]], dict[str, tuple[int | None, ...]]]] = {}

    def _dec(raw: bytes | str | None) -> str:
        if raw is None:
            return ""
        return raw.decode("utf-8") if isinstance(raw, bytes) else raw

    def _shape(tensor: Any) -> tuple[int | None, ...]:
        if tensor.ShapeSignatureLength() > 0:
            dims = [tensor.ShapeSignature(i) for i in range(tensor.ShapeSignatureLength())]
        else:
            dims = [tensor.Shape(i) for i in range(tensor.ShapeLength())]
        return tuple(None if int(d) == -1 else int(d) for d in dims)

    for sig_idx in range(model.SignatureDefsLength()):
        sig_def = model.SignatureDefs(sig_idx)
        if sig_def is None:
            continue
        sub_idx = sig_def.SubgraphIndex()
        if not (0 <= sub_idx < num_subgraphs):
            continue
        sub = model.Subgraphs(sub_idx)
        if sub is None:
            continue
        n_tensors = sub.TensorsLength()

        def _read_io(length: int, getter: Any, s: Any = sub, tc: int = n_tensors) -> dict[str, tuple[int | None, ...]]:
            shapes: dict[str, tuple[int | None, ...]] = {}
            for i in range(length):
                tmap = getter(i)
                if tmap is None:
                    continue
                tidx = tmap.TensorIndex()
                if not (0 <= tidx < tc):
                    continue
                tensor = s.Tensors(tidx)
                if tensor is None:
                    continue
                shapes[_dec(tmap.Name())] = _shape(tensor)
            return shapes

        result[_dec(sig_def.SignatureKey())] = (
            _read_io(sig_def.InputsLength(), sig_def.Inputs),
            _read_io(sig_def.OutputsLength(), sig_def.Outputs),
        )
    return result


class TFLiteRunner:
    """Thread-safe LiteRT CompiledModel wrapper with dynamic batch support."""

    def __init__(self, model_path: str | Path, num_threads: int | None = None):
        from ai_edge_litert import compiled_model as cm_mod

        self._cm_mod = cm_mod
        self._lock = threading.Lock()
        self._closed = False
        self._buffer_cache: dict[str, tuple] = {}

        model_bytes = Path(model_path).read_bytes()
        cpu_opts = cm_mod.CpuOptions(num_threads=int(num_threads)) if num_threads else None
        opts = cm_mod.Options(hardware_accelerators=cm_mod.HardwareAccelerator.CPU, cpu_options=cpu_opts)
        self._compiled = cm_mod.CompiledModel.from_buffer(model_bytes, options=opts)
        self._sig_list = self._compiled.get_signature_list()
        sig_shapes = _extract_signature_shapes(model_bytes)

        self.input_specs: dict[str, dict[str, tuple[tuple[int | None, ...], np.dtype]]] = {}
        self.output_specs: dict[str, dict[str, tuple[tuple[int | None, ...], np.dtype]]] = {}
        for sig in self._sig_list:
            in_ov, out_ov = sig_shapes.get(sig, ({}, {}))
            self.input_specs[sig] = self._to_specs(self._compiled.get_input_tensor_details(sig), in_ov)
            self.output_specs[sig] = self._to_specs(self._compiled.get_output_tensor_details(sig), out_ov)

    @staticmethod
    def _to_specs(details: Mapping[str, Any], overrides: Mapping[str, tuple[int | None, ...]]):
        out: dict[str, tuple[tuple[int | None, ...], np.dtype]] = {}
        for name, d in details.items():
            if name in overrides:
                shape = overrides[name]
            else:
                raw = d.get("shape_signature", d["shape"])
                shape = tuple(None if int(x) == -1 else int(x) for x in raw)
            out[name] = (shape, np.dtype(d["dtype"]))
        return out

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._buffer_cache.clear()
            self._compiled.close()

    def __call__(self, inputs: Mapping[str, np.ndarray], *, signature: str) -> dict[str, np.ndarray]:
        if signature not in self._sig_list:
            raise ValueError(f"Signature {signature!r} not in {tuple(self._sig_list.keys())}")
        in_specs = self.input_specs[signature]
        out_specs = self.output_specs[signature]
        arrays: dict[str, np.ndarray] = {}
        for name, (shape_spec, dtype) in in_specs.items():
            val = np.ascontiguousarray(inputs[name])
            if val.dtype != dtype:
                raise ValueError(f"Input {name!r} dtype {val.dtype}, expected {dtype}.")
            if len(val.shape) != len(shape_spec) or any(e is not None and a != e for a, e in zip(val.shape, shape_spec)):
                raise ValueError(f"Input {name!r} shape {val.shape} incompatible with {shape_spec}.")
            arrays[name] = val

        batch_sizes = {
            arr.shape[0]
            for name, arr in arrays.items()
            if arr.ndim > 0 and in_specs[name][0] and in_specs[name][0][0] is None
        }
        inferred_batch = next(iter(batch_sizes)) if len(batch_sizes) == 1 else None
        shapes_key = tuple((k, arrays[k].shape) for k in sorted(arrays.keys()))

        with self._lock:
            if self._closed:
                raise RuntimeError("Cannot invoke TFLiteRunner after close().")
            cached = self._buffer_cache.get(signature)
            if cached is not None and cached[0] == shapes_key:
                _, in_bufs, out_bufs, out_layouts = cached
            else:
                self._buffer_cache.pop(signature, None)
                cur_details = self._compiled.get_input_tensor_details(signature)
                for name, val in arrays.items():
                    cur_shape = tuple(int(x) for x in cur_details[name]["shape"])
                    if cur_shape != val.shape:
                        self._compiled.resize_input_tensor_by_name(signature, name, list(val.shape), strict=True)
                out_details = self._compiled.get_output_tensor_details(signature)
                out_names = self._sig_list[signature]["outputs"]
                in_bufs = {n: self._compiled.create_input_buffer_by_name(signature, n) for n in arrays}
                out_bufs = {}
                out_layouts = {}
                for n in out_names:
                    rt_shape = tuple(int(x) for x in out_details[n]["shape"])
                    dt = np.dtype(out_details[n]["dtype"])
                    spec_shape = out_specs[n][0]
                    if inferred_batch is not None and spec_shape and spec_shape[0] is None and rt_shape and rt_shape[0] != inferred_batch:
                        out_shape = (inferred_batch, *rt_shape[1:])
                        if rt_shape[0] < inferred_batch:
                            out_bufs[n] = self._cm_mod.TensorBuffer.create_from_host_memory(np.zeros(out_shape, dtype=dt))
                        else:
                            out_bufs[n] = self._compiled.create_output_buffer_by_name(signature, n)
                        out_layouts[n] = (out_shape, dt)
                    else:
                        out_bufs[n] = self._compiled.create_output_buffer_by_name(signature, n)
                        out_layouts[n] = (rt_shape, dt)
                self._buffer_cache[signature] = (shapes_key, in_bufs, out_bufs, out_layouts)

            for name, val in arrays.items():
                in_bufs[name].write(val)
            self._compiled.run_by_name(signature, in_bufs, out_bufs)
            outputs: dict[str, np.ndarray] = {}
            for name, buf in out_bufs.items():
                shape, dt = out_layouts[name]
                numel = int(np.prod(shape)) if shape else 1
                outputs[name] = buf.read(numel, dt).reshape(shape).copy()
            return outputs


# --------------------------------------------------------------------------
# LandmarkModel & GMRModel
# --------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True, kw_only=True)
class Dense2DLandmarks:
    coordinates: np.ndarray
    sigmas: np.ndarray | None = None
    rois: Sequence[ROI] | None = None

    @functools.cached_property
    def normalized_sigmas(self) -> np.ndarray | None:
        if self.sigmas is None or self.rois is None:
            return None
        roi_sizes = np.asarray([roi.destination_rectangle.size for roi in self.rois], dtype=np.float32)
        if self.sigmas.shape[-1] == 2:
            scale = roi_sizes[:, np.newaxis, :]
        else:
            scale = np.mean(roi_sizes, axis=-1)[:, np.newaxis, np.newaxis]
        return np.asarray(self.sigmas / scale, dtype=np.float32)

    @functools.cached_property
    def roi_to_source_transforms(self) -> np.ndarray:
        assert self.rois is not None
        return np.asarray([roi.roi_to_source_transform for roi in self.rois], dtype=np.float32)

    @functools.cached_property
    def image_coordinates(self) -> np.ndarray:
        tf = self.roi_to_source_transforms
        return np.asarray(
            np.einsum("bij,bnj->bni", tf[..., :2], self.coordinates) + tf[:, np.newaxis, :, 2],
            dtype=np.float32,
        )

    @functools.cached_property
    def image_sigmas(self) -> np.ndarray | None:
        if self.sigmas is None or self.rois is None:
            return None
        scales = np.array([roi.roi_scale for roi in self.rois])
        return np.asarray(self.sigmas / scales[:, np.newaxis, np.newaxis], dtype=np.float32)


def _pad_batch_axis(arr: np.ndarray, target_b: int) -> np.ndarray:
    pad = target_b - arr.shape[0]
    if pad <= 0:
        return arr
    return np.concatenate([arr, np.repeat(arr[-1:], pad, axis=0)], axis=0)


class LandmarkModel:
    """Native LiteRT GNM v4 729-landmark model."""

    def __init__(self, model_dir: str | Path, num_threads: int | None = None, signature: str | None = None):
        model_dir = Path(model_dir)
        self.metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
        self.signature = signature or self.metadata.get("default_signature", "serving_default")
        sig_entry = next(s for s in self.metadata["signatures"] if s["signature_name"] == self.signature)
        task = next(t["landmarks"] for t in sig_entry["tasks"] if "landmarks" in t)
        self.image_key: str = task.get("image_key") or "image"
        self.coordinates_key: str = task["coordinates_key"]
        self.variances_key: str = task["variances_key"]
        self.landmark_indices = np.asarray(task.get("landmark_indices", []), dtype=np.int32)
        conn_raw = task.get("connectivity", [])
        self.connectivity = (
            np.asarray([[c["first"], c["second"]] for c in conn_raw], dtype=np.int32) if conn_raw else None
        )

        roi_info = self.metadata["roi_info"]
        self.roi_size: tuple[int, int] = (int(roi_info["roi_size"]["width"]), int(roi_info["roi_size"]["height"]))
        self.roi_expansion_factor: float = float(roi_info.get("expansion_factor", 0.0))
        self.crop_to_image: bool = bool(roi_info.get("crop_to_image", False))
        self.use_full_image: bool = bool(roi_info.get("use_full_image", False))
        self.border_mode: int = _padding_mode_to_border_mode(roi_info.get("padding_mode", ""))

        self.runner = TFLiteRunner(model_dir / "model.tflite", num_threads=num_threads)
        img_shape = self.runner.input_specs[self.signature][self.image_key][0]
        self.batch_size: int | None = img_shape[0] if img_shape else None

    @classmethod
    def from_cache(cls, preset: str = "edge_xxs", cache_root: str | Path | None = None, num_threads: int | None = None):
        return cls(ensure_landmark_model(preset, cache_root), num_threads=num_threads)

    def close(self) -> None:
        self.runner.close()

    def roi_from_box(self, box: Rectangle) -> ROI:
        return ROI.from_box(box, self.roi_size, self.roi_expansion_factor)

    def roi_from_points(self, points: np.ndarray, *, image_size: tuple[int, int] | None = None, clip_to_image: bool | None = None) -> ROI:
        return ROI.from_points(
            points, self.roi_size, self.roi_expansion_factor, image_size=image_size, clip_to_image=clip_to_image
        )

    def _run_raw(self, images_roi: np.ndarray, batch_size: int | None = None) -> dict[str, np.ndarray]:
        n = images_roi.shape[0]
        bs = self.batch_size if self.batch_size is not None else (batch_size or 32)
        chunks = []
        for s in range(0, n, bs):
            e = min(n, s + bs)
            clen = e - s
            chunk = images_roi[s:e]
            if self.batch_size is not None and clen < self.batch_size:
                out = self.runner({self.image_key: _pad_batch_axis(chunk, self.batch_size)}, signature=self.signature)
                out = {k: v[:clen] for k, v in out.items()}
            else:
                out = self.runner({self.image_key: chunk}, signature=self.signature)
            chunks.append(out)
        if len(chunks) == 1:
            return chunks[0]
        return {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0]}

    def _decode(self, raw: Mapping[str, np.ndarray], rois: Sequence[ROI]) -> Dense2DLandmarks:
        coords = np.asarray(raw[self.coordinates_key], dtype=np.float32)
        variances = np.asarray(raw[self.variances_key], dtype=np.float32)
        sigmas = np.sqrt(np.maximum(variances, np.float32(0.0)))
        if sigmas.ndim == 2:
            sigmas = sigmas[..., np.newaxis]
        return Dense2DLandmarks(coordinates=coords, sigmas=sigmas, rois=tuple(rois))

    def predict_from_rois(
        self,
        images: Sequence[np.ndarray] | np.ndarray,
        rois: Sequence[ROI],
        *,
        batch_size: int | None = None,
        refinement_steps: int = 0,
    ) -> Dense2DLandmarks:
        if not rois:
            raise ValueError("rois must not be empty.")
        cur_rois = list(rois)
        crops = np.stack([roi.extract_image(img, border_mode=self.border_mode) for roi, img in zip(cur_rois, images)], axis=0)
        preds = self._decode(self._run_raw(crops, batch_size=batch_size), cur_rois)
        for _ in range(refinement_steps):
            new_rois: list[ROI] = []
            for img, fc, prev_roi in zip(images, preds.image_coordinates, cur_rois):
                h, w = img.shape[:2]
                try:
                    cand = self.roi_from_points(fc, image_size=(w, h), clip_to_image=self.crop_to_image)
                except ValueError:
                    cand = prev_roi
                new_rois.append(cand)
            cur_rois = new_rois
            crops = np.stack([roi.extract_image(img, border_mode=self.border_mode) for roi, img in zip(cur_rois, images)], axis=0)
            preds = self._decode(self._run_raw(crops, batch_size=batch_size), cur_rois)
        return preds

    def predict_from_image(
        self,
        image: np.ndarray,
        *,
        roi: ROI | None = None,
        refinement_steps: int | None = None,
    ) -> Dense2DLandmarks:
        if refinement_steps is None:
            refinement_steps = 0 if roi is not None else 2
        if roi is None:
            roi = ROI.from_image(image, self.roi_size, self.roi_expansion_factor)
        return self.predict_from_rois([image], [roi], refinement_steps=refinement_steps)


@dataclasses.dataclass(frozen=True, kw_only=True)
class GMRPrediction:
    identity: np.ndarray
    expression: np.ndarray
    rotations: np.ndarray
    translation: np.ndarray


class GMRModel:
    """Native LiteRT GNM v4 GMR ViT-Large regressor."""

    def __init__(
        self,
        model_dir: str | Path,
        signature: str = "inference_with_camera_to_image",
        num_threads: int | None = None,
    ):
        model_dir = Path(model_dir)
        self.metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
        self.signature = signature
        sig_entry = next(s for s in self.metadata["signatures"] if s["signature_name"] == self.signature)
        task = next(t["gmr"] for t in sig_entry["tasks"] if "gmr" in t)
        self.required_arguments: tuple[str, ...] = tuple(sig_entry.get("required_arguments", []))
        self.image_key: str = task.get("image_key") or "color_image"
        self.identity_key: str = task["identity_key"]
        self.expression_key: str = task["expression_key"]
        self.rotations_key: str = task["rotations_key"]
        self.translation_key: str = task["translation_key"]
        self.rotation_representation: str = task.get("rotation_representation", "ROTMATS")

        roi_info = self.metadata["roi_info"]
        self.roi_size: tuple[int, int] = (int(roi_info["roi_size"]["width"]), int(roi_info["roi_size"]["height"]))
        self.roi_expansion_factor: float = float(roi_info.get("expansion_factor", 0.0))
        self.crop_to_image: bool = bool(roi_info.get("crop_to_image", False))
        self.border_mode: int = _padding_mode_to_border_mode(roi_info.get("padding_mode", ""))

        self.runner = TFLiteRunner(model_dir / "model.tflite", num_threads=num_threads)
        img_shape = self.runner.input_specs[self.signature][self.image_key][0]
        self.batch_size: int | None = img_shape[0] if img_shape else None

    @classmethod
    def from_cache(
        cls,
        cache_root: str | Path | None = None,
        signature: str = "inference_with_camera_to_image",
        num_threads: int | None = None,
    ):
        return cls(ensure_gmr_model(cache_root), signature=signature, num_threads=num_threads)

    def close(self) -> None:
        self.runner.close()

    def roi_from_box(self, box: Rectangle) -> ROI:
        return ROI.from_box(box, self.roi_size, self.roi_expansion_factor)

    def roi_from_points(
        self,
        points: np.ndarray,
        *,
        weights: np.ndarray | None = None,
        mask: np.ndarray | None = None,
    ) -> ROI:
        return ROI.from_points(points, self.roi_size, self.roi_expansion_factor, weights=weights, mask=mask)

    def predict_from_rois(
        self,
        images: Sequence[np.ndarray],
        rois: Sequence[ROI],
        *,
        camera_to_image: np.ndarray | None = None,
        batch_size: int | None = None,
    ) -> GMRPrediction:
        if not rois:
            raise ValueError("rois must not be empty.")
        crops = np.stack([roi.extract_image(img, border_mode=self.border_mode) for roi, img in zip(rois, images)], axis=0)
        extra: dict[str, np.ndarray] = {}
        if camera_to_image is not None and "camera_to_image" in self.required_arguments:
            extra["camera_to_image"] = np.asarray(camera_to_image, dtype=np.float32)
        if "image_padding" in self.required_arguments:
            extra["image_padding"] = np.ones((*crops.shape[:3], 1), dtype=np.uint8)
        if "is_valid_intrinsics" in self.required_arguments:
            extra["is_valid_intrinsics"] = np.ones((crops.shape[0],), dtype=bool)

        n = crops.shape[0]
        bs = self.batch_size if self.batch_size is not None else (batch_size or 32)
        chunks = []
        for s in range(0, n, bs):
            e = min(n, s + bs)
            clen = e - s
            ci = crops[s:e]
            ce = {k: v[s:e] for k, v in extra.items()}
            if self.batch_size is not None and clen < self.batch_size:
                ci = _pad_batch_axis(ci, self.batch_size)
                ce = {k: _pad_batch_axis(v, self.batch_size) for k, v in ce.items()}
                raw = self.runner({self.image_key: ci, **ce}, signature=self.signature)
                raw = {k: v[:clen] for k, v in raw.items()}
            else:
                raw = self.runner({self.image_key: ci, **ce}, signature=self.signature)
            chunks.append(raw)
        combined = chunks[0] if len(chunks) == 1 else {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0]}

        identity = np.asarray(combined[self.identity_key], dtype=np.float32)
        expression = np.asarray(combined[self.expression_key], dtype=np.float32)
        raw_rot = np.asarray(combined[self.rotations_key], dtype=np.float32)
        translation = np.asarray(combined[self.translation_key], dtype=np.float32)
        if self.rotation_representation == "ROTMATS":
            rotvec = scipy_transform.Rotation.from_matrix(raw_rot.reshape(-1, 3, 3)).as_rotvec()
            rotations = np.asarray(rotvec, dtype=np.float32).reshape(*raw_rot.shape[:-2], 3)
        else:
            rotations = raw_rot
        return GMRPrediction(identity=identity, expression=expression, rotations=rotations, translation=translation)


# --------------------------------------------------------------------------
# Detector & Tracker (exact parity with IterativeDetector & LandmarkTracker)
# --------------------------------------------------------------------------

def extract_tight_box(
    *,
    image_coordinates: np.ndarray,
    normalized_sigmas: np.ndarray,
    image_rectangle: Rectangle,
    crop_to_image: bool,
) -> BoundingBox | None:
    if np.any(normalized_sigmas < 0.0):
        raise ValueError(f"normalized_sigmas must be non-negative, got min {float(np.nanmin(normalized_sigmas))!r}.")
    finite = np.all(np.isfinite(image_coordinates), axis=-1)
    if int(np.count_nonzero(finite)) < _MIN_LANDMARKS_FOR_BOX:
        return None
    valid_coords = image_coordinates[finite]
    valid_sigmas = normalized_sigmas[finite]
    if crop_to_image:
        in_img = image_rectangle.contains(valid_coords)
        if not np.any(in_img):
            return None
        box_pts = np.clip(valid_coords, (0.0, 0.0), (image_rectangle.width, image_rectangle.height))
        scored = valid_sigmas[in_img]
    else:
        box_pts = valid_coords
        scored = valid_sigmas
    if np.any(np.isnan(scored)):
        return None
    conf = 1.0 / (1.0 + float(np.mean(scored, dtype=np.float64)))
    box = BoundingBox.from_points(box_pts, confidence=conf)
    if (
        not np.all(np.isfinite(box.top_left))
        or not np.all(np.isfinite(box.size))
        or box.width < _MIN_BOX_SIZE
        or box.height < _MIN_BOX_SIZE
        or image_rectangle.intersection(box).is_empty
    ):
        return None
    return box


def _is_valid_refinement_roi(roi: ROI, hw: tuple[int, int]) -> bool:
    try:
        roi.validate()
    except ValueError:
        return False
    with np.errstate(over="ignore", invalid="ignore"):
        ok = bool(
            math.isfinite(roi.roi_scale)
            and np.all(np.isfinite(roi.source_to_roi_transform))
            and np.all(np.isfinite(roi.roi_to_source_transform))
        )
    if not ok:
        return False
    if not roi.will_trigger_opencv_error(hw):
        return True
    if roi.will_prescale_to_empty(hw):
        return False
    raise ValueError(f"Refinement ROI exceeds OpenCV size limits: image={hw}, src={roi.source_rectangle}.")


class IterativeDetector:
    def __init__(self, model: LandmarkModel, max_prediction_steps: int = 3, convergence_iou: float | None = 0.95):
        self.model = model
        self.max_prediction_steps = max_prediction_steps
        self.convergence_iou = convergence_iou

    def predict_from_image(self, image: np.ndarray) -> list[BoundingBox]:
        img_rect = Rectangle.from_image(image)
        cur_roi = ROI.from_image(image, self.model.roi_size, 0.0)
        hw = (int(image.shape[0]), int(image.shape[1]))
        prev_box: BoundingBox | None = None
        for _ in range(self.max_prediction_steps):
            preds = self.model.predict_from_rois([image], [cur_roi], refinement_steps=0)
            assert preds.normalized_sigmas is not None
            cur_box = extract_tight_box(
                image_coordinates=preds.image_coordinates[0],
                normalized_sigmas=preds.normalized_sigmas[0],
                image_rectangle=img_rect,
                crop_to_image=self.model.crop_to_image,
            )
            if cur_box is None:
                return []
            next_roi = self.model.roi_from_box(cur_box)
            if not _is_valid_refinement_roi(next_roi, hw):
                return []
            if prev_box is not None and self.convergence_iou is not None and prev_box.iou(cur_box) >= self.convergence_iou:
                prev_box = cur_box
                break
            prev_box = cur_box
            cur_roi = next_roi
        return [prev_box] if prev_box is not None else []


def _sigma_increase_percent(actual: float, reference: float) -> float:
    if actual <= reference:
        return 0.0
    if reference <= 0.0:
        return float("inf")
    return float((actual - reference) / reference * 100.0)


def _box_from_rect_and_sigmas(rect: Rectangle, sigmas: np.ndarray) -> BoundingBox:
    mean_s = float(np.mean(sigmas)) if sigmas.size > 0 else float("inf")
    if np.isnan(mean_s):
        mean_s = float("inf")
    return BoundingBox(top_left=rect.top_left, size=rect.size, confidence=1.0 / (1.0 + max(0.0, mean_s)))


class LandmarkTracker:
    def __init__(
        self,
        model: LandmarkModel,
        detector: IterativeDetector,
        refinement_steps: int = 2,
        tracking: bool = True,
        percentile: float = 50.0,
        percentile_change_threshold: float = 100.0,
        num_frames_for_past_percentile: int | None = None,
        num_frames_for_future_percentile: int | None = None,
    ):
        self.model = model
        self.detector = detector
        self.refinement_steps = refinement_steps
        self.tracking = tracking
        self.percentile = percentile
        self.percentile_change_threshold = percentile_change_threshold
        self.num_frames_for_past_percentile = num_frames_for_past_percentile
        self.num_frames_for_future_percentile = num_frames_for_future_percentile

    def track_in_video(self, video: Sequence[np.ndarray]) -> list[BoundingBox | None]:
        n = len(video)
        if n == 0:
            return []
        h, w = video[0].shape[:2]
        tracked: list[BoundingBox | None] = [None] * n
        roi: ROI | None = None
        vid_coords: np.ndarray | None = None
        vid_sigmas: np.ndarray | None = None

        for i, frame in enumerate(video):
            if roi is None:
                raw_boxes = self.detector.predict_from_image(frame)
                if raw_boxes:
                    roi = self.model.roi_from_box(max(raw_boxes, key=lambda b: b.confidence))
                else:
                    continue
            if roi.is_source_empty or roi.will_trigger_opencv_error((h, w)):
                roi = None
            preds = self.model.predict_from_image(frame, roi=roi, refinement_steps=self.refinement_steps)
            assert preds.normalized_sigmas is not None
            fc = np.array(preds.image_coordinates[0], dtype=np.float32, copy=True)
            fs = np.array(preds.normalized_sigmas[0], dtype=np.float32, copy=True)

            if vid_coords is None or vid_sigmas is None:
                vid_coords = np.zeros((n, fc.shape[0], 2), dtype=np.float32)
                vid_sigmas = np.full((n, fs.shape[0], fs.shape[1]), np.inf, dtype=np.float32)

            in_frame = (
                np.all(np.isfinite(fc), axis=-1)
                & (fc[:, 0] >= 0) & (fc[:, 0] <= w)
                & (fc[:, 1] >= 0) & (fc[:, 1] <= h)
            )
            start_f = 0 if self.num_frames_for_past_percentile is None else max(0, i - self.num_frames_for_past_percentile)
            prev_s = vid_sigmas[start_f:i]
            pct = float(np.percentile(fs[in_frame], self.percentile)) if np.any(in_frame) else float("inf")

            if not np.any(in_frame) or not np.isfinite(pct):
                roi = None
                fs[:] = np.inf
                box = None
            else:
                try:
                    next_roi = self.model.roi_from_points(fc, image_size=(w, h), clip_to_image=self.model.crop_to_image)
                except ValueError:
                    roi = None
                    fs[:] = np.inf
                    box = None
                else:
                    drop = False
                    if prev_s.size > 0:
                        valid_prev = prev_s[np.isfinite(prev_s)]
                        prev_pct = float(np.percentile(valid_prev, self.percentile)) if valid_prev.size > 0 else float("inf")
                        drop = np.isfinite(prev_pct) and (
                            _sigma_increase_percent(pct, prev_pct) >= self.percentile_change_threshold
                        )
                    if drop:
                        roi = None
                        fs[:] = np.inf
                        box = None
                    else:
                        finite = np.all(np.isfinite(fc), axis=-1)
                        roi = next_roi
                        box = _box_from_rect_and_sigmas(Rectangle.from_points(fc[finite]), fs[in_frame])

            fs[~in_frame] = np.inf
            tracked[i] = box
            vid_coords[i] = fc
            vid_sigmas[i] = fs
            if not self.tracking:
                roi = None

        if vid_coords is not None and vid_sigmas is not None:
            nfut = self.num_frames_for_future_percentile if self.num_frames_for_future_percentile is not None else n
            for i in range(n - 2, -1, -1):
                end_f = min(n, i + nfut + 1)
                fut_s = vid_sigmas[i + 1 : end_f]
                if not np.any(np.isfinite(fut_s)) or not np.any(np.isfinite(vid_sigmas[i])):
                    continue
                fut_c = vid_coords[i + 1 : end_f]
                fut_in = (
                    np.all(np.isfinite(fut_c), axis=-1)
                    & (fut_c[..., 0] >= 0) & (fut_c[..., 0] <= w)
                    & (fut_c[..., 1] >= 0) & (fut_c[..., 1] <= h)
                )
                fut_valid = np.all(np.isfinite(fut_s), axis=-1) & fut_in
                if not np.any(fut_valid):
                    continue
                cur_c = vid_coords[i]
                cur_in = (
                    np.all(np.isfinite(cur_c), axis=-1)
                    & (cur_c[:, 0] >= 0) & (cur_c[:, 0] <= w)
                    & (cur_c[:, 1] >= 0) & (cur_c[:, 1] <= h)
                )
                cur_valid = np.all(np.isfinite(vid_sigmas[i]), axis=-1) & cur_in
                if not np.any(cur_valid):
                    continue
                fut_pct = float(np.percentile(fut_s[fut_valid], self.percentile))
                cur_pct = float(np.percentile(vid_sigmas[i][cur_valid], self.percentile))
                if np.isfinite(fut_pct) and _sigma_increase_percent(cur_pct, fut_pct) >= self.percentile_change_threshold:
                    vid_sigmas[i] = np.inf
                    tracked[i] = None

        return tracked


class ParallelLandmarkModel:
    """Splits batched ROI inference across LiteRT instances in threads."""

    def __init__(self, models: Sequence[LandmarkModel], pool: futures.ThreadPoolExecutor):
        self._models = list(models)
        self._pool = pool

    def __getattr__(self, name: str):
        return getattr(self._models[0], name)

    def predict_from_rois(self, images: Sequence[np.ndarray], rois: Sequence[ROI], *, batch_size=None, refinement_steps=0):
        n, k = len(rois), len(self._models)
        if k == 1 or n < 2 * k:
            return self._models[0].predict_from_rois(images, rois, batch_size=batch_size, refinement_steps=refinement_steps)
        parts = [p for p in np.array_split(np.arange(n), k) if len(p)]
        jobs = [
            self._pool.submit(
                m.predict_from_rois,
                [images[i] for i in idx],
                [rois[i] for i in idx],
                batch_size=batch_size,
                refinement_steps=refinement_steps,
            )
            for m, idx in zip(self._models, parts)
        ]
        res = [j.result() for j in jobs]
        coords = np.concatenate([p.coordinates for p in res], axis=0)
        sigmas = np.concatenate([p.sigmas for p in res], axis=0) if res[0].sigmas is not None else None
        all_rois = tuple(r for p in res for r in (p.rois or ()))
        return Dense2DLandmarks(coordinates=coords, sigmas=sigmas, rois=all_rois)


class ParallelTracker:
    """Tracks contiguous segments of a clip in parallel, one model per segment."""

    def __init__(
        self,
        models: Sequence[LandmarkModel],
        pool: futures.ThreadPoolExecutor,
        min_segment: int = 24,
        on_progress=None,
        refinement_steps: int = 2,
        check_interrupted=None,
    ):
        self.models = list(models)
        self.pool = pool
        self.min_segment = min_segment
        self.on_progress = on_progress
        self.refinement_steps = refinement_steps
        self.check_interrupted = check_interrupted

    def track_in_video(self, frames: Sequence[np.ndarray]) -> list[BoundingBox | None]:
        n = len(frames)
        k = max(1, min(len(self.models), n // self.min_segment))
        segments = [s for s in np.array_split(np.arange(n), k) if len(s)]
        done = [0]
        lock = threading.Lock()

        def run(model: LandmarkModel, idx: np.ndarray):
            if self.check_interrupted:
                self.check_interrupted()
            tr = LandmarkTracker(model=model, detector=IterativeDetector(model=model), refinement_steps=self.refinement_steps)
            boxes = tr.track_in_video([frames[i] for i in idx])
            with lock:
                done[0] += len(idx)
                frac = done[0] / max(1, n)
            if self.on_progress:
                self.on_progress(frac)
            return boxes

        jobs = [self.pool.submit(run, m, idx) for m, idx in zip(self.models, segments)]
        return [b for j in jobs for b in j.result()]


# --------------------------------------------------------------------------
# Landmark weights (DenseLandmarksProcessor + OutOfFrameWeightsProcessor)
# --------------------------------------------------------------------------

def compute_landmark_weights(
    points_2d: np.ndarray,
    image_sigmas: np.ndarray | None,
    width: int,
    height: int,
    *,
    target_scale: float = 25_000.0,
    power: float = 0.25,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes clean points, normalized weights, and valid mask matching google-gnm.

    Input:
      points_2d: (T, L, 2) float32
      image_sigmas: (T, L, D) float32 or None
    Returns:
      (clean_points (T, L, 2), norm_weights (T, L), valid_mask (T, L))
    """
    pts = np.asarray(points_2d, dtype=np.float32)
    finite_coords = np.all(np.isfinite(pts), axis=-1)
    if image_sigmas is not None:
        sig = np.asarray(image_sigmas, dtype=np.float32)
        finite_sig = np.all(np.isfinite(sig), axis=-1)
        safe_sig = np.maximum(np.where(np.isfinite(sig), sig, _SIGMA_FLOOR), _SIGMA_FLOOR)
        mean_var = np.mean(np.square(safe_sig), axis=-1)
        valid_raw = finite_coords & finite_sig
        raw_w = np.where(valid_raw, 0.5 / mean_var, 0.0).astype(np.float32)
    else:
        valid_raw = finite_coords
        raw_w = np.where(valid_raw, 1.0, 0.0).astype(np.float32)

    clean_pts = np.where(valid_raw[..., None], pts, 0.0).astype(np.float32)

    # Out-of-frame zeroing: [0, W) x [0, H)
    in_frame = (
        np.all(np.isfinite(clean_pts), axis=-1)
        & (clean_pts[..., 0] >= 0.0)
        & (clean_pts[..., 0] < float(width))
        & (clean_pts[..., 1] >= 0.0)
        & (clean_pts[..., 1] < float(height))
    )
    w = np.where(valid_raw & in_frame, raw_w, 0.0).astype(np.float32)

    # Scale- & model-invariant normalization
    tiny = float(np.finfo(np.float32).tiny)
    valid = np.all(np.isfinite(clean_pts), axis=-1) & np.isfinite(w) & (w >= tiny)
    has_valid = np.any(valid, axis=-1)

    safe_min = np.where(valid[..., None], clean_pts, np.inf)
    safe_max = np.where(valid[..., None], clean_pts, -np.inf)
    xy_min = np.min(safe_min, axis=-2)
    xy_max = np.max(safe_max, axis=-2)
    span = np.where(has_valid[..., None], xy_max - xy_min, 0.0)
    diag_sq = np.sum(np.square(span), axis=-1, keepdims=True)

    sorted_w = np.sort(np.where(valid, w, np.inf), axis=-1)
    cnt = np.sum(valid, axis=-1, keepdims=True)
    lo_idx = np.maximum((cnt - 1) // 2, 0)
    hi_idx = np.maximum(cnt // 2, 0)
    lo_w = np.take_along_axis(sorted_w, lo_idx, axis=-1)
    hi_w = np.take_along_axis(sorted_w, hi_idx, axis=-1)
    hv = has_valid[..., None]
    safe_lo = np.where(hv, lo_w, 1.0)
    safe_hi = np.where(hv, hi_w, 1.0)
    log_med = np.log(safe_hi) + np.log(0.5 * (1.0 + safe_lo / safe_hi))

    can_norm = hv & np.isfinite(diag_sq) & (diag_sq > eps)
    active = valid & can_norm
    safe_log_med = np.where(can_norm, log_med, 0.0)
    safe_diag_sq = np.where(can_norm, diag_sq, 1.0)
    safe_w = np.where(active, w, 1.0)
    log_scale = np.float32(math.log(target_scale)) - np.log(safe_diag_sq)
    log_norm = np.where(active, log_scale + power * (np.log(safe_w) - safe_log_med), 0.0)
    norm_w = np.where(active, np.exp(log_norm), 0.0).astype(np.float32)

    return clean_pts, norm_w, valid_raw


# --------------------------------------------------------------------------
# Dense 2D landmark wireframe drawing (exact parity with google-gnm)
# --------------------------------------------------------------------------

def draw_landmarks_frame(
    image: np.ndarray,
    coordinates: np.ndarray,
    connectivity: np.ndarray | None = None,
    *,
    landmark_color: tuple[int, int, int] = (0, 255, 0),
    line_color: tuple[int, int, int] | None = None,
    landmark_colors: np.ndarray | None = None,
    circle_radius: float = 1.0,
    circle_thickness: float = -1.0,
    line_thickness: float = 1.0,
) -> np.ndarray:
    canvas = image.copy()
    coords = np.asarray(coordinates, dtype=np.float32)
    h, w = canvas.shape[:2]

    upscale = 1
    fracs = [float(v) for v in (circle_thickness, line_thickness, circle_radius) if v > 0 and float(v) % 1.0 != 0.0]
    if fracs:
        upscale = min(_MAXIMUM_UPSCALE_FACTOR, int(np.max(np.round([np.ceil(v) / v for v in fracs]).astype(np.int32))))
        if upscale > 1:
            canvas = cv2.resize(canvas, (w * upscale, h * upscale))
            coords = coords * upscale
            if circle_thickness > 0:
                circle_thickness = int(round(circle_thickness * upscale))
            line_thickness = int(round(line_thickness * upscale))
            circle_radius = int(round(circle_radius * upscale))

    if connectivity is not None and len(connectivity) == 0:
        connectivity = None

    if landmark_colors is None:
        pt_colors = np.full((len(coords), 3), landmark_color, dtype=np.uint8)
    else:
        pt_colors = np.array(landmark_colors, dtype=np.uint8, copy=True)

    edge_colors = None
    if connectivity is not None:
        if line_color is not None:
            edge_colors = np.broadcast_to(np.asarray(line_color, dtype=np.uint8), (len(connectivity), 3)).copy()
        else:
            edge_colors = pt_colors[connectivity].mean(axis=-2).astype(np.uint8)

    ch, cw = canvas.shape[:2]
    within = (coords[:, 0] >= 0) & (coords[:, 0] < cw) & (coords[:, 1] >= 0) & (coords[:, 1] < ch)
    nan_mask = np.any(np.isnan(coords), axis=-1)
    safe_c = np.round(np.where(np.isnan(coords), -1.0, coords)).astype(np.int32)
    r_int = int(round(circle_radius))
    ct_int = int(round(circle_thickness))
    lt_int = int(round(line_thickness))

    for (cx, cy), col, ok in zip(safe_c, pt_colors, within):
        if ok:
            cv2.circle(canvas, (int(cx), int(cy)), radius=r_int, color=tuple(col.tolist()), thickness=ct_int, lineType=cv2.LINE_AA)

    if connectivity is not None and edge_colors is not None:
        for (p0, p1), col, (ok0, ok1), (n0, n1) in zip(
            safe_c[connectivity], edge_colors, within[connectivity], nan_mask[connectivity]
        ):
            if n0 or n1 or (not ok0 and not ok1):
                continue
            cv2.line(canvas, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), tuple(col.tolist()), lt_int, cv2.LINE_8)

    if upscale > 1:
        canvas = cv2.resize(canvas, (w, h), interpolation=cv2.INTER_AREA)
    return canvas
