"""Voice Activity Detection using Silero VAD ONNX (zero PyTorch dependency)."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import httpx
import numpy as np

# Pinned to an immutable commit (snakers4/silero-vad v6.3) with SHA-256 verification.
SILERO_ONNX_URL = (
    "https://raw.githubusercontent.com/snakers4/silero-vad/"
    "57053ec6ef95ab4704d380e3ff5b98c2f093586c/src/silero_vad/data/silero_vad.onnx"
)
SILERO_ONNX_SHA256 = "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"
_MAX_MODEL_BYTES = 20 * 1024 * 1024
DEFAULT_MODEL_PATH = Path.home() / ".cache" / "autosub-sync" / "silero_vad.onnx"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_silero_model(model_path: str | Path | None = None) -> Path:
    """Return path to local silero_vad.onnx, downloading and verifying SHA-256 if missing."""
    env_path = os.getenv("AUTOSUB_VAD_MODEL")
    custom = model_path or env_path
    target = Path(custom or DEFAULT_MODEL_PATH)
    if target.is_file() and target.stat().st_size > 100_000:
        if custom or _file_sha256(target) == SILERO_ONNX_SHA256:
            return target

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".onnx.part")
    hasher = hashlib.sha256()
    total = 0
    try:
        with httpx.stream("GET", SILERO_ONNX_URL, follow_redirects=False, timeout=60.0) as resp:
            resp.raise_for_status()
            with tmp_path.open("wb") as f:
                for chunk in resp.iter_bytes():
                    total += len(chunk)
                    if total > _MAX_MODEL_BYTES:
                        raise ValueError("Downloaded VAD model exceeds size limit")
                    hasher.update(chunk)
                    f.write(chunk)
        digest = hasher.hexdigest()
        if digest != SILERO_ONNX_SHA256:
            raise ValueError(f"Silero VAD SHA-256 mismatch: expected {SILERO_ONNX_SHA256}, got {digest}")
        tmp_path.replace(target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


class SileroOnnxVAD:
    """Streaming Silero VAD v5 wrapper backed solely by onnxruntime."""

    def __init__(self, model_path: str | Path | None = None, sample_rate: int = 16000) -> None:
        if sample_rate not in (8000, 16000):
            raise ValueError("Silero VAD only supports 8000 Hz or 16000 Hz.")
        import onnxruntime as ort

        self.sample_rate = sample_rate
        self.chunk_size = 512 if sample_rate == 16000 else 256
        self.context_size = 64 if sample_rate == 16000 else 32

        path = ensure_silero_model(model_path)
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
        self.session = ort.InferenceSession(
            str(path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

        # Inspect input metadata to support both v5 (state) and v4 (h/c) exports.
        inputs = {inp.name: inp for inp in self.session.get_inputs()}
        self._is_v5 = "state" in inputs
        sr_shape = inputs["sr"].shape if "sr" in inputs else []
        self._sr_is_scalar = len(sr_shape) == 0

    def speech_probabilities(self, audio: np.ndarray) -> tuple[np.ndarray, float]:
        """Return (probabilities_per_chunk, chunk_duration_sec) for 1D float32 audio."""
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        n_chunks = len(audio) // self.chunk_size
        if n_chunks == 0:
            return np.zeros(0, dtype=np.float32), self.chunk_size / self.sample_rate

        sr_arr = (
            np.array(self.sample_rate, dtype=np.int64)
            if self._sr_is_scalar
            else np.array([self.sample_rate], dtype=np.int64)
        )
        probs = np.empty(n_chunks, dtype=np.float32)

        if self._is_v5:
            state = np.zeros((2, 1, 128), dtype=np.float32)
            context = np.zeros(self.context_size, dtype=np.float32)
            for idx in range(n_chunks):
                chunk = audio[idx * self.chunk_size : (idx + 1) * self.chunk_size]
                x = np.concatenate([context, chunk])[np.newaxis, :]
                out, state = self.session.run(
                    None,
                    {"input": x, "state": state, "sr": sr_arr},
                )
                probs[idx] = float(out.item())
                context = chunk[-self.context_size :]
        else:
            h = np.zeros((2, 1, 64), dtype=np.float32)
            c = np.zeros((2, 1, 64), dtype=np.float32)
            for idx in range(n_chunks):
                chunk = audio[idx * self.chunk_size : (idx + 1) * self.chunk_size]
                out, h, c = self.session.run(
                    None,
                    {"input": chunk[np.newaxis, :], "h": h, "c": c, "sr": sr_arr},
                )
                probs[idx] = float(out.item())

        return probs, self.chunk_size / self.sample_rate


def _energy_vad_timeline(
    audio: np.ndarray,
    sample_rate: int,
    resolution_ms: int,
) -> np.ndarray:
    """Fast RMS energy VAD used as a lightweight fallback or for synthetic tests."""
    frame_len = max(1, int(round(sample_rate * resolution_ms / 1000.0)))
    n_frames = len(audio) // frame_len
    if n_frames == 0:
        return np.zeros(0, dtype=np.float32)
    frames = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    peak = float(np.percentile(rms, 95))
    if peak < 1e-5:
        return np.zeros(n_frames, dtype=np.float32)
    thresh = max(1e-4, peak * 0.25)
    return (rms >= thresh).astype(np.float32)


def detect_speech_timeline(
    audio: np.ndarray,
    sample_rate: int = 16000,
    resolution_ms: int = 10,
    threshold: float = 0.45,
    backend: str = "silero",
    vad_instance: SileroOnnxVAD | None = None,
) -> np.ndarray:
    """Convert raw audio into a 1D binary float32 timeline at `resolution_ms` steps."""
    if backend == "energy":
        return _energy_vad_timeline(audio, sample_rate, resolution_ms)

    vad = vad_instance or SileroOnnxVAD(sample_rate=sample_rate)
    probs, chunk_sec = vad.speech_probabilities(audio)
    if probs.size == 0:
        return np.zeros(0, dtype=np.float32)

    total_sec = len(audio) / sample_rate
    n_bins = int(round(total_sec * 1000.0 / resolution_ms))
    if n_bins <= 0:
        return np.zeros(0, dtype=np.float32)

    # Map each 10ms bin to its corresponding 32ms VAD frame.
    bin_times = (np.arange(n_bins) + 0.5) * (resolution_ms / 1000.0)
    frame_idx = np.clip((bin_times / chunk_sec).astype(np.int64), 0, probs.size - 1)
    return (probs[frame_idx] >= threshold).astype(np.float32)
