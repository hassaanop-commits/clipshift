"""Light audio probing: duration, format and level statistics.

WAV (PCM 8/16/24/32-bit) is read with the standard library. Other formats (FLAC, OGG,
MP3 via libsndfile) are read when the optional ``soundfile`` package is installed.
"""

from __future__ import annotations

import os
import wave
from dataclasses import dataclass

import numpy as np


@dataclass
class AudioInfo:
    path: str
    ok: bool
    error: str | None = None
    duration: float | None = None
    sample_rate: int | None = None
    channels: int | None = None
    clipped_fraction: float | None = None  # share of samples within 0.1% of full scale
    rms_dbfs: float | None = None
    peak_dbfs: float | None = None


def _stats(samples: np.ndarray) -> tuple[float, float, float]:
    if samples.size == 0:
        return 0.0, -120.0, -120.0
    a = np.abs(samples)
    clipped = float(np.mean(a >= 0.999))
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    peak = float(a.max())
    to_db = lambda v: 20.0 * np.log10(max(v, 1e-6))  # noqa: E731
    return clipped, round(to_db(rms), 2), round(to_db(peak), 2)


def _read_wav(path: str, with_stats: bool) -> AudioInfo:
    with wave.open(path, "rb") as w:
        sr, ch, width, frames = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        info = AudioInfo(path=path, ok=True, duration=frames / sr if sr else None, sample_rate=sr, channels=ch)
        if not with_stats:
            return info
        raw = w.readframes(frames)
    if width == 1:
        s = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        s = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        v = np.where(v & 0x800000, v - 0x1000000, v)
        s = v.astype(np.float32) / 8388608.0
    else:
        s = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    info.clipped_fraction, info.rms_dbfs, info.peak_dbfs = _stats(s)
    return info


def probe(path: str, with_stats: bool = True) -> AudioInfo:
    if not os.path.isfile(path):
        return AudioInfo(path=path, ok=False, error="missing")
    try:
        if path.lower().endswith(".wav"):
            try:
                return _read_wav(path, with_stats)
            except wave.Error:
                pass  # float WAV / WAVE_FORMAT_EXTENSIBLE: fall through to soundfile
        try:
            import soundfile as sf  # type: ignore
        except ImportError:
            return AudioInfo(path=path, ok=False, error="unsupported format (pip install soundfile)")
        meta = sf.info(path)
        info = AudioInfo(path=path, ok=True, duration=meta.frames / meta.samplerate,
                         sample_rate=meta.samplerate, channels=meta.channels)
        if with_stats:
            data, _ = sf.read(path, dtype="float32", always_2d=True)
            info.clipped_fraction, info.rms_dbfs, info.peak_dbfs = _stats(data.reshape(-1))
        return info
    except Exception as exc:  # corrupt header, truncated file, ...
        return AudioInfo(path=path, ok=False, error=f"unreadable: {exc.__class__.__name__}: {exc}")
