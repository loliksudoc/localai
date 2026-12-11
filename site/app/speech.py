"""Local speech to text with faster-whisper."""
from __future__ import annotations

import io
import logging
import threading

import numpy as np

from .config import settings

log = logging.getLogger("speech")

SAMPLE_RATE = 16000

_model = None
_lock = threading.Lock()


class SpeechUnavailable(RuntimeError):
    pass


def available() -> bool:
    try:
        import faster_whisper
    except ImportError:
        return False
    return True


def _load():
    global _model
    if _model is not None:
        return _model
    with _lock:
        if _model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise SpeechUnavailable("faster-whisper is not installed") from exc
            log.info("loading speech model %s on %s", settings.whisper_model,
                     settings.whisper_device)
            _model = WhisperModel(settings.whisper_model, device=settings.whisper_device,
                                  compute_type=settings.whisper_compute,
                                  download_root=str(settings.whisper_cache))
            log.info("speech model ready")
    return _model


def warm() -> None:
    if available():
        _load()


def decode(data: bytes, ceiling_seconds: int) -> np.ndarray:
    import av

    limit = ceiling_seconds * SAMPLE_RATE
    chunks: list[np.ndarray] = []
    kept = 0
    with av.open(io.BytesIO(data), mode="r") as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise ValueError("no audio stream")
        resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono",
                                                      rate=SAMPLE_RATE)
        for frame in container.decode(stream):
            for piece in resampler.resample(frame):
                block = piece.to_ndarray().reshape(-1)
                chunks.append(block)
                kept += block.size
                if kept >= limit:
                    break
            if kept >= limit:
                break
        else:
            for piece in resampler.resample(None):
                chunks.append(piece.to_ndarray().reshape(-1))

    if not chunks:
        return np.zeros(0, dtype=np.float32)
    pcm = np.concatenate(chunks)[:limit]
    return (pcm.astype(np.float32) / 32768.0)


def transcribe(audio: bytes) -> tuple[str, float]:
    model = _load()
    pcm = decode(audio, settings.max_audio_seconds)
    seconds = len(pcm) / SAMPLE_RATE
    if seconds < 0.25:
        return "", seconds
    segments, _ = model.transcribe(
        pcm,
        language="ru",
        beam_size=settings.whisper_beam,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 400},
        condition_on_previous_text=False,
    )
    parts = [segment.text.strip() for segment in segments]
    return " ".join(part for part in parts if part).strip(), seconds
