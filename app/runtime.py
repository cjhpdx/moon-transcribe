"""CUDA Faster-Whisper runtime.

The load checks match the Milestone 1.2 CLI: CUDA is required, the model must
stay on float16, and GPU memory must grow when the weights load. Live chunk
inference and native long-form finalization share one lock so the GPU is
serialized.
"""

from __future__ import annotations

import os
import subprocess
import threading
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Word:
    start: float
    end: float
    word: str
    probability: float = 0.0


@dataclass
class Piece:
    start: float
    end: float
    text: str
    no_speech_prob: float = 0.0
    avg_logprob: float = 0.0
    words: list[Word] = field(default_factory=list)


# EXP-008A finalization settings. Live chunk transcription does not use these.
LONGFORM_VAD_PARAMETERS = {"threshold": 0.3}


def _metric(text: str) -> float | None:
    value = text.strip()
    if value.upper() in {"", "N/A", "[N/A]", "[NOT SUPPORTED]"}:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def gpu_status() -> dict:
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,memory.total,temperature.gpu,utilization.gpu,name",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=5,
    )
    used, total, temperature, utilization, name = output.strip().splitlines()[0].split(", ", 4)
    return {
        "name": name.strip(),
        "memory_used_mib": int(float(used)),
        "memory_total_mib": int(float(total)),
        "temperature_c": _metric(temperature),
        "utilization_pct": _metric(utilization),
    }


def gpu_query() -> tuple[int, int, str]:
    status = gpu_status()
    return status["memory_used_mib"], status["memory_total_mib"], status["name"]


class WhisperEngine:
    def __init__(self, model_name: str = "turbo", cache_dir: str | None = None) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir or os.environ.get("HUGGINGFACE_HUB_CACHE", "/models/hub")
        self.model = None
        self.ready = False
        self.error = ""
        self.gpu_name = ""
        self.memory_before_mib = 0
        self.memory_after_load_mib = 0
        self.lock = threading.Lock()

    def load(self) -> None:
        import ctranslate2
        from faster_whisper import WhisperModel

        if ctranslate2.get_cuda_device_count() < 1:
            self.error = "No CUDA device is visible. CPU fallback is disabled."
            raise RuntimeError(self.error)

        before, _total, name = gpu_query()
        model = WhisperModel(
            self.model_name,
            device="cuda",
            device_index=0,
            compute_type="float16",
            download_root=self.cache_dir,
            local_files_only=True,
        )
        device = str(getattr(model.model, "device", ""))
        compute = str(getattr(model.model, "compute_type", ""))
        if device != "cuda" or compute != "float16":
            self.error = (
                "Model did not load on CUDA float16 "
                f"(device={device!r}, compute_type={compute!r})."
            )
            raise RuntimeError(self.error)
        after, _total, name = gpu_query()
        if after - before < 500:
            self.error = (
                "GPU memory did not increase enough to show the model on the GPU "
                f"({before} MiB -> {after} MiB)."
            )
            raise RuntimeError(self.error)

        warmup = (np.random.default_rng(0).standard_normal(16000) * 0.01).astype(np.float32)
        with self.lock:
            segments, _info = model.transcribe(warmup, language="en", vad_filter=False)
            list(segments)
        self.model = model
        self.gpu_name = name
        self.memory_before_mib = before
        self.memory_after_load_mib = after
        self.ready = True
        self.error = ""

    def transcribe_pcm(self, samples: np.ndarray, *, vad: bool) -> list[Piece]:
        if not self.ready or self.model is None:
            raise RuntimeError(self.error or "Model is not ready.")
        with self.lock:
            segments, _info = self.model.transcribe(
                samples,
                language="en",
                vad_filter=vad,
                condition_on_previous_text=False,
                without_timestamps=False,
            )
            material = list(segments)
        return [
            Piece(
                start=float(segment.start),
                end=float(segment.end),
                text=segment.text or "",
                no_speech_prob=float(segment.no_speech_prob or 0.0),
                avg_logprob=float(segment.avg_logprob or 0.0),
            )
            for segment in material
        ]

    def transcribe_longform(self, samples: np.ndarray) -> list[Piece]:
        """Native long-form pass matching EXP-008A. Live chunk settings stay separate."""
        if not self.ready or self.model is None:
            raise RuntimeError(self.error or "Model is not ready.")
        with self.lock:
            segments, info = self.model.transcribe(
                samples,
                language="en",
                vad_filter=True,
                vad_parameters=dict(LONGFORM_VAD_PARAMETERS),
                condition_on_previous_text=False,
                without_timestamps=False,
                word_timestamps=True,
            )
            if info.language != "en":
                raise RuntimeError(f"Language resolved to {info.language!r}, expected 'en'.")
            if info.transcription_options.condition_on_previous_text:
                raise RuntimeError("condition_on_previous_text must stay false for long-form.")
            if not info.transcription_options.word_timestamps:
                raise RuntimeError("word_timestamps must stay true for long-form.")
            if not info.vad_options or float(info.vad_options.threshold) != 0.3:
                raise RuntimeError("Long-form VAD threshold must be 0.3.")
            material = list(segments)
        pieces: list[Piece] = []
        for segment in material:
            words = []
            if segment.words:
                words = [
                    Word(
                        start=float(word.start),
                        end=float(word.end),
                        word=word.word,
                        probability=float(word.probability or 0.0),
                    )
                    for word in segment.words
                ]
            pieces.append(
                Piece(
                    start=float(segment.start),
                    end=float(segment.end),
                    text=segment.text or "",
                    no_speech_prob=float(segment.no_speech_prob or 0.0),
                    avg_logprob=float(segment.avg_logprob or 0.0),
                    words=words,
                )
            )
        return pieces
