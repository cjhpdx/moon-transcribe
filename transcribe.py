#!/usr/bin/env python3
"""Transcribe one audio file with Faster-Whisper on CUDA.

CPU inference is not a fallback. The process exits if CUDA is unavailable,
if the model does not stay on CUDA float16, or if GPU memory does not grow
when the model loads.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path


def gpu_query() -> tuple[int, int, str]:
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,memory.total,name",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    used, total, name = output.strip().splitlines()[0].split(", ", 2)
    return int(used), int(total), name


class MemorySampler:
    def __init__(self) -> None:
        self.peak_mib = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="gpu-memory", daemon=True)

    def start(self) -> None:
        used, _, _ = gpu_query()
        self.peak_mib = used
        self._thread.start()

    def stop(self) -> int:
        self._stop.set()
        self._thread.join()
        return self.peak_mib

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                used, _, _ = gpu_query()
            except (OSError, subprocess.CalledProcessError, ValueError):
                used = 0
            if used > self.peak_mib:
                self.peak_mib = used
            self._stop.wait(0.1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transcribe one audio file on CUDA.")
    parser.add_argument("audio", type=Path, help="Audio file to transcribe")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Write the timestamped transcript to this file",
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        help="Write benchmark metrics as JSON",
    )
    parser.add_argument("--model", default="turbo")
    parser.add_argument("--language", default="en")
    parser.add_argument(
        "--model-cache",
        default=os.environ.get("HUGGINGFACE_HUB_CACHE", "/models/hub"),
        help="Persistent Hugging Face cache directory",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Use the cached model and do not contact the network",
    )
    parser.add_argument(
        "--passes",
        type=int,
        default=1,
        help="Transcribe this many times. The last pass is the reported time.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.audio.is_file():
        print(f"Audio file not found: {args.audio}", file=sys.stderr)
        return 2

    import ctranslate2
    import faster_whisper
    from faster_whisper import WhisperModel
    from faster_whisper.audio import decode_audio
    from faster_whisper.utils import format_timestamp

    device_count = ctranslate2.get_cuda_device_count()
    if device_count < 1:
        print(
            "No CUDA device is visible. CPU fallback is disabled.",
            file=sys.stderr,
        )
        return 1

    samples = decode_audio(str(args.audio))
    duration_s = float(len(samples) / 16000)

    before_mib, total_mib, gpu_name = gpu_query()
    sampler = MemorySampler()
    sampler.start()

    started = time.perf_counter()
    model = WhisperModel(
        args.model,
        device="cuda",
        device_index=0,
        compute_type="float16",
        download_root=args.model_cache,
        local_files_only=args.local_files_only,
    )
    load_s = time.perf_counter() - started

    loaded_device = str(getattr(model.model, "device", ""))
    loaded_compute = str(getattr(model.model, "compute_type", ""))
    if loaded_device != "cuda" or loaded_compute != "float16":
        print(
            "Model did not load on CUDA float16 "
            f"(device={loaded_device!r}, compute_type={loaded_compute!r}). "
            "CPU fallback is disabled.",
            file=sys.stderr,
        )
        return 1

    after_load_mib, _, _ = gpu_query()
    if after_load_mib - before_mib < 500:
        print(
            "GPU memory did not increase enough to show the model on the GPU "
            f"({before_mib} MiB -> {after_load_mib} MiB). CPU fallback is disabled.",
            file=sys.stderr,
        )
        return 1

    if args.passes < 1:
        print("--passes must be at least 1.", file=sys.stderr)
        return 2

    pass_times: list[float] = []
    lines: list[str] = []
    for _ in range(args.passes):
        started = time.perf_counter()
        segments, _info = model.transcribe(
            str(args.audio),
            language=args.language,
            vad_filter=False,
        )
        lines = [
            f"[{format_timestamp(segment.start)} --> {format_timestamp(segment.end)}] "
            f"{segment.text.strip()}"
            for segment in segments
        ]
        pass_times.append(time.perf_counter() - started)
    transcription_s = pass_times[-1]
    peak_mib = sampler.stop()
    after_mib, _, _ = gpu_query()

    transcript = "\n".join(lines) + ("\n" if lines else "")
    sys.stdout.write(transcript)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(transcript)

    real_time_factor = transcription_s / duration_s if duration_s else float("inf")
    metrics = {
        "audio": str(args.audio),
        "audio_duration_s": round(duration_s, 3),
        "model": args.model,
        "language": args.language,
        "device": loaded_device,
        "compute_type": loaded_compute,
        "gpu": gpu_name,
        "model_load_s": round(load_s, 3),
        "pass_times_s": [round(value, 3) for value in pass_times],
        "transcription_s": round(transcription_s, 3),
        "real_time_factor": round(real_time_factor, 4),
        "gpu_memory_before_mib": before_mib,
        "gpu_memory_after_load_mib": after_load_mib,
        "gpu_memory_after_transcription_mib": after_mib,
        "gpu_memory_peak_mib": max(peak_mib, after_load_mib, after_mib),
        "gpu_memory_total_mib": total_mib,
        "faster_whisper": faster_whisper.__version__,
        "ctranslate2": ctranslate2.__version__,
        "cuda": os.environ.get("CUDA_VERSION", ""),
        "cudnn": os.environ.get("NV_CUDNN_VERSION", ""),
        "cuda_device_count": device_count,
        "local_files_only": args.local_files_only,
    }
    print(json.dumps(metrics, indent=2), file=sys.stderr)
    if args.metrics is not None:
        args.metrics.parent.mkdir(parents=True, exist_ok=True)
        args.metrics.write_text(json.dumps(metrics, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as exc:
        print(f"nvidia-smi failed with exit code {exc.returncode}.", file=sys.stderr)
        raise SystemExit(1) from exc
