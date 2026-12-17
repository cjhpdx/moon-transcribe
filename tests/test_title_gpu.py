"""One real CUDA title on the validated Qwen GGUF. Skipped unless MOON_GPU=1."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from app.titles import LlamaTitleEngine

pytestmark = pytest.mark.skipif(os.environ.get("MOON_GPU") != "1", reason="Set MOON_GPU=1 to run CUDA tests.")


def test_qwen_title_uses_the_gpu_and_releases_it():
    from app.runtime import gpu_status

    model_path = os.environ.get("MOON_TITLE_MODEL", "")
    if not model_path or not Path(model_path).is_file():
        pytest.skip("Set MOON_TITLE_MODEL to a local GGUF to run the title GPU test.")
    model = Path(model_path)
    engine = LlamaTitleEngine(
        model,
        Path(os.environ.get("MOON_LLAMA_COMPLETION", "/opt/llama/llama-completion")),
        Path(os.environ.get("MOON_LLAMA_TOKENIZE", "/opt/llama/llama-tokenize")),
    )
    before = gpu_status()["memory_used_mib"]
    result = engine.generate(
        "We reviewed the roof repair bids and chose Hart Roofing for the north slope.",
        lambda: None,
    )
    after = gpu_status()["memory_used_mib"]
    assert result.status == "ok", result.detail
    assert result.title
    assert "\n" not in result.title
    assert after <= before + 200
