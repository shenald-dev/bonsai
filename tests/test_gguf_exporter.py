"""
Tests for Bonsai Pure-Python GGUF Exporter & Quantizer.
"""

import struct
import numpy as np
import torch
import safetensors.torch
from bonsai.exporters.gguf import (
    quantize_to_q8_0,
    quantize_to_q4_0,
    GGUFExporter,
    GGUF_MAGIC,
    GGUF_VERSION
)


def test_quantize_q8_0():
    arr = np.linspace(-2.0, 2.0, 64, dtype=np.float32)
    q8_bytes = quantize_to_q8_0(arr)
    # 64 elements = 2 blocks of 32 -> 2 * 34 bytes = 68 bytes
    assert len(q8_bytes) == 68

    # First 2 bytes are float16 scale
    scale = np.frombuffer(q8_bytes[:2], dtype=np.float16)[0]
    assert scale > 0.0


def test_quantize_q4_0():
    arr = np.linspace(-2.0, 2.0, 64, dtype=np.float32)
    q4_bytes = quantize_to_q4_0(arr)
    # 64 elements = 2 blocks of 32 -> 2 * 18 bytes = 36 bytes
    assert len(q4_bytes) == 36


def test_gguf_export_roundtrip(tmp_path):
    model_dir = tmp_path / "model_in"
    model_dir.mkdir()

    # Create dummy safetensors weight file
    t1 = torch.randn(32, 32, dtype=torch.float32)
    t2 = torch.randn(32, dtype=torch.float32)
    weights = {
        "model.layers.0.weight": t1,
        "model.layers.0.bias": t2
    }
    safetensors.torch.save_file(weights, str(model_dir / "model.safetensors"))

    # Config
    (model_dir / "config.json").write_text('{"model_type": "qwen2", "hidden_size": 32}', encoding="utf-8")

    out_gguf = tmp_path / "model-q8_0.gguf"
    exporter = GGUFExporter(model_dir=model_dir, output_path=out_gguf, quantization="q8_0")
    telemetry = exporter.export()

    assert telemetry["quantization"] == "q8_0"
    assert telemetry["tensor_count"] == 2
    assert out_gguf.exists()
    assert out_gguf.stat().st_size > 0

    # Verify GGUF header
    with open(out_gguf, "rb") as f:
        magic, ver, n_tensors, n_kv = struct.unpack("<IIQQ", f.read(24))
        assert magic == GGUF_MAGIC
        assert ver == GGUF_VERSION
        assert n_tensors == 2
        assert n_kv > 0
