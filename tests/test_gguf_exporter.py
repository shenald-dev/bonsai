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
    dequantize_q8_0,
    dequantize_q4_0,
    GGUFExporter,
    GGUF_MAGIC,
    GGUF_VERSION
)
import pytest


def test_quantize_q8_0():
    arr = np.linspace(-2.0, 2.0, 64, dtype=np.float32)
    q8_bytes = quantize_to_q8_0(arr)
    # 64 elements = 2 blocks of 32 -> 2 * 34 bytes = 68 bytes
    assert len(q8_bytes) == 68

    # Verify dequantization reconstruction fidelity
    rec = dequantize_q8_0(q8_bytes)
    assert len(rec) == 64
    mse = np.mean((arr - rec) ** 2)
    assert mse < 1e-4


def test_quantize_q4_0():
    arr = np.linspace(-2.0, 2.0, 64, dtype=np.float32)
    q4_bytes = quantize_to_q4_0(arr)
    # 64 elements = 2 blocks of 32 -> 2 * 18 bytes = 36 bytes
    assert len(q4_bytes) == 36

    # Verify official GGML Q4_0 dequantization reconstruction fidelity
    rec = dequantize_q4_0(q4_bytes)
    assert len(rec) == 64
    mse = np.mean((arr - rec) ** 2)
    assert mse < 0.02

    # Check key anchor points
    assert abs(rec[0] - arr[0]) < 0.3
    assert abs(rec[-1] - arr[-1]) < 0.3


def test_quantize_zeros_and_unaligned():
    # Test all-zeros block
    zeros = np.zeros(32, dtype=np.float32)
    q4_zeros = quantize_to_q4_0(zeros)
    rec_zeros = dequantize_q4_0(q4_zeros)
    assert np.all(rec_zeros == 0.0)

    # Test unaligned dimension (e.g. 50 elements -> padded to 64 elements)
    unaligned = np.random.randn(50).astype(np.float32)
    q4_unaligned = quantize_to_q4_0(unaligned)
    assert len(q4_unaligned) == 2 * 18  # 2 blocks = 36 bytes


def test_empty_model_dir_raises(tmp_path):
    empty_dir = tmp_path / "empty_model"
    empty_dir.mkdir()
    exporter = GGUFExporter(model_dir=empty_dir, output_path=tmp_path / "model.gguf")
    with pytest.raises(ValueError, match="No Safetensors"):
        exporter.export()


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
