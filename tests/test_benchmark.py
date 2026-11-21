"""
Tests for Bonsai Benchmark & Profiling Suite.
"""

from unittest.mock import MagicMock, patch
import torch
from bonsai.evaluators.benchmark import (
    BonsaiBenchmark,
    BenchmarkReport,
    BenchmarkRunMetrics,
    render_benchmark_table
)


def test_benchmark_report_metrics():
    runs = [
        BenchmarkRunMetrics(prompt_len=10, completion_len=20, ttft_ms=15.0, total_latency_ms=100.0, tokens_sec=200.0, peak_vram_mb=1200.0),
        BenchmarkRunMetrics(prompt_len=10, completion_len=20, ttft_ms=25.0, total_latency_ms=150.0, tokens_sec=133.3, peak_vram_mb=1200.0),
    ]
    report = BenchmarkReport(
        model_name="test-model",
        is_cultivated=True,
        device="cpu",
        total_runs=2,
        mean_ttft_ms=20.0,
        p50_latency_ms=125.0,
        p90_latency_ms=145.0,
        p95_latency_ms=147.5,
        p99_latency_ms=149.5,
        mean_tokens_sec=166.7,
        peak_vram_mb=1200.0,
        runs=runs
    )

    d = report.to_dict()
    assert d["model_name"] == "test-model"
    assert d["mean_ttft_ms"] == 20.0
    assert len(d["runs"]) == 2

    # Verify rendering table does not raise
    render_benchmark_table(report)


@patch("transformers.AutoTokenizer.from_pretrained")
@patch("transformers.AutoModelForCausalLM.from_pretrained")
def test_benchmark_execution_mocked(mock_base_from_pretrained, mock_tok_from_pretrained):
    mock_tok = MagicMock()
    mock_tok.pad_token = None
    mock_tok.eos_token = "<eos>"
    mock_tok.eos_token_id = 2
    mock_tok.return_value = {
        "input_ids": torch.tensor([[1, 2, 3, 4]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1]])
    }
    mock_tok_from_pretrained.return_value = mock_tok

    mock_model = MagicMock()
    mock_model.generate.return_value = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
    mock_base_from_pretrained.return_value = mock_model
    mock_base_from_pretrained.return_value.to.return_value = mock_model

    bench = BonsaiBenchmark(base_model_name="mock-model", device="cpu")
    report = bench.run(prompts=["Test prompt"], iterations_per_prompt=2, max_new_tokens=6)

    assert report.total_runs == 2
    assert report.device == "cpu"
    assert report.mean_tokens_sec > 0
    assert report.p50_latency_ms >= 0
