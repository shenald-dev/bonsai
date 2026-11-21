"""
Tests for Bonsai CLI Commands & Argument Routing.
"""

import re
from unittest.mock import patch, MagicMock
from typer.testing import CliRunner
from bonsai.cli import app

runner = CliRunner()

def strip_ansi(text: str) -> str:
    return re.sub(r'\x1b\[[0-9;]*[a-zA-Z]', '', text)

def test_cli_help():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    clean = strip_ansi(result.output)
    assert "Cultivate massive foundation models" in clean
    assert "probe" in clean
    assert "prune" in clean
    assert "exam" in clean
    assert "merge" in clean
    assert "export" in clean
    assert "benchmark" in clean
    assert "serve" in clean
    assert "ui" in clean
    assert "version" in clean

def test_cli_version():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    clean = strip_ansi(result.output)
    assert "Bonsai" in clean
    assert "version" in clean

def test_cli_probe():
    result = runner.invoke(app, ["probe"])
    assert result.exit_code == 0
    clean = strip_ansi(result.output)
    assert "Machine Telemetry & Auto-Downshift Profile" in clean
    assert "Learning Agility" in clean

def test_cli_merge_help():
    result = runner.invoke(app, ["merge", "--help"])
    assert result.exit_code == 0
    clean = strip_ansi(result.output)
    assert "Fuses LoRA synaptic adapter weights" in clean

def test_cli_ui_help():
    result = runner.invoke(app, ["ui", "--help"])
    assert result.exit_code == 0
    clean = strip_ansi(result.output)
    assert "--port" in clean
    assert "--host" in clean
    assert "--no-browser" in clean

@patch("bonsai.trainers.trainer.BonsaiTrainer.train")
@patch("bonsai.evaluators.exam.BonsaiExam.run_exam")
def test_cli_prune_mocked(mock_run_exam, mock_train, tmp_path):
    mock_train.return_value = {
        "initial_loss": 2.5,
        "final_loss": 1.1,
        "loss_reduction_pct": 56.0,
        "duration_seconds": 1.2,
        "peak_vram_mb": 1500.0
    }
    mock_scorecard = MagicMock()
    mock_scorecard.base_schema_validity_pct = 75.0
    mock_scorecard.bonsai_schema_validity_pct = 100.0
    mock_scorecard.base_task_accuracy_pct = 70.0
    mock_scorecard.bonsai_task_accuracy_pct = 95.0
    mock_scorecard.base_hallucination_pct = 25.0
    mock_scorecard.bonsai_hallucination_pct = 0.0
    mock_scorecard.base_tokens_sec = 25.0
    mock_scorecard.bonsai_tokens_sec = 30.0
    mock_scorecard.base_avg_latency_ms = 120.0
    mock_scorecard.bonsai_avg_latency_ms = 80.0
    mock_scorecard.peak_vram_mb = 1500.0
    mock_scorecard.sample_comparisons = []
    mock_run_exam.return_value = mock_scorecard

    output_dir = tmp_path / "bonsai_out"
    result = runner.invoke(app, ["prune", "Extract clean invoices from emails", "-o", str(output_dir)])

    assert result.exit_code == 0
    assert "Hardware Auto-Probe" in result.output
    assert "Universal Ingestion" in result.output
    assert "Teacher Cultivation" in result.output
    assert "Pocket Distillation" in result.output
    assert "Blind Holdout Proof Machine" in result.output
    assert (output_dir / "bonsai_manifest.json").exists()


def test_cli_export_help():
    result = runner.invoke(app, ["export", "--help"])
    assert result.exit_code == 0
    clean = strip_ansi(result.output)
    assert "--format" in clean
    assert "--quantization" in clean
    assert "Exports a cultivated or merged model" in clean


def test_cli_benchmark_help():
    result = runner.invoke(app, ["benchmark", "--help"])
    assert result.exit_code == 0
    clean = strip_ansi(result.output)
    assert "--iterations" in clean
    assert "Runs empirical throughput" in clean


@patch("bonsai.exporters.gguf.export_gguf")
def test_cli_export_mocked(mock_export, tmp_path):
    mock_export.return_value = {
        "output_file": str(tmp_path / "bonsai-q8_0.gguf"),
        "quantization": "q8_0",
        "file_size_mb": 150.0,
        "duration_seconds": 1.5
    }
    manifest_data = {
        "version": "2.0.0",
        "created_at": "2026-11-20T00:00:00",
        "output_dir": str(tmp_path),
        "base_model": "mock-model",
        "adapter_dir": str(tmp_path / "adapter"),
        "train_dataset": "train.jsonl",
        "exam_dataset": "exam.jsonl",
        "modelfile": "Modelfile",
        "runner_script": "serve.py",
        "report_svg": "report.svg",
        "report_html": "report.html",
        "hardware": {},
        "training_telemetry": {}
    }
    import json
    (tmp_path / "bonsai_manifest.json").write_text(json.dumps(manifest_data), encoding="utf-8")

    result = runner.invoke(app, ["export", str(tmp_path), "--format", "gguf", "--quantization", "q8_0"])
    assert result.exit_code == 0
    assert "Companion Ollama Modelfile" in result.output
    mock_export.assert_called_once()

