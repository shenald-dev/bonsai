"""
Tests for Bonsai LoRA Adapter Fusion & Merging Engine.
"""

from unittest.mock import MagicMock, patch
from bonsai.trainers.merger import BonsaiMerger


def test_merger_initialization(tmp_path):
    merger = BonsaiMerger(
        base_model="Qwen/Qwen2.5-Coder-0.5B-Instruct",
        adapter_path=str(tmp_path / "adapter"),
        output_dir=str(tmp_path / "merged"),
        device="cpu"
    )
    assert merger.base_model == "Qwen/Qwen2.5-Coder-0.5B-Instruct"
    assert merger.device == "cpu"
    assert merger.output_dir == tmp_path / "merged"


@patch("transformers.AutoTokenizer.from_pretrained")
@patch("transformers.AutoModelForCausalLM.from_pretrained")
@patch("peft.PeftModel.from_pretrained")
def test_merger_execution(mock_peft_from_pretrained, mock_base_from_pretrained, mock_tok_from_pretrained, tmp_path):
    # Setup mock tokenizer
    mock_tok = MagicMock()
    mock_tok_from_pretrained.return_value = mock_tok

    # Setup mock base model
    mock_base = MagicMock()
    mock_base_from_pretrained.return_value = mock_base

    # Setup mock PEFT model and merge_and_unload
    mock_peft = MagicMock()
    mock_merged = MagicMock()
    mock_peft.merge_and_unload.return_value = mock_merged
    mock_peft_from_pretrained.return_value.to.return_value = mock_peft

    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir(parents=True)
    merged_dir = tmp_path / "merged"

    merger = BonsaiMerger(
        base_model="test-base-model",
        adapter_path=str(adapter_dir),
        output_dir=str(merged_dir),
        device="cpu"
    )

    telemetry = merger.merge()

    assert telemetry["base_model"] == "test-base-model"
    assert telemetry["merged_output_dir"] == str(merged_dir)
    assert "duration_seconds" in telemetry
    assert "total_size_mb" in telemetry

    # Verify calls
    mock_peft.merge_and_unload.assert_called_once()
    mock_merged.save_pretrained.assert_called_once_with(str(merged_dir), safe_serialization=True)
    mock_tok.save_pretrained.assert_called_once_with(str(merged_dir))


@patch("transformers.AutoTokenizer.from_pretrained")
@patch("transformers.AutoModelForCausalLM.from_pretrained")
@patch("peft.PeftModel.from_pretrained")
def test_multi_adapter_fusion(mock_peft_from_pretrained, mock_base_from_pretrained, mock_tok_from_pretrained, tmp_path):
    mock_tok = MagicMock()
    mock_tok_from_pretrained.return_value = mock_tok

    mock_base = MagicMock()
    mock_base_from_pretrained.return_value = mock_base

    mock_peft = MagicMock()
    mock_peft.named_parameters.return_value = [("base_model.model.layers.0.self_attn.q_proj.lora_A", MagicMock())]
    mock_merged = MagicMock()
    mock_peft.merge_and_unload.return_value = mock_merged
    mock_peft_from_pretrained.return_value.to.return_value = mock_peft

    ad1 = tmp_path / "adapter1"
    ad2 = tmp_path / "adapter2"
    ad1.mkdir(parents=True)
    ad2.mkdir(parents=True)
    merged_dir = tmp_path / "merged_multi"

    merger = BonsaiMerger(
        base_model="test-base-model",
        adapter_paths=[str(ad1), str(ad2)],
        weights=[0.6, 0.4],
        method="ties",
        output_dir=str(merged_dir),
        device="cpu"
    )

    telemetry = merger.merge()
    assert telemetry["fusion_method"] == "ties"
    assert telemetry["weights"] == [0.6, 0.4]
    assert len(telemetry["adapter_paths"]) == 2
    assert mock_peft.merge_and_unload.call_count == 2


@patch("transformers.AutoTokenizer.from_pretrained")
@patch("transformers.AutoModelForCausalLM.from_pretrained")
@patch("peft.PeftModel.from_pretrained")
def test_multi_adapter_real_tensor_scaling(mock_peft_from_pretrained, mock_base_from_pretrained, mock_tok_from_pretrained, tmp_path):
    import torch
    import torch.nn as nn

    mock_tok = MagicMock()
    mock_tok_from_pretrained.return_value = mock_tok

    mock_base = MagicMock()
    mock_base_from_pretrained.return_value = mock_base

    # Create real tensor parameters simulating distinct LoRA A and B for each adapter
    p_a1 = nn.Parameter(torch.ones(2, 4))
    p_b1 = nn.Parameter(torch.ones(4, 2))
    p_a2 = nn.Parameter(torch.ones(2, 4))
    p_b2 = nn.Parameter(torch.ones(4, 2))

    mock_peft1 = MagicMock()
    mock_peft1.named_parameters.return_value = [
        ("base_model.model.layer.lora_A.weight", p_a1),
        ("base_model.model.layer.lora_B.weight", p_b1),
    ]
    mock_peft2 = MagicMock()
    mock_peft2.named_parameters.return_value = [
        ("base_model.model.layer.lora_A.weight", p_a2),
        ("base_model.model.layer.lora_B.weight", p_b2),
    ]

    mock_to1 = MagicMock()
    mock_to1.to.return_value = mock_peft1
    mock_to2 = MagicMock()
    mock_to2.to.return_value = mock_peft2
    mock_peft_from_pretrained.side_effect = [mock_to1, mock_to2]

    ad1 = tmp_path / "ad1"
    ad1.mkdir()
    ad2 = tmp_path / "ad2"
    ad2.mkdir()

    merger = BonsaiMerger(
        base_model="test-base",
        adapter_paths=[str(ad1), str(ad2)],
        weights=[0.5, 0.5],
        output_dir=str(tmp_path / "out"),
        device="cpu"
    )
    merger.merge()

    # Verify that lora_B was scaled linearly by weight (0.5) and lora_A was left intact (1.0),
    # preventing the catastrophic weight^2 (0.25) bug!
    assert torch.allclose(p_b1.data, torch.full_like(p_b1.data, 0.5))
    assert torch.allclose(p_a1.data, torch.full_like(p_a1.data, 1.0))
    assert torch.allclose(p_b2.data, torch.full_like(p_b2.data, 0.5))
    assert torch.allclose(p_a2.data, torch.full_like(p_a2.data, 1.0))


@patch("transformers.AutoTokenizer.from_pretrained")
@patch("transformers.AutoModelForCausalLM.from_pretrained")
@patch("peft.PeftModel.from_pretrained")
def test_multi_adapter_ties_and_dare_float16(mock_peft_from_pretrained, mock_base_from_pretrained, mock_tok_from_pretrained, tmp_path):
    import torch
    import torch.nn as nn

    mock_tok_from_pretrained.return_value = MagicMock()
    mock_base_from_pretrained.return_value = MagicMock()

    for method in ("ties", "dare"):
        p_a = nn.Parameter(torch.ones(2, 4, dtype=torch.float16))
        p_b = nn.Parameter(torch.linspace(-1.0, 1.0, 8, dtype=torch.float16).reshape(4, 2))
        mock_peft = MagicMock()
        mock_peft.named_parameters.return_value = [
            ("base_model.model.layer.lora_A.weight", p_a),
            ("base_model.model.layer.lora_B.weight", p_b),
        ]
        mock_to = MagicMock()
        mock_to.to.return_value = mock_peft
        mock_peft_from_pretrained.side_effect = [mock_to]

        ad = tmp_path / f"ad_{method}"
        ad.mkdir()
        merger = BonsaiMerger(
            base_model="test-base",
            adapter_paths=[str(ad)],
            weights=[0.5],
            method=method,
            density=0.5,
            output_dir=str(tmp_path / f"out_{method}"),
            device="cpu"
        )
        merger.merge()
        assert p_b.data.dtype == torch.float16


