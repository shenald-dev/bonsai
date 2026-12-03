"""
Bonsai LoRA Adapter Fusion & Merging Engine.
Fuses trained PEFT synaptic adapter weights back into base foundation model weights,
producing a standalone, unquantized or quantized, zero-dependency model.
"""

import shutil
import time
from pathlib import Path
from typing import Dict, Any, Optional, List
from rich.console import Console

console = Console(force_terminal=True, legacy_windows=False)


class BonsaiMerger:
    """Fuses LoRA adapter weights directly into the base model weights with multi-adapter fusion support."""

    def __init__(
        self,
        base_model: str,
        adapter_path: Optional[str] = None,
        adapter_paths: Optional[List[str]] = None,
        output_dir: str = "./bonsai_pruned/merged",
        device: str = "auto",
        method: str = "linear",
        weights: Optional[List[float]] = None,
        density: float = 0.8
    ):
        self.base_model = base_model
        if adapter_paths:
            self.adapter_paths = [Path(p).resolve() for p in adapter_paths]
            self.adapter_path = self.adapter_paths[0]
        elif adapter_path:
            self.adapter_path = Path(adapter_path).resolve()
            self.adapter_paths = [self.adapter_path]
        else:
            raise ValueError("Either adapter_path or adapter_paths must be specified.")

        self.output_dir = Path(output_dir).resolve()
        self.device = device
        self.method = method.lower()
        self.density = max(0.01, min(1.0, density))

        if weights:
            if len(weights) != len(self.adapter_paths):
                raise ValueError(f"Weight count ({len(weights)}) must match adapter count ({len(self.adapter_paths)}).")
            self.weights = weights
        else:
            eq_weight = 1.0 if len(self.adapter_paths) == 1 else round(1.0 / len(self.adapter_paths), 3)
            self.weights = [eq_weight] * len(self.adapter_paths)

    def merge(self) -> Dict[str, Any]:
        """
        Executes genuine weight merging via PEFT merge_and_unload().
        Supports single-adapter fusion or multi-adapter arithmetic merging (linear, ties, dare).
        Saves standalone safetensors and tokenizer.
        """
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel

        start_time = time.time()
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Select target device
        if self.device == "auto":
            target_device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            target_device = self.device

        dtype = torch.float16 if target_device == "cuda" else torch.float32

        console.print(f"[bold green]🌱 [Bonsai Merger][/bold green] Loading base model: [cyan]{self.base_model}[/cyan]")
        console.print(f"[dim]Device: {target_device.upper()} | Precision: {dtype} | Fusion Method: {self.method.upper()}[/dim]")

        # 1. Load Tokenizer & Base Model
        tokenizer = AutoTokenizer.from_pretrained(self.base_model, trust_remote_code=True)
        current_model = AutoModelForCausalLM.from_pretrained(
            self.base_model,
            torch_dtype=dtype,
            trust_remote_code=True,
            low_cpu_mem_usage=True
        ).to(target_device)

        # 2. Iterate through adapters and fuse
        if len(self.adapter_paths) == 1 and self.weights[0] == 1.0 and self.method == "linear":
            # Fast path for single standard adapter
            console.print(f"[bold green]🌿 [Bonsai Merger][/bold green] Attaching adapter weights from: [cyan]{self.adapter_path}[/cyan]")
            peft_model = PeftModel.from_pretrained(current_model, str(self.adapter_path)).to(target_device)
            console.print("[bold cyan]⚡ Fusing synaptic weights into base matrix (merge_and_unload)...[/bold cyan]")
            merged_model = peft_model.merge_and_unload()
        else:
            # Multi-adapter or weighted/TIES/DARE arithmetic merging
            console.print(f"[bold green]🌿 [Bonsai Merger][/bold green] Fusing {len(self.adapter_paths)} adapters using [cyan]{self.method.upper()}[/cyan] algorithm...")
            for idx, (ad_path, weight) in enumerate(zip(self.adapter_paths, self.weights)):
                console.print(f"  • [{idx+1}/{len(self.adapter_paths)}] Attaching [cyan]{ad_path.name}[/cyan] (weight: {weight})")
                peft_model = PeftModel.from_pretrained(current_model, str(ad_path)).to(target_device)

                with torch.no_grad():
                    # Identify if lora_B parameters exist to scale only one matrix factor (Delta W = alpha/r * B @ A),
                    # avoiding the catastrophic weight^2 scaling bug when multiplying both A and B.
                    has_lora_b = any("lora_b" in n.lower() for n, _ in peft_model.named_parameters())
                    target_tag = "lora_b" if has_lora_b else "lora_"

                    for name, param in peft_model.named_parameters():
                        if target_tag in name.lower():
                            if isinstance(param, torch.Tensor):
                                if self.method == "dare":
                                    mask = (torch.rand(param.data.shape, device=param.data.device, dtype=torch.float32) < self.density).to(param.data.dtype)
                                    param.data.mul_(mask * (1.0 / max(self.density, 1e-4)))
                                elif self.method == "ties":
                                    threshold = torch.quantile(param.data.abs().float(), 1.0 - self.density)
                                    param.data.mul_((param.data.abs() >= threshold).to(param.data.dtype))
                            if weight != 1.0:
                                if hasattr(param, "data") and isinstance(param.data, torch.Tensor):
                                    param.data.mul_(weight)
                                else:
                                    param.mul_(weight)

                current_model = peft_model.merge_and_unload()
            merged_model = current_model

        # 3. Save Standalone Merged Model
        console.print(f"[bold green]💾 Exporting standalone model to:[/bold green] [cyan]{self.output_dir}[/cyan]")
        merged_model.save_pretrained(
            str(self.output_dir),
            safe_serialization=True
        )
        tokenizer.save_pretrained(str(self.output_dir))

        # Copy over generation config or chat template if present in base or adapter
        for candidate in [self.adapter_path, self.adapter_path.parent]:
            jinja_file = candidate / "chat_template.jinja"
            if jinja_file.exists():
                shutil.copy2(jinja_file, self.output_dir / "chat_template.jinja")
                break

        duration = round(time.time() - start_time, 2)
        total_size_bytes = sum(f.stat().st_size for f in self.output_dir.glob("*") if f.is_file())
        total_size_mb = round(total_size_bytes / (1024 ** 2), 1)

        telemetry = {
            "base_model": self.base_model,
            "adapter_path": str(self.adapter_path),
            "adapter_paths": [str(p) for p in self.adapter_paths],
            "fusion_method": self.method,
            "weights": self.weights,
            "merged_output_dir": str(self.output_dir),
            "duration_seconds": duration,
            "total_size_mb": total_size_mb,
            "device": target_device
        }

        console.print(f"[bold green]✨ Fusion complete in {duration}s! Total size: {total_size_mb} MB[/bold green]")
        console.print("[dim]Model is now 100% standalone and ready for llama.cpp/GGUF quantization or zero-overhead inference.[/dim]\n")

        return telemetry
