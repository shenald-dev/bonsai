"""
Empirical Performance & Throughput Benchmark Suite for Bonsai.
Measures TTFT (Time To First Token), token throughput (tok/s), latency distributions (p50, p90, p95, p99),
and VRAM footprint under controlled micro-workloads.
"""

from dataclasses import dataclass, asdict
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np
from rich.console import Console
from rich.table import Table

console = Console(force_terminal=True, legacy_windows=False)

BENCHMARK_PROMPTS = [
    # 128 tokens class
    "Extract customer entity, contact email, and priority level from: Customer John Doe (john.doe@enterprise.io) reporting urgent payment timeout.",
    # 256 tokens class
    "Given system logs:\n[2026-11-20 10:00:01] CRITICAL: DB connection pool exhausted. Max connections 100 reached by worker-04.\n[2026-11-20 10:00:05] ERROR: Webhook timeout on /v1/payments.\nAnalyze the log events and produce a structured root-cause diagnosis with recommended remediation.",
    # 512 tokens class
    "Translate the following multi-table business request into an optimized PostgreSQL query: Find the top 10 enterprise customers who have active annual subscriptions, whose total transaction volume exceeded $50,000 in the last 90 days, but have zero open support tickets in the last 14 days. Include subscription start date, total spent, and account executive name.",
]


@dataclass
class BenchmarkRunMetrics:
    prompt_len: int
    completion_len: int
    ttft_ms: float
    total_latency_ms: float
    tokens_sec: float
    peak_vram_mb: float


@dataclass
class BenchmarkReport:
    model_name: str
    is_cultivated: bool
    device: str
    total_runs: int
    mean_ttft_ms: float
    p50_latency_ms: float
    p90_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    mean_tokens_sec: float
    peak_vram_mb: float
    runs: List[BenchmarkRunMetrics]

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


class BonsaiBenchmark:
    """Executes controlled, reproducible latency and throughput benchmarks."""

    def __init__(
        self,
        base_model_name: str,
        adapter_path: Optional[str] = None,
        device: str = "auto"
    ):
        self.base_model_name = base_model_name
        self.adapter_path = adapter_path
        self.device = device

    def run(
        self,
        prompts: Optional[List[str]] = None,
        iterations_per_prompt: int = 2,
        max_new_tokens: int = 128
    ) -> BenchmarkReport:
        """Executes benchmark iterations across test prompts and computes latency distributions."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel

        target_device = "cuda" if (self.device == "auto" and torch.cuda.is_available()) or self.device == "cuda" else "cpu"
        dtype = torch.float16 if target_device == "cuda" else torch.float32

        test_prompts = prompts or BENCHMARK_PROMPTS

        console.print(f"[bold cyan]⚡ [Bonsai Benchmark][/bold cyan] Loading model: [yellow]{self.base_model_name}[/yellow]")
        tokenizer = AutoTokenizer.from_pretrained(self.base_model_name, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        base = AutoModelForCausalLM.from_pretrained(
            self.base_model_name,
            torch_dtype=dtype,
            trust_remote_code=True,
            low_cpu_mem_usage=True
        ).to(target_device)

        is_cultivated = False
        if self.adapter_path and Path(self.adapter_path).exists():
            console.print(f"[bold green]🌿 Attaching adapter:[/bold green] [cyan]{self.adapter_path}[/cyan]")
            model = PeftModel.from_pretrained(base, self.adapter_path).to(target_device)
            is_cultivated = True
        else:
            model = base

        model.eval()

        def _to_device(obj):
            if hasattr(obj, "to"):
                return obj.to(target_device)
            elif isinstance(obj, dict):
                return {k: v.to(target_device) if hasattr(v, "to") else v for k, v in obj.items()}
            return obj

        # Warm-up run
        console.print("[dim]Performing warm-up pass...[/dim]")
        warmup_inputs = _to_device(tokenizer("Warmup", return_tensors="pt"))
        with torch.no_grad():
            _ = model.generate(**warmup_inputs, max_new_tokens=8)

        run_metrics: List[BenchmarkRunMetrics] = []

        console.print(f"[bold green]🚀 Benchmarking {len(test_prompts)} prompts × {iterations_per_prompt} iterations...[/bold green]")
        for p_idx, prompt in enumerate(test_prompts):
            inputs = _to_device(tokenizer(prompt, return_tensors="pt"))
            prompt_len = inputs["input_ids"].shape[1]

            for it in range(iterations_per_prompt):
                if target_device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()

                t0 = time.perf_counter()
                with torch.no_grad():
                    # Measure TTFT (generate 1 token)
                    _ = model.generate(**inputs, max_new_tokens=1, pad_token_id=tokenizer.eos_token_id)
                if target_device == "cuda":
                    torch.cuda.synchronize()
                t_first = time.perf_counter()
                ttft_ms = round((t_first - t0) * 1000, 2)

                # Generate remaining tokens
                if target_device == "cuda":
                    torch.cuda.synchronize()
                t_start_full = time.perf_counter()
                with torch.no_grad():
                    out_full = model.generate(**inputs, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.eos_token_id)
                if target_device == "cuda":
                    torch.cuda.synchronize()
                t_end_full = time.perf_counter()

                total_time = t_end_full - t_start_full
                gen_ids = out_full[0][prompt_len:]
                completion_len = len(gen_ids) if hasattr(gen_ids, "__len__") else 0
                tok_sec = round(completion_len / max(total_time, 1e-4), 1)
                total_latency_ms = round(total_time * 1000, 2)

                peak_vram = 0.0
                if target_device == "cuda":
                    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)

                run_metrics.append(BenchmarkRunMetrics(
                    prompt_len=prompt_len,
                    completion_len=completion_len,
                    ttft_ms=ttft_ms,
                    total_latency_ms=total_latency_ms,
                    tokens_sec=tok_sec,
                    peak_vram_mb=peak_vram
                ))

        # Calculate percentile distributions
        latencies = [r.total_latency_ms for r in run_metrics]
        ttfts = [r.ttft_ms for r in run_metrics]
        tokens_secs = [r.tokens_sec for r in run_metrics]

        report = BenchmarkReport(
            model_name=self.base_model_name,
            is_cultivated=is_cultivated,
            device=target_device,
            total_runs=len(run_metrics),
            mean_ttft_ms=round(float(np.mean(ttfts)), 1) if ttfts else 0.0,
            p50_latency_ms=round(float(np.percentile(latencies, 50)), 1) if latencies else 0.0,
            p90_latency_ms=round(float(np.percentile(latencies, 90)), 1) if latencies else 0.0,
            p95_latency_ms=round(float(np.percentile(latencies, 95)), 1) if latencies else 0.0,
            p99_latency_ms=round(float(np.percentile(latencies, 99)), 1) if latencies else 0.0,
            mean_tokens_sec=round(float(np.mean(tokens_secs)), 1) if tokens_secs else 0.0,
            peak_vram_mb=max((r.peak_vram_mb for r in run_metrics), default=0.0),
            runs=run_metrics
        )

        return report


def render_benchmark_table(report: BenchmarkReport):
    """Renders a beautiful rich summary table of benchmark results."""
    table = Table(
        title=f"📊 Empirical Benchmark Telemetry: {report.model_name.split('/')[-1]} ({'Cultivated' if report.is_cultivated else 'Raw Base'})",
        border_style="green",
        header_style="bold green"
    )
    table.add_column("Metric", style="bold white", width=28)
    table.add_column("Measured Value", style="bold cyan", width=24)
    table.add_column("Unit / Significance", style="dim", width=30)

    table.add_row("Execution Silicon", report.device.upper(), "Hardware accelerator")
    table.add_row("Sample Iterations", str(report.total_runs), "Total benchmark runs")
    table.add_row("Mean TTFT", f"{report.mean_ttft_ms:.1f} ms", "Time To First Token latency")
    table.add_row("Median Latency (p50)", f"{report.p50_latency_ms:.1f} ms", "Typical completion latency")
    table.add_row("p90 Latency", f"{report.p90_latency_ms:.1f} ms", "90th percentile ceiling")
    table.add_row("p95 Latency", f"{report.p95_latency_ms:.1f} ms", "95th percentile ceiling")
    table.add_row("p99 Tail Latency", f"{report.p99_latency_ms:.1f} ms", "Worst-case tail latency")
    table.add_row("Mean Throughput", f"{report.mean_tokens_sec:.1f} tok/s", "Token generation throughput")
    table.add_row("Peak Memory Footprint", f"{report.peak_vram_mb:.0f} MB", "Max VRAM allocated during run")

    console.print(table)
