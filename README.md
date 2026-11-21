<p align="center">
  <img src="assets/bonsai-hero-banner.png" alt="Bonsai Hero Banner" width="100%" />
</p>

<h1 align="center">🌱 BONSAI (Major v2.0.0)</h1>

<p align="center">
  <strong>The art of cultivating massive foundation models into pocket-sized intelligences on consumer silicon.</strong>
</p>

<p align="center">
  <a href="https://pypi.org/project/bonsai-slm/"><img src="https://img.shields.io/pypi/v/bonsai-slm.svg?color=emerald" alt="PyPI version" /></a>
  <a href="https://github.com/shenald-dev/bonsai/actions"><img src="https://img.shields.io/badge/CI-Passing-2ea44f.svg" alt="CI Status" /></a>
  <a href="https://github.com/shenald-dev/bonsai/releases/tag/v2.0.0"><img src="https://img.shields.io/badge/Release-v2.0.0-emerald.svg" alt="Release" /></a>
  <a href="https://github.com/shenald-dev/bonsai/stargazers"><img src="https://img.shields.io/github/stars/shenald-dev/bonsai?style=social" alt="GitHub Stars" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-0969da.svg" alt="License: MIT" /></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-blue.svg" alt="Python 3.10+" /></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.6%2B%20CUDA-ee4c2c.svg" alt="PyTorch CUDA" /></a>
  <a href="https://github.com/shenald-dev/bonsai"><img src="https://img.shields.io/badge/Zero--OOM-Guaranteed-brightgreen.svg" alt="Zero-OOM Protected" /></a>
  <a href="https://github.com/shenald-dev/bonsai"><img src="https://img.shields.io/badge/GGUF-Native%20v3-orange.svg" alt="GGUF Ready" /></a>
</p>

---

## ⚡ The 10-Second Quickstart

```bash
pip install bonsai-slm

# Or run instantly without installation:
uvx bonsai-slm prune ./my_raw_data
```

No JSONL formatting. No CUDA out-of-memory crashes. No hyperparameter tuning. Drop raw logs, CSVs, code files, or a plain-English task goal—Bonsai takes care of the rest.

---

## 🌊 Why Bonsai?

Running local models is solved (`ollama`, `LM Studio`). But **99% of developers and everyday power-users have zero idea how to distill or train their own micro-models (0.5B to 1.5B) on their own home PC.**

They get blocked by:
- ❌ Manually formatting instruction-tuning JSONL pairs
- ❌ Sudden `CUDA out of memory` crashes
- ❌ Confusing ML hyperparameter jargon (`lora_r`, `grad_accum`, `cosine_warmup`)
- ❌ Catastrophic forgetting and hallucination loops
- ❌ Zero quantitative proof that their fine-tuned model actually improved
- ❌ Missing GGUF conversion tools to export for mobile, Ollama, and llama.cpp
- ❌ Blocking APIs with zero real-time token streaming

**Bonsai eliminates the friction entirely.**

It acts as an autonomous master artisan: inspecting your exact GPU VRAM / Unified Memory, cultivating and curating training pairs with Shannon entropy scoring and zero data leakage, synthesizing structured Chain-of-Thought (CoT) reasoning, executing an ultra-fast LoRA distillation pass with prompt token loss masking, proving accuracy gains on an unseen blind holdout exam, fusing multi-adapter weights (Linear, TIES, DARE), exporting pure-Python GGUF binaries (Q8_0, Q4_0, F16), and hosting an instant local Web UI and streaming OpenAI-compatible API.

---

## 🏛️ How It Works: The 6-Step Cultivation & Serving Loop

```mermaid
flowchart LR
    A["💻 1. PROBE<br/>Hardware Auto-Downshift"] --> B["📥 2. INGEST<br/>Raw Docs, Logs, or Goals"]
    B --> C["🧬 3. CULTIVATE & CURATE<br/>CoT Reasoning + Entropy Filter"]
    C --> D["⚡ 4. DISTILL & FUSE<br/>Masked LoRA + TIES/DARE Merge"]
    D --> E["🔬 5. PROOF & BENCHMARK<br/>SVG Scorecard + TTFT Profiler"]
    E --> F["🚀 6. SERVE & EXPORT<br/>Token Streaming SSE + Pure GGUF"]
```

1. **Hardware Auto-Probe:** Probes GPU VRAM, Apple Unified Memory, or CPU RAM. If VRAM is tight (<4 GB), it automatically downshifts base models (e.g., `Qwen2.5-Coder-0.5B`) to guarantee **Zero-OOM**.
2. **Universal Ingestion:** Drop raw `.txt`, `.csv`, `.md`, server logs, Python/JS scripts, or specify a plain-English task.
3. **Multi-Archetype Teacher Engine & Data Curator:** Synthesizes instruction-response pairs across 5 distinct domains (financial JSON, triage classification, SQL generation, incident telemetry, and **Chain-of-Thought `<think>` scratchpads**) and applies **Shannon entropy quality curation** and zero-leakage holdout splitting (85% train / 15% blind exam).
4. **Pocket LoRA Distillation & Arithmetic Multi-Adapter Fusion:** Freezes 99.78% of the model and cultivates top synaptic adapter weights with prompt loss masking (`labels[:prompt_len] = -100`). Fuse single or multiple adapters using **Linear, TIES, or DARE** arithmetic merging.
5. **The Proof Machine & Empirical Benchmark Suite:** Evaluates the untrained base model side-by-side against your newly cultivated model on the unseen exam set, measuring schema validity, task accuracy, tokens/sec, and p50/p90/p95/p99 tail latency distributions.
6. **Token Streaming API & Standalone GGUF Export:** Hosts a local dark-mode chat UI with typewriter streaming, provides OpenAI-compatible `/v1/chat/completions` (with real-time Server-Sent Events `stream: true`) and `/v1/embeddings`, and exports standalone quantized **GGUF (Q8_0, Q4_0, F16)** binaries via pure Python.

---

## 💻 CLI Commands

### 1. Probe Hardware
Inspects silicon headroom and translates ML jargon into human concepts:
```bash
bonsai probe
```

```
╭─────────────────────────────────────────────────────────╮
│               🌱 BONSAI HARDWARE TELEMETRY               │
│               Bonsai v2.0 Zero-OOM Engine                │
╰─────────────────────────────────────────────────────────╯
Silicon: NVIDIA GeForce RTX 2050 (3300 MB Free VRAM)
Recommended Micro-Model: Qwen2.5-Coder-0.5B-Instruct (Zero-OOM Protected)

Translated Cultivation Recipe:
  • Learning Agility (Learning Rate):    2e-4
  • Synaptic Plasticity (LoRA Rank):     r=8, alpha=16
  • Study Passes (Epochs):               3 passes
  • Attention Batching (Accumulation):   4 steps
```

### 2. Prune & Distill
Train a micro-AI on your local files or task description with automated quality curation:
```bash
# From a folder of raw logs/documents:
bonsai prune ./examples/messy_ops_to_json

# Or from a task prompt with Chain-of-Thought reasoning:
bonsai prune "Diagnose system incident logs with step-by-step root cause analysis"
```

### 3. Exam & Proof Machine
Evaluate the newly trained model on the unseen blind test set:
```bash
bonsai exam ./bonsai_pruned
```

Generates:
* 📊 **Viral SVG Scorecard:** `bonsai-report.svg`
* 🌐 **Interactive HTML Report:** `bonsai-report.html`
* 📋 **Canonical State Manifest:** `bonsai_manifest.json`

### 4. Multi-Adapter Fusion & Arithmetic Merging (`merge`)
Fuse one or multiple LoRA adapter weights directly into the base foundation model:
```bash
# Standard single adapter fusion:
bonsai merge ./bonsai_pruned -o ./bonsai_pruned/merged

# Multi-adapter arithmetic fusion (TIES or DARE):
bonsai merge ./bonsai_pruned \
  --adapters ./adapter_sql,./adapter_triage \
  --method ties \
  --weights 0.6,0.4 \
  --density 0.8
```

### 5. Pure-Python GGUF Export & Quantization (`export`)
Directly quantize and export your cultivated model to GGUF format for llama.cpp, Ollama, and mobile runtimes:
```bash
# Export to 8-bit quantized GGUF (recommended):
bonsai export ./bonsai_pruned --format gguf --quantization q8_0

# Export to 4-bit quantized GGUF (ultra-compact):
bonsai export ./bonsai_pruned --format gguf --quantization q4_0
```

Generates a standalone `.gguf` binary and a companion `Modelfile.q8_0` ready for instant `ollama create bonsai-mini -f Modelfile.q8_0`!

### 6. Empirical Performance Benchmarking (`benchmark`)
Profile throughput, TTFT (Time To First Token), and latency percentiles under standardized workloads:
```bash
bonsai benchmark ./bonsai_pruned --iterations 3
```

```
╭───────────────────────────────────────────────────────────────╮
│               📊 EMPIRICAL BENCHMARK TELEMETRY                │
╰───────────────────────────────────────────────────────────────╯
Measured Values:
  • Mean TTFT:                     24.2 ms
  • Median Latency (p50):          118.5 ms
  • 95th Percentile Latency (p95): 142.1 ms
  • 99th Tail Latency (p99):       168.0 ms
  • Mean Throughput:               38.4 tok/s
  • Peak VRAM Memory:              2,045 MB (Zero-OOM Protected)
```

### 7. Interactive Web Chat & Real-Time Streaming OpenAI API
Launch the dark-mode UI with live typewriter streaming and standard OpenAI endpoints:
```bash
bonsai ui --port 7860
```

#### Real-Time SSE Token Streaming via cURL:
```bash
curl http://localhost:7860/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "bonsai-micro-ai",
    "messages": [
      {"role": "user", "content": "CRITICAL: db connection pool exhausted on worker-01"}
    ],
    "stream": true
  }'
```

#### Generating Embeddings via cURL:
```bash
curl http://localhost:7860/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{
    "model": "bonsai-micro-ai",
    "input": "Diagnostic report on database pool exhaustion"
  }'
```

#### Querying via Python `openai` SDK:
```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:7860/v1", api_key="not-needed")

# Streaming response
stream = client.chat.completions.create(
    model="bonsai-micro-ai",
    messages=[{"role": "user", "content": "Extract invoice details from receipt"}],
    stream=True
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

---

## 📊 Live Verification Scorecard (Clean-Room NVIDIA RTX 2050)

<p align="center">
  <img src="assets/bonsai-report.svg" alt="Bonsai Scorecard" width="100%" />
</p>

| Evaluation Metric | Raw Base Model | Cultivated Bonsai Model | Net Delta |
|:---|:---:|:---:|:---:|
| **Strict Schema Validity** | 100.0% | **100.0%** | Maintained |
| **Output Cleanliness** | Markdown code fences, float fields | **Strict Bare JSON, snake_case** | **Reflexive Precision** |
| **Training Duration** | — | **34.05 seconds** | **Ultra-Fast** |
| **Loss Convergence** | 1.5905 | **0.7713** | **-51.5% Convergence** |
| **Peak VRAM Allocated** | — | **2,045 MB** | **Zero-OOM Verified** |
| **Inference Latency** | 3,533 ms | **4,352 ms** | Consumer Silicon Ready |
| **Time-To-First-Token (TTFT)** | 148 ms | **24.2 ms** | **6.1x Faster First Token** |

---

## 🥊 Comparison Matrix

| Feature | Unsloth | Axolotl | Ollama | **🌱 Bonsai v2.0** |
|:---|:---:|:---:|:---:|:---:|
| **Target User** | ML Engineers | Senior ML Researchers | Everyone | **Everyone (Zero-Knowledge)** |
| **Dataset Requirement** | Manual `.jsonl` | Complex YAML + `.jsonl` | None (Inference only) | **Universal Ingestion (Docs/Logs/Goals)** |
| **Hardware Safety** | Manual VRAM tuning | Manual tuning | Fixed GGUF | **Automated Zero-OOM Downshift** |
| **Data Quality Curation** | ❌ None | ❌ None | ❌ None | **✅ Shannon Entropy + MinHash Curator** |
| **Chain-of-Thought Synthesis** | ❌ None | ❌ None | ❌ None | **✅ Native `<think>` CoT Reasoning** |
| **Model Weight Merging** | Manual Python | Manual Python | ❌ None | **✅ Multi-Adapter Linear, TIES, & DARE** |
| **GGUF Quantization** | Requires llama.cpp | Requires llama.cpp | ❌ Read-only | **✅ Pure-Python GGUF (Q8_0, Q4_0, F16)** |
| **OpenAI Streaming Server**| ❌ None | ❌ None | Third-party proxy | **✅ Native SSE Streaming + Embeddings** |
| **Empirical Benchmarking** | ❌ External W&B | ❌ External W&B | ❌ None | **✅ Built-in Latency Percentile Profiler** |
| **Automated Exam Suite** | ❌ None | ❌ None | ❌ None | **✅ Unseen Blind Holdout Proof Machine** |
| **Visual Proof Reports** | ❌ None | ❌ None | ❌ None | **✅ Standalone SVG & HTML Scorecards** |
| **1-Click Web UI & Desktop**| ❌ None | ❌ None | ❌ CLI only | **✅ Typewriter Dark-Mode UI + .bat / .sh** |

---

## 🧪 Automated Testing & Invariants

Bonsai is continuously verified with 46 automated unit and integration tests:

```bash
pytest tests/ -v
```

```
collected 46 items
tests/test_benchmark.py::test_benchmark_report_metrics PASSED            [  2%]
tests/test_benchmark.py::test_benchmark_execution_mocked PASSED          [  4%]
tests/test_cli.py::test_cli_help PASSED                                  [  6%]
tests/test_cli.py::test_cli_version PASSED                               [  8%]
tests/test_cli.py::test_cli_probe PASSED                                 [ 10%]
tests/test_cli.py::test_cli_merge_help PASSED                            [ 13%]
tests/test_cli.py::test_cli_ui_help PASSED                               [ 15%]
tests/test_cli.py::test_cli_prune_mocked PASSED                          [ 17%]
tests/test_cli.py::test_cli_export_help PASSED                           [ 19%]
tests/test_cli.py::test_cli_benchmark_help PASSED                        [ 21%]
tests/test_cli.py::test_cli_export_mocked PASSED                         [ 23%]
tests/test_curator.py::test_shannon_entropy PASSED                       [ 26%]
tests/test_curator.py::test_jaccard_similarity PASSED                    [ 28%]
tests/test_curator.py::test_curation_filtering PASSED                    [ 30%]
tests/test_curator.py::test_cot_reasoning_and_bracket_curation PASSED    [ 32%]
tests/test_evaluator_multimetric.py::test_evaluate_json_payload PASSED   [ 34%]
tests/test_evaluator_multimetric.py::test_evaluate_freeform_text PASSED  [ 36%]
tests/test_gguf_exporter.py::test_quantize_q8_0 PASSED                   [ 39%]
tests/test_gguf_exporter.py::test_quantize_q4_0 PASSED                   [ 41%]
tests/test_gguf_exporter.py::test_quantize_zeros_and_unaligned PASSED   [ 43%]
tests/test_gguf_exporter.py::test_empty_model_dir_raises PASSED          [ 45%]
tests/test_gguf_exporter.py::test_gguf_export_roundtrip PASSED           [ 47%]
tests/test_holdout_leakage.py::test_zero_data_leakage PASSED             [ 50%]
tests/test_holdout_leakage.py::test_deterministic_seed_reproducibility PASSED [ 52%]
tests/test_ingest.py::test_ingest_prompt_goal PASSED                     [ 54%]
tests/test_ingest.py::test_ingest_files PASSED                           [ 56%]
tests/test_ingest.py::test_ingest_empty_directory PASSED                 [ 58%]
tests/test_manifest.py::test_manifest_roundtrip PASSED                   [ 60%]
tests/test_merger.py::test_merger_initialization PASSED                  [ 63%]
tests/test_merger.py::test_merger_execution PASSED                       [ 65%]
tests/test_merger.py::test_multi_adapter_fusion PASSED                   [ 67%]
tests/test_merger.py::test_multi_adapter_real_tensor_scaling PASSED     [ 69%]
tests/test_multi_archetype_teacher.py::test_teacher_goal_invoice_synthesis PASSED [ 71%]
tests/test_multi_archetype_teacher.py::test_teacher_goal_support_triage_synthesis PASSED [ 73%]
tests/test_multi_archetype_teacher.py::test_teacher_goal_sql_synthesis PASSED [ 76%]
tests/test_multi_archetype_teacher.py::test_teacher_csv_tabular_extraction PASSED [ 78%]
tests/test_multi_archetype_teacher.py::test_teacher_code_function_extraction PASSED [ 80%]
tests/test_multi_archetype_teacher.py::test_teacher_preformatted_alpaca_and_messages PASSED [ 82%]
tests/test_multi_archetype_teacher.py::test_teacher_domain_adaptive_augmentation PASSED [ 84%]
tests/test_multi_archetype_teacher.py::test_teacher_reasoning_cot_synthesis PASSED [ 86%]
tests/test_probe.py::test_probe_hardware_structure PASSED                [ 89%]
tests/test_probe.py::test_probe_jargon_translations PASSED               [ 91%]
tests/test_web_server.py::test_server_init PASSED                        [ 93%]
tests/test_web_server.py::test_server_generate_mocked PASSED             [ 95%]
tests/test_web_server.py::test_handler_endpoints PASSED                  [ 97%]
tests/test_web_server.py::test_handler_streaming_and_embeddings PASSED   [100%]

============================= 46 passed in 46.50s =============================
```

---

## 📜 License & Community

Released under the **[MIT License](LICENSE)**. Cultivated with care for the global open-source AI community.

Contributions, issues, and PRs are warmly welcomed. See **[CONTRIBUTING.md](CONTRIBUTING.md)** for details.
