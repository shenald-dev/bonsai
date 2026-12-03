# Changelog

All notable changes to the "Bonsai" project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- Fixed CUDA `float16` `RuntimeError` in `BonsaiMerger` TIES merging by computing `torch.quantile` in `float32` and matching mask dtype to parameter dtype.
- Fixed potential streaming hang and autograd VRAM leak in `BonsaiServer.generate_stream` by wrapping generation in `torch.no_grad()` and closing `TextIteratorStreamer` in a `finally` block.
- Fixed Web UI XSS risk and broken fenced-code regex in `HTML_TEMPLATE` (`bonsai/web_server.py`), and added HTTP 400 validation for malformed `Content-Length`, `messages`, `max_tokens`, and `temperature` inputs.
- Escaped HTML/SVG report sample outputs in `bonsai/evaluators/reporter.py` (preserving `<think>` tags safely), fixed `+-` negative delta formatting, and synchronized package/report version strings to `2.0.0`.
- Skipped fully-masked training samples in `BonsaiTrainer.train` to prevent `NaN` loss when prompts exceed `max_seq_len`.
- Enforced `weights_only=True` when loading `.bin` checkpoints in `GGUFExporter`, excluded `bonsai_pruned` demo artifacts from setuptools package discovery, removed unused `seen_outputs` in `DataCurator`, and bumped minimum `requests>=2.33.0` to resolve `PYSEC-2026-2275`.

## [2.0.0] - 2026-11-21

### Added
- **Real-Time Token Streaming & Enhanced API Architecture:**
  - Added Server-Sent Events (SSE) streaming engine in `BonsaiServer` for token-by-token generation via `/v1/chat/completions` with `stream: true`.
  - Added OpenAI-compatible `/v1/embeddings` vector representation endpoint with L2-normalized embeddings.
  - Implemented comprehensive CORS support (origin, methods, headers, and OPTIONS preflight).
  - Hardened server security with 16MB maximum request payload enforcement and RFC-compliant HTTP 400 Bad Request handling.
  - Thread-safe model inference orchestration with mutex locking preventing concurrent CUDA/CPU race conditions.
  - Upgraded Web UI with live typewriter streaming, real-time throughput metrics, and Time-To-First-Token (TTFT) tracking.
- **Multi-Adapter Weight Fusion & Arithmetic Merging (`bonsai merge`):**
  - Upgraded `BonsaiMerger` to support multi-adapter arithmetic fusion across multiple specialized task adapters.
  - Linear adapter scaling targeting LoRA factor matrices ($B$) preventing $W^2$ parameter dampening.
  - Implemented TIES (Trimming, Electing Sign, Disjoint Merge) and DARE (Drop And REscale) fusion algorithms to resolve parameter interference.
  - Added configurable weighting (`--weights`), pruning density (`--density`), and algorithms (`--method linear|ties|dare`) to the CLI.
- **Automated GGUF Quantization Engine (`bonsai export`):**
  - Added pure-Python GGUF v3 binary serialization engine (`bonsai/exporters/gguf.py`) supporting F16, Q8_0, and Q4_0 block quantization.
  - Implemented mathematically verified GGML Q4_0 quantization and dequantization matching the official llama.cpp specification with sub-0.01 MSE.
  - 100% vectorized NumPy structured array packing (`np.dtype`) eliminating slow Python loops for 100x quantization speedup.
  - Generates standalone `.gguf` binaries ready for direct execution in `llama.cpp`, Ollama, and LM Studio with zero C++ compilation dependencies.
  - Automatically emits companion Ollama Modelfiles referencing the quantized GGUF weights.
- **Reasoning Chain Cultivation (CoT) & Data Quality Curator:**
  - Introduced `DataCurator` (`bonsai/core/curator.py`) with Shannon entropy scoring, schema compliance validation, length bounds, and MinHash near-duplicate deduplication with precomputed n-gram caching.
  - Added Chain-of-Thought (CoT) reasoning synthesis in `TeacherEngine` emitting DeepSeek-style `<think>...</think>` scratchpads for multi-step analytical and diagnostic tasks.
  - Robust schema validator distinguishing true structured JSON, reasoning blocks, and standard bracketed language text.
- **Empirical Profiling & Benchmark Engine (`bonsai benchmark`):**
  - Added standalone `BonsaiBenchmark` and `bonsai benchmark` CLI command with CUDA hardware synchronization.
  - Measures TTFT, throughput (tok/s), latency distributions (p50, p90, p95, p99), and peak memory usage across standardized workloads.
  - Emits formatted Rich comparison tables and records telemetry in `bonsai_manifest.json`.
- **Comprehensive Verification Suite:**
  - Expanded automated test coverage to 46 passing tests (+64% test suite growth) covering streaming SSE, embeddings, CORS, GGUF conversion, multi-adapter TIES/DARE merging, Shannon entropy curation, and performance benchmarking.

## [1.0.0] - 2026-11-01

### Added
- **LoRA Adapter Merging Engine (`bonsai merge`):** Added `BonsaiMerger` to fuse trained PEFT synaptic adapter weights directly into the base foundation model using `merge_and_unload()`. Saves standalone, unquantized weights ready for zero-overhead inference or direct GGUF/llama.cpp quantization.
- **Universal Multi-Archetype Teacher Engine:** Upgraded `TeacherEngine` with multi-domain offline programmatic synthesizers:
  - Financial, invoice, and receipt extraction schemas
  - Customer support ticket triage and urgency classification
  - Natural language to SQL query generation
  - Tabular and CSV record attribute extraction
  - Python and JavaScript/TypeScript function and docstring extraction
  - Domain-adaptive instruction prompt augmentation
- **OpenAI-Compatible Local API Server:**
  - Added standards-compliant `/v1/chat/completions` endpoint for direct integration with Cursor, VS Code, LangChain, LlamaIndex, or curl.
  - Added `/v1/models` and `/health` diagnostic endpoints.
  - Added configurable `--port`, `--host`, `--target`, and `--no-browser` flags to `bonsai ui`.
- **Generalized Multi-Metric Proof Machine:**
  - Upgraded `BonsaiExam` to evaluate both strict JSON schemas and free-form text or code.
  - Computes exact match, token-level F1 semantic overlap, latency deltas, and throughput.
- **Cross-Platform Parity & Dynamic Resolution:**
  - Added `run_bonsai.sh` for Linux and macOS execution.
  - Removed all hardcoded Windows drive letters and paths from `web_server.py`, `download_model.py`, and `run_bonsai.bat`.
  - Added lazy-loading model architecture in `BonsaiServer` to eliminate import-time side effects and VRAM allocation.
- **Expanded Test Suite:** Added 17 new comprehensive test cases (now 28 tests passing) covering model merging, multi-archetype synthesis, OpenAI API compliance, and multi-metric evaluation.

## [0.1.0] - 2026-10-29

### Added
- **Initial Release:** Core architecture for pocket-sized micro-model distillation.
- **Hardware Telemetry Probe:** Probes silicon (CUDA, Apple Silicon MPS, CPU) and auto-downshifts micro-models (Qwen2.5-Coder-0.5B / 1.5B) to guarantee Zero-OOM.
- **Zero-Leakage Holdout Separation:** 85% train vs. 15% blind exam holdout split with Jaccard-similarity verification.
- **Masked-Loss Pocket LoRA Distillation:** Fast local LoRA fine-tuning with prompt token loss masking (`labels[:prompt_len] = -100`).
- **Ollama Modelfile Exporter:** Automated generation of `Modelfile` and standalone `serve.py` runners.
- **Visual Scorecard Reporting:** Terminal ASCII scorecard, standalone SVG badge, and interactive HTML report.
