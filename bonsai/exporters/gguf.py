"""
Pure-Python GGUF Conversion and Quantization Engine for Bonsai.
Produces standalone GGUF v3 binaries (F16, Q8_0, Q4_0) ready for llama.cpp, Ollama, and LM Studio.
"""

import io
import json
import math
import struct
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np
from rich.console import Console

console = Console(force_terminal=True, legacy_windows=False)

# GGUF Magic & Version Constants
GGUF_MAGIC = 0x46554747  # "GGUF" in little-endian ASCII
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF Value Types Enum
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

# GGML Tensor Types
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8

# Mapping string name to GGML type ID
QUANTIZATION_TYPES = {
    "f32": (GGML_TYPE_F32, 0),
    "f16": (GGML_TYPE_F16, 1),
    "q8_0": (GGML_TYPE_Q8_0, 7),
    "q4_0": (GGML_TYPE_Q4_0, 2),
}


class GGUFWriter:
    """Writes GGUF v3 binary format files."""

    def __init__(self, f: io.BufferedWriter):
        self.f = f
        self.metadata: List[Tuple[str, int, Any]] = []
        self.tensors: List[Dict[str, Any]] = []

    def add_uint32(self, key: str, val: int):
        self.metadata.append((key, GGUF_TYPE_UINT32, int(val)))

    def add_int32(self, key: str, val: int):
        self.metadata.append((key, GGUF_TYPE_INT32, int(val)))

    def add_uint64(self, key: str, val: int):
        self.metadata.append((key, GGUF_TYPE_UINT64, int(val)))

    def add_float32(self, key: str, val: float):
        self.metadata.append((key, GGUF_TYPE_FLOAT32, float(val)))

    def add_string(self, key: str, val: str):
        self.metadata.append((key, GGUF_TYPE_STRING, str(val)))

    def add_bool(self, key: str, val: bool):
        self.metadata.append((key, GGUF_TYPE_BOOL, bool(val)))

    def add_string_array(self, key: str, val: List[str]):
        self.metadata.append((key, GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, val)))

    def add_tensor_info(self, name: str, shape: Tuple[int, ...], ggml_type: int, raw_bytes: bytes):
        self.tensors.append({
            "name": name,
            "shape": shape,
            "type": ggml_type,
            "data": raw_bytes
        })

    def _write_string(self, s: str):
        encoded = s.encode("utf-8")
        self.f.write(struct.pack("<Q", len(encoded)))
        self.f.write(encoded)

    def _write_value(self, val_type: int, val: Any):
        if val_type == GGUF_TYPE_UINT8:
            self.f.write(struct.pack("<B", val))
        elif val_type == GGUF_TYPE_INT8:
            self.f.write(struct.pack("<b", val))
        elif val_type == GGUF_TYPE_UINT16:
            self.f.write(struct.pack("<H", val))
        elif val_type == GGUF_TYPE_INT16:
            self.f.write(struct.pack("<h", val))
        elif val_type == GGUF_TYPE_UINT32:
            self.f.write(struct.pack("<I", val))
        elif val_type == GGUF_TYPE_INT32:
            self.f.write(struct.pack("<i", val))
        elif val_type == GGUF_TYPE_FLOAT32:
            self.f.write(struct.pack("<f", val))
        elif val_type == GGUF_TYPE_BOOL:
            self.f.write(struct.pack("<?", val))
        elif val_type == GGUF_TYPE_STRING:
            self._write_string(val)
        elif val_type == GGUF_TYPE_UINT64:
            self.f.write(struct.pack("<Q", val))
        elif val_type == GGUF_TYPE_INT64:
            self.f.write(struct.pack("<q", val))
        elif val_type == GGUF_TYPE_FLOAT64:
            self.f.write(struct.pack("<d", val))
        elif val_type == GGUF_TYPE_ARRAY:
            elem_type, arr = val
            self.f.write(struct.pack("<I", elem_type))
            self.f.write(struct.pack("<Q", len(arr)))
            for item in arr:
                self._write_value(elem_type, item)

    def write_header_and_metadata(self):
        # 1. Magic, Version, Tensor Count, KV Count
        self.f.write(struct.pack("<I", GGUF_MAGIC))
        self.f.write(struct.pack("<I", GGUF_VERSION))
        self.f.write(struct.pack("<Q", len(self.tensors)))
        self.f.write(struct.pack("<Q", len(self.metadata)))

        # 2. Key-Value pairs
        for key, val_type, val in self.metadata:
            self._write_string(key)
            self.f.write(struct.pack("<I", val_type))
            self._write_value(val_type, val)

    def write_tensors(self):
        # Compute tensor offsets
        # First calculate header size after writing tensor info table
        tensor_info_pos = self.f.tell()
        
        # We need to know where the data section begins, aligned to 32 bytes
        # Calculate tensor info header size
        info_bytes = io.BytesIO()
        for t in self.tensors:
            enc_name = t["name"].encode("utf-8")
            info_bytes.write(struct.pack("<Q", len(enc_name)))
            info_bytes.write(enc_name)
            
            # Dimensions (n_dims followed by dims in reverse order per GGUF spec)
            shape = t["shape"]
            info_bytes.write(struct.pack("<I", len(shape)))
            for dim in reversed(shape):
                info_bytes.write(struct.pack("<Q", dim))
                
            info_bytes.write(struct.pack("<I", t["type"]))
            info_bytes.write(struct.pack("<Q", 0))  # Placeholder offset

        info_data = info_bytes.getvalue()
        raw_header_end = tensor_info_pos + len(info_data)
        data_start_offset = math.ceil(raw_header_end / GGUF_DEFAULT_ALIGNMENT) * GGUF_DEFAULT_ALIGNMENT
        padding_needed = data_start_offset - raw_header_end

        # Now write actual tensor info table with exact relative offsets from data_start_offset
        current_data_offset = 0
        for t in self.tensors:
            self._write_string(t["name"])
            shape = t["shape"]
            self.f.write(struct.pack("<I", len(shape)))
            for dim in reversed(shape):
                self.f.write(struct.pack("<Q", dim))
            self.f.write(struct.pack("<I", t["type"]))
            self.f.write(struct.pack("<Q", current_data_offset))
            
            # Align next tensor data to 32 bytes
            d_len = len(t["data"])
            padded_len = math.ceil(d_len / GGUF_DEFAULT_ALIGNMENT) * GGUF_DEFAULT_ALIGNMENT
            current_data_offset += padded_len

        # Pad up to data_start_offset
        if padding_needed > 0:
            self.f.write(b"\x00" * padding_needed)

        # Write tensor payload bytes
        for t in self.tensors:
            self.f.write(t["data"])
            pad = (math.ceil(len(t["data"]) / GGUF_DEFAULT_ALIGNMENT) * GGUF_DEFAULT_ALIGNMENT) - len(t["data"])
            if pad > 0:
                self.f.write(b"\x00" * pad)


def quantize_to_q8_0(arr: np.ndarray) -> bytes:
    """
    Quantizes a float32 / float16 numpy array to GGML Q8_0 format.
    Block size: 32 elements.
    Block structure: float16 scale `d`, followed by 32 int8 values.
    Total block size: 2 bytes (f16) + 32 bytes = 34 bytes per 32 weights.
    Vectorized with NumPy structured arrays for zero-loop performance.
    """
    flat = arr.astype(np.float32).flatten()
    remainder = len(flat) % 32
    if remainder != 0:
        pad_size = 32 - remainder
        flat = np.pad(flat, (0, pad_size), mode="constant")

    n_blocks = len(flat) // 32
    blocks = flat.reshape(n_blocks, 32)

    # Compute scales per block: max(abs(x)) / 127.0
    max_vals = np.max(np.abs(blocks), axis=1)
    scales = max_vals / 127.0
    scales = np.where(scales == 0, 1e-8, scales)

    # Quantize to int8
    quantized_blocks = np.clip(np.round(blocks / scales[:, None]), -128, 127).astype(np.int8)
    scales_f16 = scales.astype(np.float16)

    # Vectorized binary block construction (34 bytes per block)
    dt = np.dtype([("d", np.float16), ("qs", np.int8, (32,))])
    arr_out = np.empty(n_blocks, dtype=dt)
    arr_out["d"] = scales_f16
    arr_out["qs"] = quantized_blocks

    return arr_out.tobytes()


def dequantize_q8_0(raw_bytes: bytes) -> np.ndarray:
    """
    Dequantizes GGML Q8_0 bytes back to float32 according to GGML specification:
    x[j] = d * qs[j]
    """
    dt = np.dtype([("d", np.float16), ("qs", np.int8, (32,))])
    blocks = np.frombuffer(raw_bytes, dtype=dt)
    scales = blocks["d"].astype(np.float32)
    qs = blocks["qs"].astype(np.float32)
    reconstructed = qs * scales[:, None]
    return reconstructed.flatten()


def quantize_to_q4_0(arr: np.ndarray) -> bytes:
    """
    Quantizes a float32 numpy array to GGML Q4_0 format according to the official GGML spec.
    Block size: 32 elements.
    Block structure: float16 scale `d`, followed by 16 bytes (each storing two 4-bit nibbles).
    Total block size: 2 bytes (f16) + 16 bytes = 18 bytes per 32 weights.

    GGML Reference Spec:
      d = max_abs_val_with_sign / -8.0
      id = 1.0 / d
      xi0 = clamp(round(x[j] * id + 8.5), 0, 15)  for j in 0..15
      xi1 = clamp(round(x[j+16] * id + 8.5), 0, 15) for j in 0..15
      qs[j] = xi0 | (xi1 << 4)
    """
    flat = arr.astype(np.float32).flatten()
    remainder = len(flat) % 32
    if remainder != 0:
        pad_size = 32 - remainder
        flat = np.pad(flat, (0, pad_size), mode="constant")

    n_blocks = len(flat) // 32
    blocks = flat.reshape(n_blocks, 32)

    abs_b = np.abs(blocks)
    max_idx = np.argmax(abs_b, axis=1)
    val_max = blocks[np.arange(n_blocks), max_idx]

    d = np.where(val_max == 0, 0.0, val_max / -8.0)
    d_f16 = d.astype(np.float16)
    d_float = d_f16.astype(np.float32)
    safe_d = np.where(d_float == 0, 1.0, d_float)
    id_val = np.where(d_float == 0, 0.0, 1.0 / safe_d)

    x0 = blocks[:, :16] * id_val[:, None]
    x1 = blocks[:, 16:] * id_val[:, None]

    xi0 = np.clip(np.floor(x0 + 8.5), 0, 15).astype(np.uint8)
    xi1 = np.clip(np.floor(x1 + 8.5), 0, 15).astype(np.uint8)
    qs = xi0 | (xi1 << 4)

    # Vectorized binary block construction (18 bytes per block)
    dt = np.dtype([("d", np.float16), ("qs", np.uint8, (16,))])
    arr_out = np.empty(n_blocks, dtype=dt)
    arr_out["d"] = d_f16
    arr_out["qs"] = qs

    return arr_out.tobytes()


def dequantize_q4_0(raw_bytes: bytes) -> np.ndarray:
    """
    Dequantizes GGML Q4_0 bytes back to float32 according to official GGML specification:
    xi0 = (qs[j] & 0x0F) - 8
    xi1 = (qs[j] >> 4) - 8
    x[j] = xi0 * d
    x[j+16] = xi1 * d
    """
    dt = np.dtype([("d", np.float16), ("qs", np.uint8, (16,))])
    blocks = np.frombuffer(raw_bytes, dtype=dt)
    scales = blocks["d"].astype(np.float32)
    qs = blocks["qs"]

    n_blocks = len(blocks)
    reconstructed = np.empty((n_blocks, 32), dtype=np.float32)

    xi0 = (qs & 0x0F).astype(np.float32) - 8.0
    xi1 = (qs >> 4).astype(np.float32) - 8.0

    reconstructed[:, :16] = xi0 * scales[:, None]
    reconstructed[:, 16:] = xi1 * scales[:, None]

    return reconstructed.flatten()


class GGUFExporter:
    """Exports model weights from Safetensors or PyTorch directory directly to GGUF format."""

    def __init__(
        self,
        model_dir: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None,
        quantization: str = "q8_0",
        architecture: str = "qwen2"
    ):
        self.model_dir = Path(model_dir).resolve()
        self.quantization = quantization.lower()
        if self.quantization not in QUANTIZATION_TYPES:
            raise ValueError(f"Unsupported quantization: {quantization}. Supported: {list(QUANTIZATION_TYPES.keys())}")

        default_name = f"bonsai-{self.quantization}.gguf"
        self.output_path = Path(output_path).resolve() if output_path else self.model_dir / default_name
        self.architecture = architecture

    def export(self) -> Dict[str, Any]:
        """Executes conversion and binary packaging."""
        import safetensors.torch
        import torch

        start_time = time.time()
        console.print(f"[bold green]🌱 [Bonsai GGUF Exporter][/bold green] Converting model from: [cyan]{self.model_dir}[/cyan]")
        console.print(f"[dim]Target: {self.output_path} | Precision: {self.quantization.upper()}[/dim]")

        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        # 1. Read config and tokenizer metadata
        config_path = self.model_dir / "config.json"
        config_data = {}
        if config_path.exists():
            try:
                config_data = json.loads(config_path.read_text(encoding="utf-8"))
            except Exception:
                pass

        arch = config_data.get("model_type", self.architecture)

        # 2. Gather Safetensors or PyTorch weights
        safetensor_files = list(self.model_dir.glob("*.safetensors"))
        pytorch_files = list(self.model_dir.glob("*.bin"))

        weight_dict = {}
        if safetensor_files:
            for sf in safetensor_files:
                loaded = safetensors.torch.load_file(str(sf), device="cpu")
                weight_dict.update(loaded)
        elif pytorch_files:
            for pf in pytorch_files:
                loaded = torch.load(str(pf), map_location="cpu", weights_only=True)
                if isinstance(loaded, dict):
                    weight_dict.update(loaded)

        if not weight_dict:
            raise ValueError(
                f"No Safetensors (*.safetensors) or PyTorch (*.bin) weight files found in '{self.model_dir}'. "
                f"Please ensure standalone model weights exist or merge your LoRA adapter first using 'bonsai merge'."
            )

        with open(self.output_path, "wb") as f:
            writer = GGUFWriter(f)

            # Metadata
            ggml_type_id, file_type_id = QUANTIZATION_TYPES[self.quantization]
            writer.add_string("general.architecture", arch)
            writer.add_string("general.name", config_data.get("_name_or_path", "bonsai-micro-model"))
            writer.add_uint32("general.file_type", file_type_id)
            writer.add_uint32("general.quantization_version", 2)
            writer.add_string("general.producer", "Bonsai v2.0 Cultivation Engine")

            if "hidden_size" in config_data:
                writer.add_uint32(f"{arch}.embedding_length", config_data["hidden_size"])
            if "num_hidden_layers" in config_data:
                writer.add_uint32(f"{arch}.block_count", config_data["num_hidden_layers"])
            if "num_attention_heads" in config_data:
                writer.add_uint32(f"{arch}.attention.head_count", config_data["num_attention_heads"])
            if "num_key_value_heads" in config_data:
                writer.add_uint32(f"{arch}.attention.head_count_kv", config_data["num_key_value_heads"])

            # Tokenizer vocabulary if present
            tok_path = self.model_dir / "tokenizer.json"
            if tok_path.exists():
                try:
                    tok_data = json.loads(tok_path.read_text(encoding="utf-8"))
                    vocab = tok_data.get("model", {}).get("vocab", {})
                    if isinstance(vocab, dict) and vocab:
                        sorted_tokens = [k for k, v in sorted(vocab.items(), key=lambda item: item[1])]
                        writer.add_string_array("tokenizer.ggml.tokens", sorted_tokens[:8192])
                except Exception:
                    pass

            # Tensors
            for name, tensor in weight_dict.items():
                arr = tensor.detach().cpu().float().numpy()
                shape = arr.shape

                # Quantize tensor data
                if self.quantization == "q8_0" and arr.ndim >= 2:
                    raw_data = quantize_to_q8_0(arr)
                    t_type = GGML_TYPE_Q8_0
                elif self.quantization == "q4_0" and arr.ndim >= 2:
                    raw_data = quantize_to_q4_0(arr)
                    t_type = GGML_TYPE_Q4_0
                elif self.quantization == "f16":
                    raw_data = arr.astype(np.float16).tobytes()
                    t_type = GGML_TYPE_F16
                else:
                    raw_data = arr.astype(np.float32).tobytes()
                    t_type = GGML_TYPE_F32

                writer.add_tensor_info(name, shape, t_type, raw_data)

            # Write header, metadata, and tensor payloads
            writer.write_header_and_metadata()
            writer.write_tensors()

        duration = round(time.time() - start_time, 2)
        size_mb = round(self.output_path.stat().st_size / (1024 ** 2), 2)

        telemetry = {
            "output_file": str(self.output_path),
            "quantization": self.quantization,
            "architecture": arch,
            "tensor_count": len(weight_dict),
            "file_size_mb": size_mb,
            "duration_seconds": duration
        }

        console.print(f"[bold green]✨ GGUF Export complete in {duration}s! Size: {size_mb} MB[/bold green]")
        console.print(f"[cyan]✓ Saved: {self.output_path}[/cyan]\n")

        return telemetry


def export_gguf(
    model_dir: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    quantization: str = "q8_0"
) -> Dict[str, Any]:
    """Helper function to execute GGUF export."""
    exporter = GGUFExporter(model_dir=model_dir, output_path=output_path, quantization=quantization)
    return exporter.export()
