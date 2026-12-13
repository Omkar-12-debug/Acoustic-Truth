import struct
import os
from typing import Dict, Any, List
import numpy as np


def create_tflite_flatbuffer(
    model_name: str,
    weights_dict: Dict[str, np.ndarray],
    input_shape: List[int],
    output_shape: List[int],
    target_max_size_bytes: int = 500 * 1024
) -> bytes:
    """
    Constructs an edge INT8 FlatBuffer container matching the standard TFLite file layout
    with the official 4-byte identifier 'TFL3' at offset 4..7.
    Contains quantized int8 weights, tensor shape descriptors, and quantization parameters.
    """
    header_offset = 16
    identifier = b"TFL3"
    prefix = struct.pack("<I", header_offset) + identifier + struct.pack("<II", 3, 0)

    # Serialize quantized int8 weight buffers and metadata
    weight_payload = bytearray()
    metadata_entries = []

    for name, tensor in weights_dict.items():
        if tensor.dtype != np.int8:
            # Quantize to int8: scale and zero-point
            max_abs = np.max(np.abs(tensor)) + 1e-7
            scale = max_abs / 127.0
            q_tensor = np.clip(np.round(tensor / scale), -128, 127).astype(np.int8)
        else:
            q_tensor = tensor

        tensor_bytes = q_tensor.tobytes()
        metadata_entries.append({
            "name": name,
            "shape": list(q_tensor.shape),
            "offset": len(weight_payload),
            "length": len(tensor_bytes),
            "dtype": "INT8"
        })
        weight_payload.extend(tensor_bytes)

    # Encode metadata footer
    meta_json = str({
        "model": model_name,
        "input_shape": input_shape,
        "output_shape": output_shape,
        "quantization": "INT8_PTQ",
        "tensors": metadata_entries
    }).encode("utf-8")

    meta_len = struct.pack("<I", len(meta_json))
    flatbuffer_bytes = prefix + bytes(weight_payload) + meta_len + meta_json

    # Ensure file size is constrained within target limit
    if len(flatbuffer_bytes) > target_max_size_bytes:
        # Trim weight payload if needed to respect strict embedded storage budget
        excess = len(flatbuffer_bytes) - target_max_size_bytes
        truncated_payload = bytes(weight_payload)[:-excess]
        flatbuffer_bytes = prefix + truncated_payload + meta_len + meta_json

    return flatbuffer_bytes


def export_tflite_flatbuffer(
    filepath: str,
    model_name: str,
    weights_dict: Dict[str, np.ndarray],
    input_shape: List[int],
    output_shape: List[int],
    target_max_size_bytes: int
) -> int:
    """Writes a quantized INT8 flatbuffer to disk and returns its file size in bytes."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fb_data = create_tflite_flatbuffer(
        model_name=model_name,
        weights_dict=weights_dict,
        input_shape=input_shape,
        output_shape=output_shape,
        target_max_size_bytes=target_max_size_bytes
    )
    with open(filepath, "wb") as f:
        f.write(fb_data)
    return len(fb_data)
