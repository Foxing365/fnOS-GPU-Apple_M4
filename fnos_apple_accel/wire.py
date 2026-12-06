"""A bounded tensor message with a JSON header and raw little-endian arrays."""

from __future__ import annotations

import json
from math import prod
import struct
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

CONTENT_TYPE = "application/vnd.fnos-apple-accel.tensor-v1"
MAX_BYTES = 16 * 1024 * 1024
MAX_HEADER = 8 * 1024
MAX_TENSORS = 32
DTYPES = {"<f4", "<f2", "<i8", "<i4", "|u1", "|b1"}
HEADER_LENGTH = struct.Struct("!I")


def encode(tensors: dict[str, np.ndarray]) -> bytes:
    import numpy as np

    if not 0 < len(tensors) <= MAX_TENSORS:
        raise ValueError("Invalid tensor count.")
    header = []
    payloads = []
    payload_size = 0
    for name, tensor in tensors.items():
        tensor = np.asarray(tensor)
        if tensor.dtype.str not in DTYPES or tensor.ndim > 8:
            raise ValueError("Unsupported tensor dtype or rank.")
        payload_size += tensor.nbytes
        if payload_size > MAX_BYTES:
            raise ValueError("Tensor message exceeds maximum size.")
        header.append([name, tensor.dtype.str, tensor.shape])
        payloads.append(tensor)
    metadata = json.dumps(header, separators=(",", ":")).encode()
    if len(metadata) > MAX_HEADER or HEADER_LENGTH.size + len(metadata) + payload_size > MAX_BYTES:
        raise ValueError("Tensor message exceeds maximum size.")
    return b"".join([HEADER_LENGTH.pack(len(metadata)), metadata, *(t.tobytes() for t in payloads)])


def decode(message: bytes) -> dict[str, np.ndarray]:
    import numpy as np

    if not HEADER_LENGTH.size <= len(message) <= MAX_BYTES:
        raise ValueError("Invalid tensor message size.")
    header_size = HEADER_LENGTH.unpack_from(message)[0]
    offset = HEADER_LENGTH.size + header_size
    if not 0 < header_size <= MAX_HEADER or offset > len(message):
        raise ValueError("Invalid tensor header size.")
    header = json.loads(message[HEADER_LENGTH.size:offset])
    if not isinstance(header, list) or not 0 < len(header) <= MAX_TENSORS:
        raise ValueError("Invalid tensor header.")
    result = {}
    for item in header:
        if not isinstance(item, list) or len(item) != 3:
            raise ValueError("Invalid tensor descriptor.")
        name, dtype, shape = item
        if not isinstance(name, str) or not name or name in result:
            raise ValueError("Invalid or duplicate tensor name.")
        if not isinstance(dtype, str) or dtype not in DTYPES:
            raise ValueError("Unsupported tensor dtype.")
        if not isinstance(shape, list) or len(shape) > 8 or any(
            type(size) is not int or not 0 <= size <= MAX_BYTES for size in shape
        ):
            raise ValueError("Invalid tensor shape.")
        count = prod(shape)
        tensor_type = np.dtype(dtype)
        end = offset + count * tensor_type.itemsize
        if end > len(message):
            raise ValueError("Tensor payload is truncated.")
        result[name] = np.frombuffer(message, dtype=tensor_type, count=count, offset=offset).reshape(shape)
        offset = end
    if offset != len(message):
        raise ValueError("Unexpected trailing tensor data.")
    return result
