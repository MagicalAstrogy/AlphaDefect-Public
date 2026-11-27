"""Lossless transport for immutable actor snapshots over the collector relay."""
import hashlib
import struct
import zlib

REQUEST = struct.Struct("<q32s")       # installed version and SHA-256
RESPONSE = struct.Struct("<qBQQ32s")  # version, delta flag, raw/wire sizes, target SHA-256
MAX_SIZE = 512 << 20


def xor_bytes(a, b):
    if len(a) != len(b):
        raise ValueError("Weight delta base size differs")
    # int XOR operates on entire blocks in C, including on the stdlib-only relay.
    block = 1 << 20
    result = bytearray(len(a))
    for offset in range(0, len(a), block):
        stop = min(offset + block, len(a))
        left = int.from_bytes(a[offset:stop], "little")
        right = int.from_bytes(b[offset:stop], "little")
        result[offset:stop] = (left ^ right).to_bytes(stop - offset, "little")
    return result


def pack_weights(new, base=None):
    delta = base is not None and len(new) == len(base)
    return delta, zlib.compress(xor_bytes(new, base) if delta else new, level=1)


def unpack_weights(payload, size, digest, delta, base=None):
    if not 0 < size <= MAX_SIZE or len(payload) > MAX_SIZE or delta not in (0, 1):
        raise ValueError("Invalid weight frame")
    stream = zlib.decompressobj()
    raw = stream.decompress(payload, size + 1)
    if len(raw) != size or not stream.eof or stream.unused_data:
        raise ValueError("Invalid compressed weight file")
    if delta:
        if base is None:
            raise ValueError("Weight delta base is missing")
        raw = xor_bytes(raw, base)
    if hashlib.sha256(raw).digest() != digest:
        raise ValueError("Weight snapshot hash differs")
    return raw
