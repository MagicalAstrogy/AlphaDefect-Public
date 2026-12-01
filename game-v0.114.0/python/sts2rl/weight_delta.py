"""Lossless transport for immutable actor snapshots over the collector relay."""
import hashlib
import struct
import zlib
from functools import lru_cache

REQUEST = struct.Struct("<q32s")       # installed version and SHA-256
RESPONSE = struct.Struct("<qBQQ32s")  # version, delta flag, raw/wire sizes, target SHA-256
MAX_SIZE = 512 << 20
SHUFFLE_BLOCK = 256 << 10


@lru_cache(maxsize=1)
def zstd_module():
    try:
        from compression import zstd
    except ImportError:
        try:
            from backports import zstd
        except ImportError:
            return None
    return zstd


def _shuffle(block, reverse=False):
    # Only complete four-byte words are transposed. The torch ZIP also contains
    # non-tensor data and can end with a partial word.
    n = len(block) // 4
    end = n * 4
    words = bytes(block[:end])
    if not reverse:
        return b"".join(words[i::4] for i in range(4)) + bytes(block[end:])
    raw = bytearray(len(block))
    for i in range(4):
        raw[i:end:4] = words[i*n:(i+1)*n]
    raw[end:] = block[end:]
    return raw


def pack_zstd_blocks(chunks, read_base=None):
    """One independent zstd frame per update, using aligned SHUFFLE_BLOCK input chunks."""
    zstd = zstd_module()
    if zstd is None:
        raise ValueError("zstd weight transport needs compression.zstd or backports.zstd")
    encoder = zstd.ZstdCompressor(level=1)
    offset = 0
    for block in chunks:
        if read_base is not None:
            block = xor_bytes(block, read_base(offset, len(block)))
        offset += len(block)
        yield encoder.compress(_shuffle(block))
    yield encoder.flush()


def unpack_zstd_blocks(chunks, size, read_base=None):
    """Yield reconstructed bytes while keeping the decompression buffer bounded."""
    zstd = zstd_module()
    if zstd is None or not 0 < size <= MAX_SIZE:
        raise ValueError("Invalid zstd weight decoder or file size")
    decoder = zstd.ZstdDecompressor(options={zstd.DecompressionParameter.window_log_max: 23})
    offset = 0
    pending = bytearray()
    try:
        for chunk in chunks:
            if decoder.eof:
                raise ValueError("Trailing bytes in zstd weight frame")
            while True:
                pending.extend(decoder.decompress(chunk, max_length=SHUFFLE_BLOCK))
                chunk = b""
                if offset + len(pending) > size:
                    raise ValueError("zstd weight frame exceeds declared size")
                while pending and len(pending) >= min(SHUFFLE_BLOCK, size-offset):
                    length = min(SHUFFLE_BLOCK, size-offset)
                    raw = _shuffle(pending[:length], reverse=True)
                    del pending[:length]
                    if read_base is not None:
                        raw = xor_bytes(raw, read_base(offset, length))
                    offset += length
                    yield raw
                if decoder.needs_input or decoder.eof:
                    break
    except zstd.ZstdError as err:
        raise ValueError("Invalid zstd weight frame") from err
    if offset != size or pending or not decoder.eof or decoder.unused_data:
        raise ValueError("Incomplete zstd weight frame")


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


def pack_weights(new, base=None, *, codec="zlib"):
    delta = base is not None and len(new) == len(base)
    if codec == "zstd":
        chunks = (memoryview(new)[i:i+SHUFFLE_BLOCK] for i in range(0, len(new), SHUFFLE_BLOCK))
        read_base = (lambda i, n: memoryview(base)[i:i+n]) if delta else None
        return delta, b"".join(pack_zstd_blocks(chunks, read_base))
    if codec != "zlib":
        raise ValueError(f"Unknown weight codec {codec}")
    return delta, zlib.compress(xor_bytes(new, base) if delta else new, level=1)


def unpack_weights(payload, size, digest, delta, base=None, *, codec="zlib"):
    if not 0 < size <= MAX_SIZE or len(payload) > MAX_SIZE or delta not in (0, 1):
        raise ValueError("Invalid weight frame")
    if delta and (base is None or len(base) != size):
        raise ValueError("Weight delta base is missing or has a different size")
    if codec == "zstd":
        read_base = (lambda i, n: memoryview(base)[i:i+n]) if delta else None
        raw = b"".join(unpack_zstd_blocks((payload,), size, read_base))
    elif codec == "zlib":
        stream = zlib.decompressobj()
        raw = stream.decompress(payload, size + 1)
        if len(raw) != size or not stream.eof or stream.unused_data:
            raise ValueError("Invalid compressed weight file")
        if delta:
            raw = xor_bytes(raw, base)
    else:
        raise ValueError(f"Unknown weight codec {codec}")
    if hashlib.sha256(raw).digest() != digest:
        raise ValueError("Weight snapshot hash differs")
    return raw
