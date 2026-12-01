"""Write a freshly truncated checkpoint, leaving ranges of zero bytes as filesystem holes."""
import numpy as np

BLOCK_BYTES = 65536


def write_checkpoint_bytes(output, data: memoryview) -> None:
    blocks = len(data) // BLOCK_BYTES
    whole = blocks * BLOCK_BYTES
    if not blocks:
        write_range(output, data)
        return
    words = np.frombuffer(data, dtype=np.uint64, count=whole // 8)
    present = words.reshape(blocks, BLOCK_BYTES // 8).any(axis=1)
    # Combining adjacent blocks keeps tensor writes large even when many rows are unused.
    boundaries = np.flatnonzero(present[1:] != present[:-1]) + 1
    begin = 0
    for end in (*boundaries, blocks):
        if present[begin]:
            start_byte = begin * BLOCK_BYTES
            output.seek(start_byte)
            write_range(output, data[start_byte:int(end) * BLOCK_BYTES])
        begin = int(end)
    if whole != len(data):
        output.seek(whole)
        write_range(output, data[whole:])
    output.truncate(len(data))


def write_range(output, data):
    if output.write(data) != len(data):
        raise OSError("Incomplete checkpoint write")
