"""Capture immutable policy checkpoints and publish them in order."""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import io
import os
from pathlib import Path
from typing import BinaryIO

import numpy as np
import torch


_BLOCK_BYTES = 65536


def _write_all(output: BinaryIO, data: memoryview) -> None:
    if output.write(data) != len(data):
        raise OSError("Incomplete checkpoint write")


def _write_checkpoint_bytes(output: BinaryIO, data: memoryview) -> None:
    """Write an empty regular file, preserving zero-filled tensor ranges as holes."""
    blocks = len(data) // _BLOCK_BYTES
    if not blocks:
        _write_all(output, data)
        return

    whole = blocks * _BLOCK_BYTES
    words = np.frombuffer(data, dtype=np.uint64, count=whole // 8)
    present = words.reshape(blocks, _BLOCK_BYTES // 8).any(axis=1)
    boundaries = np.flatnonzero(present[1:] != present[:-1]) + 1
    begin = 0
    for boundary in (*boundaries, blocks):
        end = int(boundary)
        if present[begin]:
            offset = begin * _BLOCK_BYTES
            output.seek(offset)
            _write_all(output, data[offset:end * _BLOCK_BYTES])
        begin = end
    if whole != len(data):
        output.seek(whole)
        _write_all(output, data[whole:])
    # A zero-filled suffix still contributes to the logical length of the archive.
    output.truncate(len(data))


class BufferedCheckpointWriter:
    def __init__(self, path: Path, capacity: int):
        if capacity < 1:
            raise ValueError("Checkpoint capacity must be positive")
        self.path = path
        self.capacity = capacity
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="checkpoint")
        self._pending: deque[Future[None]] = deque()

    def save(self, state: dict) -> None:
        while self._pending and self._pending[0].done():
            self._pending.popleft().result()
        if len(self._pending) == self.capacity:
            self._pending.popleft().result()
        # CPU optimizer buffers can change in place on the next update. Capture their
        # bytes alongside the weights and EMA before returning to the learner.
        snapshot = io.BytesIO()
        try:
            torch.save(state, snapshot)
            self._pending.append(self._executor.submit(self._publish, snapshot))
        except BaseException:
            snapshot.close()
            raise

    def _publish(self, snapshot: io.BytesIO) -> None:
        temporary = self.path.with_suffix(".tmp")
        with snapshot:
            try:
                with temporary.open("wb") as output, snapshot.getbuffer() as data:
                    _write_checkpoint_bytes(output, data)
                os.replace(temporary, self.path)
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise

    def flush(self) -> None:
        while self._pending:
            self._pending.popleft().result()

    def close(self) -> None:
        try:
            self.flush()
        finally:
            self._executor.shutdown(wait=True)
