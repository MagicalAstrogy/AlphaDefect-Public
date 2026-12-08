"""Share one learner weight download across collectors behind SSH port forwards.

Both ports bind to loopback. Weight requests use the existing bridge protocol.
Trajectory and curriculum connections pass through to the learner.
"""
import argparse
import asyncio
import contextlib
import hashlib
import hmac
import os
import struct
import sys
import tempfile
import time
import weakref
import zlib
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from sts2rl.weight_delta import MAX_SIZE, REQUEST, RESPONSE, SHUFFLE_BLOCK, pack_weights, pack_zstd_blocks, unpack_weights, unpack_zstd_blocks, xor_bytes, zstd_module

CHUNK = SHUFFLE_BLOCK


class WeightFile:
    """An unlinked, immutable payload after flush. Independent readers may use it concurrently."""

    def __init__(self, directory, file=None):
        self.directory = directory
        self.file = tempfile.TemporaryFile(dir=directory) if file is None else file
        weakref.finalize(self, self.file.close)
        self.size = 0

    def __len__(self):
        return self.size

    def write(self, block):
        self.size += self.file.write(block)

    def read_at(self, offset, length):
        block = os.pread(self.file.fileno(), length, offset)
        if len(block) != length:
            raise EOFError("Incomplete cached weights")
        return block

    @classmethod
    async def receive(cls, reader, length, directory, *, file=None):
        payload = cls(directory, file)
        while len(payload) < length:
            payload.write(await reader.readexactly(min(CHUNK, length - len(payload))))
        payload.file.flush()
        return payload

    def digest(self):
        sha = hashlib.sha256()
        for block in weight_chunks(self):
            sha.update(block)
        return sha.digest()

    def pack(self, base, *, codec="zlib"):
        delta = base is not None and len(base) == len(self)
        wire = WeightFile(self.directory)
        if codec == "zstd":
            for block in pack_zstd_blocks(weight_chunks(self), base.read_at if delta else None):
                wire.write(block)
            wire.file.flush()
            return delta, wire
        encoder = zlib.compressobj(level=1)
        offset = 0
        for block in weight_chunks(self):
            if delta:
                block = xor_bytes(block, base.read_at(offset, len(block)))
            wire.write(encoder.compress(block))
            offset += len(block)
        wire.write(encoder.flush())
        wire.file.flush()
        return delta, wire

    def unpack(self, size, digest, delta, base, *, codec="zlib"):
        if delta and (base is None or len(base) != size):
            raise ValueError("Weight delta base is missing or has a different size")
        result = WeightFile(self.directory)
        sha = hashlib.sha256()
        if codec == "zstd":
            for block in unpack_zstd_blocks(weight_chunks(self), size, base.read_at if delta else None):
                sha.update(block)
                result.write(block)
            if sha.digest() != digest:
                raise ValueError("Weight snapshot hash differs")
            result.file.flush()
            return result
        if codec != "zlib":
            raise ValueError(f"Unknown weight codec {codec}")
        decoder = zlib.decompressobj()
        for chunk in weight_chunks(self):
            while True:
                # Also bound the output of a single highly compressible chunk.
                block = decoder.decompress(chunk, CHUNK)
                if len(result) + len(block) > size or decoder.unused_data:
                    raise ValueError("Invalid compressed weight file")
                if delta:
                    block = xor_bytes(block, base.read_at(len(result), len(block)))
                result.write(block)
                sha.update(block)
                chunk = decoder.unconsumed_tail
                if not chunk and len(block) < CHUNK:
                    break
        if not decoder.eof or len(result) != size or sha.digest() != digest:
            raise ValueError("Incomplete weights or mismatched digest")
        result.file.flush()
        return result


def weight_chunks(payload):
    if isinstance(payload, WeightFile):
        for offset in range(0, len(payload), CHUNK):
            yield payload.read_at(offset, min(CHUNK, len(payload) - offset))
    else:
        view = memoryview(payload)
        for offset in range(0, len(view), CHUNK):
            yield view[offset:offset + CHUNK]


def encode_weights(data, base, codec="zlib"):
    if isinstance(data, WeightFile):
        return data.pack(base, codec=codec)
    return pack_weights(data, base, codec=codec)


class CollectorRelay:
    def __init__(self, upstream_port, token, upstream_delta_port=None, cache_dir=None, max_weight_transfers=0,
                 *, upstream_weight_codec="zlib", raw_cache_bytes=0, memory_reserve_bytes=0):
        self.upstream_port = upstream_port
        self.upstream_delta_port = upstream_delta_port
        if upstream_weight_codec not in ("zlib", "zstd"):
            raise ValueError(f"Unknown upstream weight codec {upstream_weight_codec}")
        self.prefer_zstd = upstream_weight_codec == "zstd" and zstd_module() is not None
        self.token = token
        self.latest = (-1, b"")
        self.recent = OrderedDict()
        self.packed = {}
        self.updated = asyncio.Condition()
        if max_weight_transfers < 0:
            raise ValueError("max_weight_transfers must be nonnegative")
        self.weight_slots = asyncio.Semaphore(max_weight_transfers) if max_weight_transfers else contextlib.nullcontext()
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if min(raw_cache_bytes, memory_reserve_bytes) < 0 or (raw_cache_bytes and self.cache_dir is None):
            raise ValueError("A bounded raw cache requires a disk cache and nonnegative limits")
        self.raw_cache_bytes = raw_cache_bytes
        self.memory_reserve_bytes = memory_reserve_bytes
        self.raw_files = []
        if self.cache_dir is not None:
            self.cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    def raw_file(self, size):
        """Reserve tmpfs for an incoming raw snapshot. Shared history and slow readers pin the reservation."""
        if not self.raw_cache_bytes:
            return None
        self.raw_files = [(ref, n) for ref, n in self.raw_files if ref() is not None]
        pagesize = os.sysconf("SC_PAGE_SIZE")
        allocated = (size + pagesize - 1) // pagesize * pagesize
        if allocated + sum(n for _, n in self.raw_files) > self.raw_cache_bytes:
            return None
        try:
            with open("/proc/meminfo") as meminfo:
                available = next((int(row.split()[1]) * 1024 for row in meminfo if row.startswith("MemAvailable:")), 0)
            if available < self.memory_reserve_bytes + allocated:
                return None
            file = tempfile.TemporaryFile(dir="/dev/shm")
            try:
                os.posix_fallocate(file.fileno(), 0, size)
            except OSError:
                file.close()
                raise
        except OSError:
            return None
        self.raw_files.append((weakref.ref(file), allocated))
        return file

    async def upstream(self, role):
        port = self.upstream_delta_port if role in (b"D", b"Z") else self.upstream_port
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(self.token + role)
        return reader, writer

    async def receive_weights(self, reader, writer, role, have):
        if role in (b"D", b"Z"):
            base = self.recent.get(have)
            writer.write(REQUEST.pack(have, base[0] if base else bytes(32)))
            await writer.drain()
            version, delta, size, wire_size, digest = RESPONSE.unpack(await reader.readexactly(RESPONSE.size))
        else:
            writer.write(struct.pack("<q", have))
            await writer.drain()
            version, size = struct.unpack("<qQ", await reader.readexactly(16))
            delta, wire_size = False, size
        if not 0 < size <= MAX_SIZE or not 0 < wire_size <= MAX_SIZE or delta not in (0, 1):
            raise ValueError("Invalid weight frame")
        started = time.monotonic()
        if self.cache_dir is None:
            data = await reader.readexactly(wire_size)
        else:
            file = self.raw_file(wire_size) if role == b"W" else None
            data = await WeightFile.receive(reader, wire_size, self.cache_dir, file=file)
        if role in (b"D", b"Z"):
            codec = "zstd" if role == b"Z" else "zlib"
            def reconstruct():
                if isinstance(data, WeightFile):
                    return data.unpack(size, digest, delta, base[1] if base else None, codec=codec)
                return bytes(unpack_weights(data, size, digest, delta, base[1] if base else None, codec=codec))
            data = await asyncio.to_thread(reconstruct)
            mode = "delta" if delta else "compressed"
        else:
            digest = await asyncio.to_thread(data.digest if isinstance(data, WeightFile) else lambda: hashlib.sha256(data).digest())
            mode = "full"
        elapsed = time.monotonic() - started
        print(f"Received v{version}, {wire_size} bytes in {elapsed:.1f}s ({mode}, raw={size}, protocol={role.decode()})", flush=True)
        return version, digest, data

    async def pull_weights(self):
        retry_zstd = 0.
        def preferred():
            return b"Z" if self.prefer_zstd and time.monotonic() >= retry_zstd else b"D"
        role = preferred() if self.upstream_delta_port is not None else b"W"
        while True:
            writer = None
            try:
                reader, writer = await self.upstream(role)
                have = self.latest[0] if role in (b"D", b"Z") else -1
                while True:
                    version, digest, data = await self.receive_weights(reader, writer, role, have)
                    async with self.updated:
                        self.latest = version, data
                        self.packed.clear()
                        self.recent[version] = digest, data
                        self.recent.move_to_end(version)
                        if len(self.recent) > 6:
                            self.recent.popitem(last=False)
                        self.updated.notify_all()
                    have = version
                    if self.upstream_delta_port is not None and role != preferred():
                        role = preferred()
                        break
            except (OSError, EOFError, ValueError, zlib.error) as exc:
                print(f"Learner weight connection closed ({type(exc).__name__})", flush=True)
                if self.upstream_delta_port is not None:
                    if role == b"Z" and isinstance(exc, (OSError, EOFError)):
                        retry_zstd = time.monotonic() + 60
                        role = b"D"
                    else:
                        role = preferred() if role == b"W" else b"W"
            finally:
                if writer is not None:
                    writer.close()
            await asyncio.sleep(2)

    async def send_weights(self, writer, role, have, base_hash, last_sent):
        def ready():
            if role == b"W":
                return self.latest[0] > have
            return self.recent and (self.latest[0] != have or self.recent[have][0] != base_hash)

        while True:
            async with self.updated:
                await self.updated.wait_for(ready)
            # An idle long poll consumes no transfer capacity. Choose the version when
            # this client can actually send, including after a learner restart.
            async with self.weight_slots:
                if not ready():
                    continue
                version, data = self.latest
                if role in (b"D", b"Z"):
                    digest = self.recent[version][0]
                    previous = self.recent.get(have)
                    base = previous[1] if previous and previous[0] == base_hash else None
                    if base is None and last_sent and last_sent[:2] == (have, base_hash):
                        base = last_sent[2]
                        print(f"Serving v{version} from this connection's retained v{have}", flush=True)
                    codec = "zstd" if role == b"Z" else "zlib"
                    cache_key = (codec, base_hash if base is not None else None)
                    if cache_key not in self.packed:
                        self.packed[cache_key] = asyncio.create_task(asyncio.to_thread(encode_weights, data, base, codec))
                    delta, wire = await asyncio.shield(self.packed[cache_key])
                    writer.write(RESPONSE.pack(version, delta, len(data), len(wire), digest))
                    del previous, base
                else:
                    wire = data
                    writer.write(struct.pack("<qQ", version, len(wire)))
                for chunk in weight_chunks(wire):
                    writer.write(chunk)
                    await writer.drain()
                # A slow client can miss the entire shared history during a download.
                if role in (b"D", b"Z") and isinstance(data, WeightFile):
                    return version, digest, data
                return None

    async def serve(self, reader, writer):
        upstream_writer = None
        pumps = []
        try:
            header = await asyncio.wait_for(reader.readexactly(33), timeout=15)
            if not hmac.compare_digest(header[:32], self.token):
                return
            role = header[-1:]
            if role in (b"W", b"D", b"Z"):
                if role == b"Z" and zstd_module() is None:
                    return
                last_sent = None
                while True:
                    if role in (b"D", b"Z"):
                        have, base_hash = REQUEST.unpack(await reader.readexactly(REQUEST.size))
                    else:
                        have, = struct.unpack("<q", await reader.readexactly(8))
                        base_hash = None
                    last_sent = await self.send_weights(writer, role, have, base_hash, last_sent)
            elif role in (b"T", b"C"):
                upstream_reader, upstream_writer = await self.upstream(role)
                pumps = [asyncio.create_task(copy_stream(reader, upstream_writer)),
                         asyncio.create_task(copy_stream(upstream_reader, writer))]
                await asyncio.wait(pumps, return_when=asyncio.FIRST_COMPLETED)
        except (OSError, EOFError, asyncio.TimeoutError) as exc:
            # asyncio's reader retains the transport error. Its traceback otherwise
            # keeps this handler's last_sent and any interrupted transfer alive.
            exc.__traceback__ = None
        finally:
            for task in pumps:
                task.cancel()
            if pumps:
                await asyncio.gather(*pumps, return_exceptions=True)
            if upstream_writer is not None:
                upstream_writer.close()
            writer.close()


async def copy_stream(reader, writer):
    while data := await reader.read(64 << 10):
        writer.write(data)
        await writer.drain()


async def run(args):
    token = bytes.fromhex(args.token_file.read_text().strip())
    if len(token) != 32:
        raise ValueError("Expected a 32-byte bridge token")
    relay = CollectorRelay(args.upstream_port, token, args.upstream_delta_port, args.cache_dir, args.max_weight_transfers,
                           upstream_weight_codec=args.upstream_weight_codec, raw_cache_bytes=args.raw_cache_mib << 20,
                           memory_reserve_bytes=args.memory_reserve_mib << 20)
    async with await asyncio.start_server(relay.serve, "127.0.0.1", args.listen_port) as server:
        pull = asyncio.create_task(relay.pull_weights())
        try:
            await server.serve_forever()
        finally:
            pull.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await pull


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-port", type=int, required=True)
    parser.add_argument("--upstream-delta-port", type=int, help="Loopback forward to a weight relay on the learner host")
    parser.add_argument("--upstream-weight-codec", choices=("zlib", "zstd"), default="zlib",
                        help="Preferred compression for the upstream delta link")
    parser.add_argument("--listen-port", type=int, required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, help="Keep weight history and encoded transfers in temporary files on this disk")
    parser.add_argument("--raw-cache-mib", type=int, default=0,
                        help="Total tmpfs allowance for uncompressed upstream W frames, with disk fallback")
    parser.add_argument("--memory-reserve-mib", type=int, default=0,
                        help="Host MemAvailable to leave free before reserving a raw frame in tmpfs")
    parser.add_argument("--max-weight-transfers", type=int, default=0,
                        help="Maximum concurrent weight responses on this link (0 allows all clients)")
    asyncio.run(run(parser.parse_args()))
