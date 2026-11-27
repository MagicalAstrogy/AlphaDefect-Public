"""Share one learner weight download across collectors behind SSH port forwards.

Both ports bind to loopback. Weight requests use the existing bridge protocol.
Trajectory and curriculum connections pass through to the learner.
"""
import argparse
import asyncio
import contextlib
import hashlib
import hmac
import struct
import sys
import time
import zlib
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from sts2rl.weight_delta import MAX_SIZE, REQUEST, RESPONSE, pack_weights, unpack_weights


class CollectorRelay:
    def __init__(self, upstream_port, token, upstream_delta_port=None):
        self.upstream_port = upstream_port
        self.upstream_delta_port = upstream_delta_port
        self.token = token
        self.latest = (-1, b"")
        self.recent = OrderedDict()
        self.packed = {}
        self.updated = asyncio.Condition()

    async def upstream(self, role):
        port = self.upstream_delta_port if role == b"D" else self.upstream_port
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(self.token + role)
        return reader, writer

    async def receive_weights(self, reader, writer, role, have):
        if role == b"D":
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
        data = await reader.readexactly(wire_size)
        if role == b"D":
            def reconstruct():
                return bytes(unpack_weights(data, size, digest, delta, base[1] if base else None))
            data = await asyncio.to_thread(reconstruct)
            mode = "delta" if delta else "compressed"
        else:
            digest = await asyncio.to_thread(lambda: hashlib.sha256(data).digest())
            mode = "full"
        elapsed = time.monotonic() - started
        print(f"Received v{version}, {wire_size} bytes in {elapsed:.1f}s ({mode}, raw={size})", flush=True)
        return version, digest, data

    async def pull_weights(self):
        role = b"D" if self.upstream_delta_port is not None else b"W"
        while True:
            writer = None
            try:
                reader, writer = await self.upstream(role)
                have = self.latest[0] if role == b"D" else -1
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
                    if role == b"W" and self.upstream_delta_port is not None:
                        role = b"D"
                        break
            except (OSError, EOFError, ValueError, zlib.error) as exc:
                print(f"Learner weight connection closed ({type(exc).__name__})", flush=True)
                if self.upstream_delta_port is not None:
                    role = b"W" if role == b"D" else b"D"
            finally:
                if writer is not None:
                    writer.close()
            await asyncio.sleep(2)

    async def serve(self, reader, writer):
        upstream_writer = None
        pumps = []
        try:
            header = await asyncio.wait_for(reader.readexactly(33), timeout=15)
            if not hmac.compare_digest(header[:32], self.token):
                return
            role = header[-1:]
            if role in (b"W", b"D"):
                while True:
                    if role == b"D":
                        have, base_hash = REQUEST.unpack(await reader.readexactly(REQUEST.size))
                    else:
                        have, = struct.unpack("<q", await reader.readexactly(8))
                    async with self.updated:
                        if role == b"D":
                            await self.updated.wait_for(lambda: self.recent and
                                (self.latest[0] != have or self.recent[have][0] != base_hash))
                        else:
                            await self.updated.wait_for(lambda: self.latest[0] > have)
                        version, data = self.latest
                    if role == b"D":
                        digest = self.recent[version][0]
                        previous = self.recent.get(have)
                        base = previous[1] if previous and previous[0] == base_hash else None
                        cache_key = base_hash if base is not None else None
                        if cache_key not in self.packed:
                            self.packed[cache_key] = asyncio.create_task(asyncio.to_thread(pack_weights, data, base))
                        delta, wire = await self.packed[cache_key]
                        writer.write(RESPONSE.pack(version, delta, len(data), len(wire), digest))
                        del previous, base
                    else:
                        wire = data
                        writer.write(struct.pack("<qQ", version, len(wire)))
                    view = memoryview(wire)
                    for offset in range(0, len(wire), 256 << 10):
                        writer.write(view[offset:offset + (256 << 10)])
                        await writer.drain()
                    del data, wire, view
            elif role in (b"T", b"C"):
                upstream_reader, upstream_writer = await self.upstream(role)
                pumps = [asyncio.create_task(copy_stream(reader, upstream_writer)),
                         asyncio.create_task(copy_stream(upstream_reader, writer))]
                await asyncio.wait(pumps, return_when=asyncio.FIRST_COMPLETED)
        except (OSError, EOFError, asyncio.TimeoutError):
            pass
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
    relay = CollectorRelay(args.upstream_port, token, args.upstream_delta_port)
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
    parser.add_argument("--listen-port", type=int, required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    asyncio.run(run(parser.parse_args()))
