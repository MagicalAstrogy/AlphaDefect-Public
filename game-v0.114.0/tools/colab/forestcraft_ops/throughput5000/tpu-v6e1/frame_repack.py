"""Relay the existing private Forestcraft bridge and recompress trajectory bodies without touching model or game state."""
import argparse
import asyncio
import contextlib
import hashlib
import hmac
import json
import os
import struct
import time
import zlib
from pathlib import Path

MAGIC = b"SLS2"
LENGTHS = struct.Struct("<QQ")
MAX_INPUT = 512 << 20
TRANSCODE_LIMIT = 64 << 20
CHUNK = 64 << 10


def repack_body(head, body, verify=False):
    # A large legitimate frame can use its original encoding.
    if len(head) < 8 or len(body) > TRANSCODE_LIMIT:
        return body
    size_bytes, = struct.unpack_from("<Q", head)
    if size_bytes > min(1 << 20, len(head) - 8):
        return body
    sizes = json.loads(head[8:8 + size_bytes])
    if not isinstance(sizes, list) or any(type(n) is not int or n < 0 for n in sizes):
        raise ValueError("Invalid array sizes in a training frame")
    size = sum(sizes)
    if size > TRANSCODE_LIMIT:
        return body
    decoder = zlib.decompressobj()
    raw = decoder.decompress(body, size + 1)
    if len(raw) != size or not decoder.eof or decoder.unused_data:
        raise ValueError("Incomplete or inconsistent training frame")
    encoded = zlib.compress(raw, 6)
    if len(encoded) >= len(body):
        return body
    if verify and zlib.decompress(encoded) != raw:
        raise ValueError("Lossless trajectory check failed")
    return encoded


async def copy_stream(reader, writer):
    while data := await reader.read(CHUNK):
        writer.write(data)
        await writer.drain()


class Relay:
    def __init__(self, token, upstream, stats=None):
        self.token = token
        self.upstream = upstream
        self.stats = stats
        self.started = time.time()
        self.frames = self.input_bytes = self.output_bytes = self.verified = 0
        self.encode_wall = 0.0
        self.verified_example = None
        self.clients = {role: 0 for role in "TCWDZ"}

    async def trajectories(self, reader, writer):
        while True:
            prefix = await reader.readexactly(20)
            hl, pl = LENGTHS.unpack(prefix[4:])
            if prefix[:4] != MAGIC or max(hl, pl) > MAX_INPUT:
                raise ValueError("Invalid Forestcraft trajectory header")
            head = await reader.readexactly(hl)
            body = await reader.readexactly(pl)
            verify = self.frames % 256 == 0
            start = time.monotonic()
            out = await asyncio.to_thread(repack_body, head, body, verify)
            self.encode_wall += time.monotonic() - start
            writer.write(MAGIC + LENGTHS.pack(hl, len(out)))
            writer.write(head)
            writer.write(out)
            await writer.drain()
            self.frames += 1
            self.input_bytes += 20 + hl + pl
            self.output_bytes += 20 + hl + len(out)
            if verify:
                self.verified += 1
                if self.verified_example is None:
                    self.verified_example = dict(header_sha=hashlib.sha256(head).hexdigest(),input_bytes=pl,output_bytes=len(out))

    async def serve(self, reader, writer):
        upstream = None
        jobs = []
        role = ""
        try:
            header = await asyncio.wait_for(reader.readexactly(33), 15)
            if not hmac.compare_digest(header[:32], self.token) or header[-1:] not in (b"T", b"C", b"W", b"D", b"Z"):
                return
            role = header[-1:].decode()
            self.clients[role] += 1
            back, upstream = await asyncio.wait_for(asyncio.open_connection("127.0.0.1", self.upstream), 10)
            upstream.write(header)
            await upstream.drain()
            source = self.trajectories if role == "T" else copy_stream
            jobs = [asyncio.create_task(source(reader, upstream)), asyncio.create_task(copy_stream(back, writer))]
            done, _ = await asyncio.wait(jobs, return_when=asyncio.FIRST_COMPLETED)
            for job in done:
                job.result()
        except (OSError, asyncio.IncompleteReadError, TimeoutError, ValueError, zlib.error):
            pass
        finally:
            if role:
                self.clients[role] -= 1
            for job in jobs:
                job.cancel()
            if jobs:
                await asyncio.gather(*jobs, return_exceptions=True)
            for stream in (upstream, writer):
                if stream is not None:
                    stream.close()
                    with contextlib.suppress(OSError):
                        await stream.wait_closed()

    async def telemetry(self):
        if self.stats is None:
            return
        with self.stats.open("a", buffering=1) as out:
            while True:
                out.write(json.dumps(dict(time=time.time(), pid=os.getpid(), started=self.started, frames=self.frames,
                                          input_bytes=self.input_bytes, output_bytes=self.output_bytes,
                                          verified=self.verified, example=self.verified_example,
                                          encode_wall=self.encode_wall, clients=self.clients)) + "\n")
                await asyncio.sleep(5)


async def main(args):
    token = bytes.fromhex(args.token_file.read_text().strip())
    if len(token) != 32 or args.upstream == args.listen:
        raise ValueError("Invalid private bridge configuration")
    relay = Relay(token, args.upstream, args.stats)
    deadline = time.monotonic() + args.wait_for_port
    while True:
        try:
            server = await asyncio.start_server(relay.serve, "127.0.0.1", args.listen)
            break
        except OSError:
            if time.monotonic() >= deadline:
                raise
            await asyncio.sleep(.25)
    async with server:
        print("Serving the private trajectory relay", args.listen, args.upstream, flush=True)
        await asyncio.gather(server.serve_forever(), relay.telemetry())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--listen", type=int, required=True)
    ap.add_argument("--upstream", type=int, required=True)
    ap.add_argument("--token-file", type=Path, required=True)
    ap.add_argument("--stats", type=Path, required=True)
    ap.add_argument("--wait-for-port", type=float, default=60)
    asyncio.run(main(ap.parse_args()))
