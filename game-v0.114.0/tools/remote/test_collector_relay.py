import asyncio
import contextlib
import hashlib
import os
import struct
import weakref
import zlib
from pathlib import Path

import pytest

from collector_relay import CHUNK, CollectorRelay, WeightFile, weight_chunks
from sts2rl.weight_delta import REQUEST, RESPONSE, unpack_weights, zstd_module


@pytest.mark.parametrize("disk", [False, True], ids=["memory", "disk"])
@pytest.mark.parametrize("upstream", ["zlib", "zstd", "zstd-with-legacy"])
def test_chained_weight_relays_recover_and_route_trajectories(capsys, tmp_path, disk, upstream):
    if upstream != "zlib" and zstd_module() is None:
        pytest.skip("zstd is optional on this interpreter")
    length = CHUNK * 2 + 73 if disk else 65536
    async def exercise():
        token = bytes(range(32))
        requested = []
        class Mirror(CollectorRelay):
            async def send_weights(self, writer, role, have, base_hash, last_sent):
                requested.append(role)
                if upstream == "zstd-with-legacy" and role == b"Z":
                    raise EOFError("legacy upstream")
                return await super().send_weights(writer, role, have, base_hash, last_sent)
        learner_mirror = Mirror(0, token)
        current = {}
        changed = asyncio.Condition()
        direct_roles = []

        async def learner(reader, writer):
            try:
                assert await reader.readexactly(32) == token
                role = await reader.readexactly(1)
                direct_roles.append(role)
                if role == b"W":
                    while True:
                        have, = struct.unpack("<q", await reader.readexactly(8))
                        async with changed:
                            await changed.wait_for(lambda: current and current["version"] > have)
                            version, data = current["version"], current["data"]
                        writer.write(struct.pack("<qQ", version, len(data)) + data)
                        await writer.drain()
                else:
                    writer.write(role + await reader.readexactly(1))
                    await writer.drain()
            except (EOFError, OSError):
                pass
            finally:
                writer.close()

        async def publish(version, data, corrupt=False):
            digest = hashlib.sha256(data).digest()
            async with changed:
                current.update(version=version, data=data)
                changed.notify_all()
            async with learner_mirror.updated:
                learner_mirror.latest = version, data
                learner_mirror.recent[version] = bytes(32) if corrupt else digest, data
                learner_mirror.packed.clear()
                learner_mirror.updated.notify_all()

        async with await asyncio.start_server(learner, "127.0.0.1", 0) as origin, \
                await asyncio.start_server(learner_mirror.serve, "127.0.0.1", 0) as mirror:
            local = CollectorRelay(origin.sockets[0].getsockname()[1], token, mirror.sockets[0].getsockname()[1],
                                   tmp_path if disk else None, upstream_weight_codec="zlib" if upstream == "zlib" else "zstd")
            async with await asyncio.start_server(local.serve, "127.0.0.1", 0) as server:
                port = server.sockets[0].getsockname()[1]
                pull = asyncio.create_task(local.pull_weights())
                reader, writer = await asyncio.open_connection("127.0.0.1", port)
                writer.write(token + b"D")
                base, digest = None, bytes(32)
                data = bytearray(os.urandom(length))
                try:
                    for v in range(4):
                        data[17] = v
                        await publish(v, bytes(data), corrupt=(v == 2))
                        writer.write(REQUEST.pack(v - 1, digest))
                        await writer.drain()
                        advertised, delta, size, count, digest = RESPONSE.unpack(await reader.readexactly(RESPONSE.size))
                        base = unpack_weights(await reader.readexactly(count), size, digest, delta, base)
                        assert advertised == v and base == data
                        assert isinstance(local.latest[1], WeightFile if disk else bytes)
                        assert b"".join(weight_chunks(local.latest[1])) == data
                        if v == 1:
                            assert delta and count < size // 20 and not direct_roles
                        if v == 2:
                            assert direct_roles == [b"W"]
                            async with learner_mirror.updated:
                                learner_mirror.recent[v] = digest, bytes(data)
                    raw_reader, raw_writer = await asyncio.open_connection("127.0.0.1", port)
                    raw_writer.write(token + b"W" + struct.pack("<q", -1))
                    assert struct.unpack("<qQ", await raw_reader.readexactly(16)) == (3, len(data))
                    assert await raw_reader.readexactly(len(data)) == data
                    raw_writer.close()
                    for role in (b"C", b"T"):
                        response, request = await asyncio.open_connection("127.0.0.1", port)
                        request.write(token + role + b"?")
                        assert await response.readexactly(2) == role + b"?"
                        request.close()
                    assert direct_roles == [b"W", b"C", b"T"]
                    if upstream == "zstd-with-legacy":
                        assert requested[:2] == [b"Z", b"D"]
                    else:
                        assert set(requested) == {b"Z" if upstream == "zstd" else b"D"}
                finally:
                    writer.close()
                    pull.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await pull
                    # Wake a mirror already waiting for the next publication when its client closed.
                    await publish(4, bytes(data))

    asyncio.run(asyncio.wait_for(exercise(), timeout=15))
    output = capsys.readouterr().out
    assert f"delta, raw={length}" in output and "Learner weight connection closed (ValueError)" in output


def test_disk_decoder_checks_size_and_end_of_stream(tmp_path):
    data = bytes(CHUNK * 3)
    digest = hashlib.sha256(data).digest()
    compressed = zlib.compress(data)
    for wire, size in [(compressed, len(data)), (compressed, len(data) - 1), (compressed[:-1], len(data)),
                       (compressed + b"extra", len(data))]:
        payload = WeightFile(tmp_path)
        payload.write(wire)
        payload.file.flush()
        if wire == compressed and size == len(data):
            assert b"".join(weight_chunks(payload.unpack(size, digest, False, None))) == data
        else:
            with pytest.raises(ValueError):
                payload.unpack(size, digest, False, None)


@pytest.mark.skipif(not Path("/dev/shm").is_dir() or not Path("/proc/meminfo").is_file(),
                    reason="Linux tmpfs cache")
def test_raw_cache_bounds_live_readers_and_preserves_weight_frames(tmp_path, monkeypatch):
    size = os.sysconf("SC_PAGE_SIZE") + 3
    relay = CollectorRelay(0, bytes(32), cache_dir=tmp_path, raw_cache_bytes=2 * (size - 3))
    data = os.urandom(size)
    class Writer:
        def write(self, packet):
            assert packet == struct.pack("<q", -1)
        async def drain(self):
            pass

    async def receive():
        reader = asyncio.StreamReader()
        reader.feed_data(struct.pack("<qQ", 7, size) + data)
        reader.feed_eof()
        version, digest, payload = await relay.receive_weights(reader, Writer(), b"W", -1)
        assert version == 7 and digest == hashlib.sha256(data).digest()
        assert payload.read_at(0, size) == data
        return payload

    def on_tmpfs(payload):
        return os.readlink(f"/proc/self/fd/{payload.file.fileno()}").startswith("/dev/shm/")

    pinned = asyncio.run(receive())
    assert on_tmpfs(pinned)
    assert not on_tmpfs(asyncio.run(receive()))

    _, packed = pinned.pack(None)
    assert not on_tmpfs(packed) and zlib.decompress(packed.read_at(0, len(packed))) == data
    del pinned
    assert on_tmpfs(asyncio.run(receive()))
    relay.memory_reserve_bytes = 1 << 60
    assert not on_tmpfs(asyncio.run(receive()))
    relay.memory_reserve_bytes = 0
    def full(*args):
        raise OSError("tmpfs exhausted")
    monkeypatch.setattr(os, "posix_fallocate", full)
    assert not on_tmpfs(asyncio.run(receive()))


def test_reset_reader_releases_previous_weight_while_error_is_retained(tmp_path):
    token = bytes(32)
    relay = CollectorRelay(0, token, cache_dir=tmp_path)
    payload = WeightFile(tmp_path)
    payload.write(b"policy")
    payload.file.flush()
    ref = weakref.ref(payload)
    digest = payload.digest()
    relay.latest = 7, payload
    relay.recent[7] = digest, payload
    del payload

    async def exercise():
        incoming = asyncio.StreamReader()
        incoming.feed_data(token + b"D" + REQUEST.pack(-1, bytes(32)))
        error = ConnectionResetError("client disconnected")

        class Writer:
            def write(self, packet):
                pass

            async def drain(self):
                relay.latest = -1, b""
                relay.recent.clear()
                relay.packed.clear()
                incoming.set_exception(error)

            def close(self):
                pass

        await relay.serve(incoming, Writer())
        # The transport may keep this error for other readers after the handler exits.
        assert incoming.exception() is error and ref() is None

    asyncio.run(exercise())
