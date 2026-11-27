import asyncio
import contextlib
import hashlib
import os
import struct

from collector_relay import CollectorRelay
from sts2rl.weight_delta import REQUEST, RESPONSE, unpack_weights


def test_chained_weight_relays_recover_and_route_trajectories(capsys):
    async def exercise():
        token = bytes(range(32))
        learner_mirror = CollectorRelay(0, token)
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
            local = CollectorRelay(origin.sockets[0].getsockname()[1], token, mirror.sockets[0].getsockname()[1])
            async with await asyncio.start_server(local.serve, "127.0.0.1", 0) as server:
                port = server.sockets[0].getsockname()[1]
                pull = asyncio.create_task(local.pull_weights())
                reader, writer = await asyncio.open_connection("127.0.0.1", port)
                writer.write(token + b"D")
                base, digest = None, bytes(32)
                data = bytearray(os.urandom(65536))
                try:
                    for v in range(4):
                        data[17] = v
                        await publish(v, bytes(data), corrupt=(v == 2))
                        writer.write(REQUEST.pack(v - 1, digest))
                        await writer.drain()
                        advertised, delta, size, count, digest = RESPONSE.unpack(await reader.readexactly(RESPONSE.size))
                        base = unpack_weights(await reader.readexactly(count), size, digest, delta, base)
                        assert advertised == v and base == data
                        assert isinstance(local.latest[1], bytes) and local.latest[1] == data
                        if v == 1:
                            assert delta and count < size // 20 and not direct_roles
                        if v == 2:
                            assert direct_roles == [b"W"]
                            async with learner_mirror.updated:
                                learner_mirror.recent[v] = digest, bytes(data)
                    for role in (b"C", b"T"):
                        response, request = await asyncio.open_connection("127.0.0.1", port)
                        request.write(token + role + b"?")
                        assert await response.readexactly(2) == role + b"?"
                        request.close()
                    assert direct_roles == [b"W", b"C", b"T"]
                finally:
                    writer.close()
                    pull.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await pull
                    # Wake a mirror already waiting for the next publication when its client closed.
                    await publish(4, bytes(data))

    asyncio.run(asyncio.wait_for(exercise(), timeout=15))
    output = capsys.readouterr().out
    assert "delta, raw=65536" in output and "Learner weight connection closed (ValueError)" in output
