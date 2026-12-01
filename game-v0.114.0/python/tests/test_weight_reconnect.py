import asyncio
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from sts2rl import bridge


def check_transfer(tmp_path, outage):
    file = Path(__file__).resolve().parents[2] / "tools/remote/collector_relay.py"
    spec = importlib.util.spec_from_file_location("reconnect_relay", file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    token = bytes(range(32))
    path = tmp_path / "weights.pt"
    stop = threading.Event()
    status = {}

    async def publish(relay, version):
        raw = bytes([version]) * 10000
        async with relay.updated:
            relay.recent[version] = hashlib.sha256(raw).digest(), raw
            relay.latest = version, raw
            relay.packed.clear()
            relay.updated.notify_all()

    async def exercise():
        direct, mirror = (module.CollectorRelay(0, token) for _ in range(2))
        await publish(direct, 7)
        await publish(mirror, 6)
        rejected = False

        async def serve_direct(reader, writer):
            nonlocal rejected
            if outage == "codec_rejected" and not rejected:
                assert await reader.readexactly(33) == token + b"Z"
                rejected = True
                writer.close()
                await writer.wait_closed()
            else:
                await direct.serve(reader, writer)

        async with await asyncio.start_server(serve_direct, "127.0.0.1", 0) as preferred, \
                await asyncio.start_server(mirror.serve, "127.0.0.1", 0) as fallback:
            port = preferred.sockets[0].getsockname()[1]
            calls = []
            original = bridge._connect

            def connect(host, target, key, role):
                if target == port:
                    calls.append(role)
                    if len(calls) == 1 and outage == "connection_refused":
                        raise ConnectionRefusedError("Preferred listener is restarting")
                return original(host, target, key, role)

            client = threading.Thread(target=bridge.weights_loop, daemon=True,
                                      args=("127.0.0.1", fallback.sockets[0].getsockname()[1], token, path, stop, status),
                                      kwargs={"direct_port": port, "codec": "zstd"})
            with patch.object(bridge, "_connect", connect):
                client.start()
                try:
                    while status.get("version") != 7:
                        await asyncio.sleep(.01)
                    assert status["weight_route"] == "direct" and path.read_bytes() == bytes([7]) * 10000
                    expected = b"Z" if outage == "connection_refused" else b"D"
                    assert calls == [b"Z", expected]
                    assert status["weight_codec"] == ("zstd" if expected == b"Z" else "zlib")
                finally:
                    stop.set()
                    await publish(direct, 8)
                    await publish(mirror, 8)
                    await asyncio.to_thread(client.join, 3)

    with patch.object(bridge, "WEIGHT_ROUTE_RETRY_S", .1):
        asyncio.run(asyncio.wait_for(exercise(), 12))


@unittest.skipIf(bridge.zstd_module() is None, "optional zstd support")
class WeightReconnectTest(unittest.TestCase):
    def test_unavailable_listener_retries_zstd(self):
        with tempfile.TemporaryDirectory() as directory:
            check_transfer(Path(directory), "connection_refused")

    def test_peer_rejecting_zstd_falls_back_to_zlib(self):
        with tempfile.TemporaryDirectory() as directory:
            check_transfer(Path(directory), "codec_rejected")


if __name__ == "__main__":
    unittest.main()
