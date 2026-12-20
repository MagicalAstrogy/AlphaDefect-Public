"""双机协同：远程采集机（A）把轨迹送给主线的学习进程（B），并从 B 取最新权重（2026-10-28 起，决策记录 155）。

- B（学习机）：train.py 在 cfg.bridge_port > 0 时起 BridgeServer，只监听 cfg.bridge_bind（内网地址），连接先发 32 字节口令
  （cfg.bridge_token_file 里的十六进制串，两台机器上各放一份，不进仓库），再发一个字节表明用途：
    b"T"：轨迹流——Downfall 整局先用一帧核对引擎和 ShadowverseBydMod 版本，服务端确认后连续发送轨迹帧。其他课程直接发送轨迹帧；
    b"W"：权重——客户端发 8 字节“我手上的版本”，服务端等到有更新的版本，回发 [版本 8 字节][长度 8 字节][权重文件原样字节]。
- A（采集机）：tools/remote/remote_actors.py 起若干采集进程（sts2rl.actor.run_actor，代码不改），一个线程把权重写到本机
  /dev/shm 的权重文件（采集进程照常每秒查一次），一个线程把采集进程的轨迹编码后送给 B。
- 编码不用 pickle（网络上的 pickle 能执行任意代码）：轨迹字典 → JSON 结构 + 一串 numpy 数组的原始字节，数组按 dtype/shape 还原，
  Ragged 按字段还原。数组负载使用 zlib 压缩，默认级别为 1，远端采集机可按带宽调整。
帧格式：b"SLS2" + 头长度（8 字节）+ 负载长度（8 字节）+ 头（JSON）+ 负载（zlib 压缩的数组字节）。
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import queue
import socket
import struct
import tempfile
import threading
import time
import zlib
from contextlib import nullcontext
from dataclasses import fields
from functools import partial
from pathlib import Path

import numpy as np

from .features import Ragged
from .weight_delta import REQUEST, RESPONSE, unpack_weights, unpack_zstd_blocks, zstd_module

MAGIC = b"SLS2"
TRAJECTORY_REVISION_ACK = b"Y"
_RAGGED_FIELDS = [f.name for f in fields(Ragged)]
_ALLOWED_DTYPES = {"bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64", "float16", "float32", "float64"}
MAX_FRAME = 512 << 20      # 单帧上限（一局整局约几 MB），防止对端发来畸形长度
WEIGHT_ROUTE_RETRY_S = 15
WEIGHT_ROUTE_IDLE_S = 45
WEIGHT_CODEC_RETRY_S = 60


def load_token(path: str) -> bytes:
    tok = bytes.fromhex(Path(path).read_text().strip())
    if len(tok) != 32:
        raise ValueError("口令应为 32 字节（64 个十六进制字符）")
    return tok


def trajectory_revision(cfg=None) -> str:
    """Fingerprint the engine and the Shadowverse boss rules used by native actors."""
    from sts2env.env import DEFAULT_DLL, DEFAULT_GAME_DIR

    with DEFAULT_DLL.open("rb") as native:
        engine_digest = hashlib.file_digest(native, "sha256").digest()
    game = Path(os.environ.get("STS2_GAME_DIR", DEFAULT_GAME_DIR))
    expansion = game / "mods" / "shadowversebydmod" / "shadowversebydmod.dll"
    try:
        with expansion.open("rb") as mod:
            mod_digest = hashlib.file_digest(mod, "sha256").digest()
    except FileNotFoundError:
        native = engine_digest
    else:
        native = hashlib.sha256(b"sts2-shadowverse-trajectory-v1\0" + engine_digest + mod_digest).digest()
    # Remote collectors can learn the Downfall stage from weights after their handshake.
    if cfg is not None and getattr(cfg, "fixed_boss_hands", False):
        native = hashlib.sha256(b"sts2-downfall-fixed-hands-v1\0" + native).digest()
    if cfg is not None and cfg.relic_coef != 0.05:
        native = hashlib.sha256(b"sts2-relic-reward-v1\0" + native + struct.pack("!d", cfg.relic_coef)).digest()
    if cfg is not None:
        if getattr(cfg, "downfall_rotation", False):
            from .rotation import RULE
            native = hashlib.sha256(RULE.encode() + b"\0" + native + struct.pack("!q", cfg.seed)).digest()
            if getattr(cfg, "rotation_balance_starts", False):
                from .rotation import START_RULE
                native = hashlib.sha256(START_RULE.encode() + b"\0" + native).digest()
            if getattr(cfg, "rotation_native80", False):
                from .rotation import NATIVE80_RULE
                native = hashlib.sha256(NATIVE80_RULE.encode() + b"\0" + native).digest()
        if getattr(cfg, "rotation_robust_value", False):
            from .rotation import CRITIC_RULE
            native = hashlib.sha256(CRITIC_RULE.encode() + b"\0" + native).digest()
        if getattr(cfg, "rotation_share_practice", False):
            native = hashlib.sha256(b"rotation-run-actions-v1\0" + native).digest()
        practice = getattr(cfg, "rotation_practice_distribution", [])
        if practice:
            native = hashlib.sha256(b"boss_class_v1\0" + native + struct.pack("!2d", *practice)).digest()
        if getattr(cfg, "downfall_rotation", False) and getattr(cfg, "downfall_combat_bank", ""):
            native = hashlib.sha256(b"practice_bound_hp_v1\0" + native).digest()
        build = getattr(cfg, "rotation_build_distribution", [])
        if build:
            native = hashlib.sha256(b"build_class_v1\0" + native + struct.pack("!2d", *build)).digest()
        preview = getattr(cfg, "rotation_preview_scale", 1.)
        if preview != 1.:
            native = hashlib.sha256(b"preview_class_v1\0" + native + struct.pack("!d", preview)).digest()
        choice = getattr(cfg, "rotation_choice_temperatures", [])
        if choice or getattr(cfg, "rotation_draft_exploration", False):
            from .config import choice_temperatures
            label = choice_temperatures(cfg)[0].encode("ascii") + b"\0"
            native = hashlib.sha256(label + native + struct.pack("!3d", *choice)).digest()
        if getattr(cfg, "rotation_mechanisms", False):
            from .mechanism import rule_for
            native = hashlib.sha256(rule_for(cfg).encode() + b"\0" + native).digest()
        potion = getattr(cfg, "run_potion_coef", .05)
        if getattr(cfg, "downfall_rotation", False) and potion != .05:
            native = hashlib.sha256(b"rotation-potion-cost-v1\0" + native + struct.pack("!d", potion)).digest()
        start = getattr(cfg, "milestone_from", None)
        if start is not None:
            native = hashlib.sha256(b"sts2-downfall-milestones-v1\0" + native
                                    + struct.pack("!2q", start, cfg.milestone_ramp)).digest()
        if getattr(cfg, "downfall_tempered_mix", 0.):
            params = (cfg.downfall_tempered_mix, cfg.downfall_macro_temperature, cfg.downfall_combat_temperature)
            native = hashlib.sha256(b"sts2-downfall-tempered-policy-v1\0" + native + struct.pack("!3d", *params)).digest()
            if getattr(cfg, "downfall_class_sampling", False):
                native = hashlib.sha256(b"sts2-downfall-class-map-v2\0" + native).digest()
                control = getattr(cfg, "downfall_sampling_control", None)
                if control:
                    native = hashlib.sha256(b"sts2-downfall-control-v1\0" + native + struct.pack("!4d", *control)).digest()
        mix = getattr(cfg, "downfall_failure_mix", 0.)
        if mix:
            native = hashlib.sha256(b"sts2-downfall-loss-sampling-v1\0" + native + struct.pack("!d", mix)).digest()
        prior = getattr(cfg, "downfall_failure_prior", None)
        if prior:
            from .downfall import practice_history
            practice_history(prior)
            counts = json.dumps(prior, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            native = hashlib.sha256(b"sts2-downfall-practice-prior-v1\0" + native + counts).digest()
        rematch = getattr(cfg, "downfall_rematch_fraction", 0.)
        if rematch:
            native = hashlib.sha256(b"sts2-downfall-rematches-v1\0" + native + struct.pack("!d", rematch)).digest()
        if getattr(cfg, "downfall_unseen_first", False):
            native = hashlib.sha256(b"sts2-downfall-unseen-first-v1\0" + native).digest()
        fractions = (cfg.downfall_chain_fraction, cfg.downfall_second_fraction)
        if fractions != (0.10, 0.0):
            native = hashlib.sha256(b"sts2-downfall-practice-v1\0" + native + struct.pack("!2d", *fractions)).digest()
    if cfg is None or not (cfg.deck_size_limit or cfg.boss_end_hp_penalty):
        return native.hex()
    factors = [cfg.run_hp_shaping, cfg.deck_size_limit, cfg.deck_over_coef, cfg.boss_end_hp_penalty, cfg.act3_boss_reward]
    # Collectors must agree on whether the first boss of the Act 3 pair charges HP.
    rules = b"sts2-run-rewards-v2\0" if cfg.boss_end_hp_penalty else b"sts2-run-rewards-v1\0"
    return hashlib.sha256(rules + native + struct.pack("!5d", *factors)).hexdigest()


# ---------------------------------------------------------------- 编码
def encode(obj, *, compression_level: int = 1) -> bytes:
    arrays: list[np.ndarray] = []

    def enc(x):
        if isinstance(x, np.ndarray):
            a = np.ascontiguousarray(x)
            arrays.append(a)
            return {"__a": len(arrays) - 1, "dt": a.dtype.str, "sh": list(a.shape)}
        if isinstance(x, Ragged):
            return {"__r": {k: enc(getattr(x, k)) for k in _RAGGED_FIELDS}}
        if isinstance(x, dict):
            return {"__d": [[enc(k), enc(v)] for k, v in x.items()]}
        if isinstance(x, (list, tuple)):
            return [enc(v) for v in x]
        if isinstance(x, np.generic):
            return x.item()
        if x is None or isinstance(x, (bool, int, float, str)):
            return x
        raise TypeError(f"轨迹里有不支持的类型 {type(x)}")

    head = json.dumps(enc(obj), ensure_ascii=False, separators=(",", ":")).encode()
    payload = zlib.compress(b"".join(a.tobytes() for a in arrays), compression_level)
    sizes = json.dumps([a.nbytes for a in arrays]).encode()
    head = struct.pack("<Q", len(sizes)) + sizes + head
    return MAGIC + struct.pack("<QQ", len(head), len(payload)) + head + payload


def decode(head: bytes, payload: bytes):
    (ns,) = struct.unpack_from("<Q", head, 0)
    sizes = json.loads(head[8:8 + ns])
    tree = json.loads(head[8 + ns:])
    raw = zlib.decompress(payload, bufsize=max(1, sum(sizes)))
    if len(raw) != sum(sizes):
        raise ValueError("负载长度与数组大小对不上")
    offs = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)

    def dec(x):
        if isinstance(x, dict):
            if "__a" in x:
                dt = np.dtype(x["dt"])
                if dt.name not in _ALLOWED_DTYPES:
                    raise ValueError(f"不允许的数组类型 {dt}")
                i = int(x["__a"])
                return np.frombuffer(raw, dtype=dt, count=int(np.prod(x["sh"], dtype=np.int64)), offset=int(offs[i])).reshape(x["sh"]).copy()
            if "__r" in x:
                return Ragged(**{k: dec(v) for k, v in x["__r"].items() if k in _RAGGED_FIELDS})
            if "__d" in x:
                return {dec(k): dec(v) for k, v in x["__d"]}
            raise ValueError("未知的对象标记")
        if isinstance(x, list):
            return [dec(v) for v in x]
        return x

    return dec(tree)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n); view = memoryview(buf); got = 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("对端关闭了连接")
        got += k
    return bytes(buf)


def _revision_matches(sock: socket.socket, hello: bytes) -> bool:
    # The control frame has ordinary SLS2 framing, so a trajectory relay can forward it.
    # Compare only its fixed-size metadata and consume the small, unused array body.
    header_size, _ = struct.unpack_from("<QQ", hello, 4)
    prefix = _recv_exact(sock, 20)
    received_size, payload_size = struct.unpack_from("<QQ", prefix, 4)
    if prefix[:4] != MAGIC or received_size != header_size or not 0 < payload_size <= 64:
        return False
    if _recv_exact(sock, header_size) != hello[20:20 + header_size]:
        return False
    _recv_exact(sock, payload_size)
    return True


def recv_frame(sock: socket.socket):
    if _recv_exact(sock, 4) != MAGIC:
        raise ValueError("帧头不对")
    hl, pl = struct.unpack("<QQ", _recv_exact(sock, 16))
    if hl > MAX_FRAME or pl > MAX_FRAME:
        raise ValueError("帧过大")
    return decode(_recv_exact(sock, hl), _recv_exact(sock, pl)), 20 + hl + pl


# ---------------------------------------------------------------- B：服务端
class BridgeServer:
    """学习进程里的桥：收远程轨迹放进 put(item)（阻塞即反压），向远程发最新权重文件。stats() 给日志用。"""

    def __init__(self, bind: str, port: int, token: bytes, put, weights_path: Path, archetype_path: Path | None = None,
                 *, native_revision: str | None = None, drop_full: bool = False):
        self.drop_full = drop_full
        self.full_trajs = self.full_steps = 0
        self.token, self.put, self.weights_path = token, put, Path(weights_path)
        self.archetype_path = archetype_path
        self.revision_hello = encode(["native_revision", native_revision]) if native_revision is not None else None
        self.published = (-1, b"")
        self.lock = threading.Lock()
        self.n_traj = self.n_steps = self.n_bytes = self.n_bad = 0
        self.conns = 0
        self.last_seen = 0.0
        self.sock = socket.create_server((bind, port), reuse_port=False)
        threading.Thread(target=self._accept, daemon=True, name="bridge-accept").start()

    def set_version(self, v: int, wire: bytes | None = None) -> None:
        # An immutable version/payload pair is shared by all collectors, including slow readers.
        self.published = (v, wire if wire is not None else self.weights_path.read_bytes())

    def stats(self) -> dict:
        with self.lock:
            out = {"remote_trajs": self.n_traj, "remote_steps": self.n_steps, "remote_mb": round(self.n_bytes / 2**20, 1),
                   "remote_bad": self.n_bad, "remote_conns": self.conns, "remote_idle_s": round(time.time() - self.last_seen, 1) if self.last_seen else None}
            if self.drop_full:
                out.update(remote_full_dropped_trajs=self.full_trajs, remote_full_dropped_steps=self.full_steps)
                self.full_trajs = self.full_steps = 0
            self.n_traj = self.n_steps = self.n_bytes = 0
        return out

    def _accept(self) -> None:
        while True:
            try:
                c, addr = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(c, addr), daemon=True, name=f"bridge-{addr[0]}").start()

    def _serve(self, c: socket.socket, addr) -> None:
        counted = False
        try:
            c.settimeout(30)
            tok = _recv_exact(c, 32)
            if not hmac.compare_digest(tok, self.token):
                print(f"桥：{addr[0]} 口令不对，断开", flush=True)
                return
            role = _recv_exact(c, 1)
            c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            if role == b"T" and self.revision_hello is not None:
                if not _revision_matches(c, self.revision_hello):
                    with self.lock:
                        self.n_bad += 1
                    print(f"桥：{addr[0]} 整局采集原生版本与学习端不一致，断开", flush=True)
                    return
                c.sendall(TRAJECTORY_REVISION_ACK)
            c.settimeout(None)
            with self.lock:
                self.conns += 1
            counted = True
            channel = {b"T": "轨迹", b"W": "权重", b"C": "体系课程"}.get(role, "未知")
            print(f"桥：{addr[0]} 已连上（{channel}）", flush=True)
            if role == b"T":
                while True:
                    try:
                        item, nb = recv_frame(c)
                        if not isinstance(item, (list, tuple)) or len(item) != 3 or item[0] != "traj" or not isinstance(item[2], dict):
                            raise ValueError("帧内容不是轨迹")
                    except (ConnectionError, OSError):
                        raise
                    except Exception as e:      # 坏帧：记下来、断开（对端会重连），不影响学习
                        with self.lock:
                            self.n_bad += 1
                        print(f"桥：{addr[0]} 坏帧，断开：{e}", flush=True)
                        return
                    with self.lock:
                        self.n_traj += 1; self.n_steps += int(item[2].get("len", 0)); self.n_bytes += nb; self.last_seen = time.time()
                    if self.drop_full:
                        item[2]["lossy_transport"] = True
                    try:
                        self.put(("traj", int(item[1]), item[2]))
                    except queue.Full:
                        if not self.drop_full:
                            raise
                        with self.lock:
                            self.full_trajs += 1
                            self.full_steps += item[2]["len"]
            elif role == b"C" and self.archetype_path is not None:
                # The evaluator can rotate between two weight publications.
                while _recv_exact(c, 1) == b"?":
                    state = json.loads(self.archetype_path.read_text(encoding="utf-8"))
                    c.sendall(encode(state))
            elif role == b"W":
                while True:
                    have = struct.unpack("<q", _recv_exact(c, 8))[0]
                    while self.published[0] <= have:
                        time.sleep(0.2)
                    version, data = self.published
                    c.sendall(struct.pack("<qQ", version, len(data)))
                    c.sendall(data)
                    del data
        except (ConnectionError, OSError) as e:
            print(f"桥：{addr[0]} 断开：{e}", flush=True)
        finally:
            if counted:
                with self.lock:
                    self.conns -= 1
            try:
                c.close()
            except OSError:
                pass


# ---------------------------------------------------------------- A：客户端
def _connect(host: str, port: int, token: bytes, role: bytes) -> socket.socket:
    s = socket.create_connection((host, port), timeout=30)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    s.sendall(token + role)
    s.settimeout(None)
    return s


def archetypes_loop(host, port, token, run_dir, character, stop, status):
    """Keep the collector's run state in sync before actors sample their next episode."""
    from .archetypes import _atomic_write_json, normalize_character, state_path
    previous = None
    while not stop.is_set():
        try:
            with _connect(host, port, token, b"C") as sock:
                while not stop.is_set():
                    sock.sendall(b"?")
                    state, _ = recv_frame(sock)
                    if normalize_character(state.get("character", "")) != normalize_character(character):
                        raise ValueError("Collector and learner archetype characters differ")
                    if state != previous:
                        _atomic_write_json(state_path(run_dir), state)
                        previous = state
                        status["archetype_epoch"] = state["epoch"]
                        status["archetype_phase"] = state["phase"]
                    stop.wait(1)
        except (OSError, ValueError, ConnectionError) as exc:
            status["archetype_error"] = str(exc)
            stop.wait(3)


def _install_zstd_weights(sock, path, size, wire_bytes, digest, delta):
    if not 0 < wire_bytes <= MAX_FRAME or delta not in (0, 1):
        raise ValueError("Invalid zstd weight header")

    def chunks():
        remaining = wire_bytes
        while remaining:
            data = _recv_exact(sock, min(64 << 10, remaining))
            remaining -= len(data)
            yield data

    checksum = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name+".", delete=False) as dest:
        pending = Path(dest.name)
    try:
        with (path.open("rb") if delta else nullcontext()) as base, pending.open("wb") as dest:
            if base is not None and path.stat().st_size != size:
                raise ValueError("Weight delta base size differs")
            read_base = (lambda offset, length: base.read(length)) if base is not None else None
            for raw in unpack_zstd_blocks(chunks(), size, read_base):
                checksum.update(raw)
                dest.write(raw)
            if checksum.digest() != digest:
                raise ValueError("Weight snapshot hash differs")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def weights_loop(host: str, port: int, token: bytes, path: Path, stop: threading.Event, status: dict,
                 deltas: bool = False, *, direct_port: int | None = None, codec: str = "zlib") -> None:
    """一直从 B 取最新权重，原子地写到 path（采集进程照常读这个文件）。断线就重连。"""
    have = -1
    digest = bytes(32)
    use_zstd = codec == "zstd" and zstd_module() is not None
    deltas = deltas or codec == "zstd"
    has_direct = direct_port not in (None, port)
    retry_direct = 0.0
    fallback_since = None
    retry_zstd = {}
    while not stop.is_set():
        now = time.monotonic()
        direct = has_direct and now >= retry_direct
        endpoint = direct_port if direct else port
        role = b"W"
        if deltas:
            role = b"Z" if use_zstd and now >= retry_zstd.get(endpoint, 0) else b"D"
        installed_here = False
        try:
            with _connect(host, endpoint, token, role) as s:
                while not stop.is_set():
                    if has_direct:
                        # A quiet fallback mirror can hold the last version indefinitely.
                        wait = WEIGHT_ROUTE_IDLE_S if direct else max(.1, retry_direct - time.monotonic())
                        s.settimeout(wait)
                    if deltas:
                        s.sendall(REQUEST.pack(have, digest))
                        v, delta, size, n, new_digest = RESPONSE.unpack(_recv_exact(s, RESPONSE.size))
                    else:
                        s.sendall(struct.pack("<q", have))
                        v, n = struct.unpack("<qQ", _recv_exact(s, 16))
                    if n > MAX_FRAME:
                        raise ValueError("权重过大")
                    if has_direct:
                        # Give an in-progress body its own inactivity limit, even if the
                        # timer to retry the preferred route expires during this download.
                        s.settimeout(WEIGHT_ROUTE_IDLE_S)
                    if not direct and fallback_since is not None and v < have and time.monotonic()-fallback_since < 2*WEIGHT_ROUTE_RETRY_S:
                        # A mirror can lag the direct path. Bound the grace period so a
                        # genuinely rewound learner can still resume after an outage.
                        stop.wait(1)
                        break
                    started = time.monotonic()
                    try:
                        if role == b"Z":
                            _install_zstd_weights(s, path, size, n, new_digest, delta)
                            raw_size = size
                        else:
                            data = _recv_exact(s, n)
                            if deltas:
                                data = unpack_weights(data, size, new_digest, delta, path.read_bytes() if delta else None)
                            tmp = path.with_suffix(".tmp")
                            tmp.write_bytes(data)
                            tmp.replace(path)
                            raw_size = len(data)
                            del data
                    except (ConnectionError, TimeoutError):
                        raise
                    except (OSError, ValueError, zlib.error):
                        have, digest = -1, bytes(32)
                        raise
                    if deltas:
                        digest = new_digest
                        status["weight_delta"] = bool(delta)
                    have = v
                    installed_here = True
                    if direct:
                        fallback_since = None
                    status.update(version=v, weights_t=time.time(), weight_wire_bytes=n, weight_file_bytes=raw_size,
                                  weight_codec={b"Z": "zstd", b"D": "zlib", b"W": "raw"}[role],
                                  weight_route="direct" if direct else "relay", weight_port=endpoint,
                                  weight_transfer_s=round(time.monotonic() - started, 2))
                    now = time.monotonic()
                    if (has_direct and not direct and now >= retry_direct) or (use_zstd and role == b"D" and now >= retry_zstd[endpoint]):
                        break
        except Exception as e:
            status["weights_err"] = f"{time.strftime('%H:%M:%S')} {e}"
            if role == b"Z" and not installed_here and not isinstance(e, TimeoutError):
                retry_zstd[endpoint] = time.monotonic() + WEIGHT_CODEC_RETRY_S
            elif direct:
                now = time.monotonic()
                retry_direct = now + WEIGHT_ROUTE_RETRY_S
                if fallback_since is None:
                    fallback_since = now
            elif not (has_direct and time.monotonic() >= retry_direct):
                stop.wait(3)


def traj_loop(host: str, port: int, token: bytes, q, stop: threading.Event, status: dict,
              compression_level: int = 1, *, native_revision: str | None = None) -> None:
    """从本机采集进程的队列取轨迹，编码后送给 B。断线时停下来重连（采集进程会被队列反压挡住）。"""
    encode_trajectory = encode if compression_level == 1 else partial(encode, compression_level=compression_level)
    hello = encode(["native_revision", native_revision]) if native_revision is not None else None
    status["trajectory_compression_level"] = compression_level
    pending = None
    while not stop.is_set():
        try:
            with _connect(host, port, token, b"T") as s:
                if hello is not None:
                    s.settimeout(30)
                    s.sendall(hello)
                    if _recv_exact(s, 1) != TRAJECTORY_REVISION_ACK:
                        raise ConnectionError("学习端没有确认整局采集引擎版本")
                    s.settimeout(None)
                status["connected"] = True
                while not stop.is_set():
                    if pending is None:
                        try:
                            item = q.get(timeout=1.0)
                        except Exception:
                            continue
                        if item[0] != "traj":       # 采集进程出错：记在本机，不送给 B（否则 B 的学习进程会因此退出）
                            status["actor_err"] = f"{time.strftime('%H:%M:%S')} 采集进程 {item[1]}：{str(item[2])[-300:]}"
                            status.setdefault("actor_errs", 0); status["actor_errs"] += 1
                            continue
                        pending = encode_trajectory(item)
                    s.sendall(pending)
                    status["sent"] = status.get("sent", 0) + 1; status["sent_mb"] = status.get("sent_mb", 0.0) + len(pending) / 2**20
                    pending = None
        except Exception as e:
            status["connected"] = False
            status["traj_err"] = f"{time.strftime('%H:%M:%S')} {e}"
            stop.wait(3)
