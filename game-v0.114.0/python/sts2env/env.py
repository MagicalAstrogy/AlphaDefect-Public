"""引擎进程的封装。每个进程只能跑一局（游戏逻辑是单例），并行靠多进程。"""
from __future__ import annotations

import json
import os
import selectors
import shutil
import struct
import subprocess
import time
from pathlib import Path
from typing import Any, Sequence

from .protocol import Obs, parse

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DLL = Path(os.environ.get("STS2_DLL", REPO / "engine" / "Sts2Headless" / "bin" / "Release" / "net9.0" / "Sts2Headless.dll"))
_HOME_DOTNET = Path.home() / ".dotnet" / "dotnet"
DOTNET = Path(os.environ["STS2_DOTNET"]) if "STS2_DOTNET" in os.environ else (_HOME_DOTNET if _HOME_DOTNET.exists() else Path(shutil.which("dotnet") or "dotnet"))
_BUNDLED_GAME_DIR = REPO / "game" / "v0.114.0"
DEFAULT_GAME_DIR = _BUNDLED_GAME_DIR if _BUNDLED_GAME_DIR.exists() else (Path.home() / ".local" / "share" / "sls2" / "game" / "v0.114.0")
# Rust 引擎（rust-engine/，`sts2-serve frames` 与 C# 的 serve 同协议）；租用机上放 musl 静态版，用 STS2_RUST_BIN 指定
RUST_BIN = Path(os.environ.get("STS2_RUST_BIN", REPO / "rust-engine" / "target" / "release" / "sts2-serve"))
ENGINES = ("csharp", "rust")


class EngineError(RuntimeError):
    """引擎报告的错误（请求非法或游戏逻辑异常）。进程仍可继续使用。"""


def default_engine() -> str:
    """没有显式指定时用哪个引擎：环境变量 STS2_ENGINE（csharp / rust），默认 C#。"""
    return os.environ.get("STS2_ENGINE", "csharp")


class _Process:
    def __init__(self, dll: Path, log: Any, engine: str = "csharp"):
        if engine not in ENGINES:
            raise ValueError(f"未知引擎 {engine}（可选 {ENGINES}）")
        if engine == "rust":
            # Rust 引擎不支持候选文字（labels）、中途开局（act_start）与路线摘要（route_summary），见 frames.rs
            cmd, env = [str(RUST_BIN), "frames"], None
        else:
            cmd = [str(DOTNET), str(dll), "serve"]
            env = dict(os.environ, DOTNET_ROOT=str(DOTNET.parent), DOTNET_CLI_TELEMETRY_OPTOUT="1",
                       DOTNET_TieredPGO="1", DOTNET_EnableWriteXorExecute="0")
            env.setdefault("STS2_GAME_DIR", str(DEFAULT_GAME_DIR))
            env.setdefault("STS2_VOCAB", str(REPO / "engine" / "catalog" / "vocab.txt"))
            env.setdefault("STS2_NO_DOWNSIDE_RELICS", str(REPO / "engine" / "catalog" / "no_downside_relics.txt"))
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, env=env, bufsize=0)

    def send(self, req: dict) -> None:
        data = self.command(req)
        sent = self.p.stdin.write(data)
        while sent < len(data):
            remainder = self.p.stdin.write(memoryview(data)[sent:])
            if not remainder:
                raise BrokenPipeError("Engine stdin did not accept the request")
            sent += remainder
        self.p.stdin.flush()

    @staticmethod
    def command(req: dict) -> bytes:
        return (json.dumps(req, ensure_ascii=False) + "\n").encode("utf-8")

    def recv(self) -> bytes:
        head = self._read(4)
        (n,) = struct.unpack("<i", head)
        body = self._read(n)
        if n >= 4 and struct.unpack_from("<i", body)[0] == -1:
            raise EngineError(body[4:].decode("utf-8"))
        return body

    def _read(self, n: int) -> bytes:
        chunks, got = [], 0
        while got < n:
            c = self.p.stdout.read(n - got)
            if not c:
                raise EngineError(f"引擎进程已退出（返回码 {self.p.poll()}）")
            chunks.append(c)
            got += len(c)
        return b"".join(chunks)

    def close(self) -> None:
        try:
            if self.p.poll() is None:
                self.send({"op": "close"})
                self.p.wait(timeout=5)
        except Exception:
            self.p.kill()
            self.p.wait()
        finally:
            self.p.stdin.close()
            self.p.stdout.close()


class Sts2Env:
    """单个引擎进程。

    reset_run(character, ascension, seed)：整局模式，从 Neow 开始。
    reset_combat(spec)：战斗模式，按 CombatSpec 直接开一场战斗，战斗结束即 done。
    step(action)：action 为候选下标（0 .. obs.num_actions-1）。
    """

    def __init__(self, dll: Path = DEFAULT_DLL, labels: bool = False, log: Any = subprocess.DEVNULL, engine: str | None = None):
        self.engine = engine or default_engine()
        self._proc = _Process(dll, log, self.engine)
        self.labels = labels

    def reset_run(self, character: str, ascension: int, seed: str, snapshots: bool = False, **extra: Any) -> Obs:
        self._proc.send({"op": "reset", "mode": "run", "character": character, "ascension": ascension,
                         "seed": seed, "labels": self.labels, "snapshots": snapshots, **extra})
        return parse(self._proc.recv())

    def reset_combat(self, spec: dict) -> Obs:
        self._proc.send({"op": "reset", "mode": "combat", "spec": spec, "labels": self.labels})
        return parse(self._proc.recv())

    def step(self, action: int) -> Obs:
        self._proc.send({"op": "step", "action": int(action)})
        return parse(self._proc.recv())

    def vocab(self) -> list[str]:
        self._proc.send({"op": "vocab"})
        return self._proc.recv().decode("utf-8").split("\n")

    def player(self) -> dict:
        """当前玩家快照（{"snapshot": JSON 文本, "act", "floor"}），牌组前瞻用；不走一步。"""
        self._proc.send({"op": "player"})
        return json.loads(self._proc.recv().decode("utf-8"))

    # ---- 局面复制（C# 引擎，engine/Sts2Headless/Engine/Clone/；Rust 引擎不支持，会报 EngineError）。
    # 训练时在线推演的用法：在决策点 snapshot(0)，每个推演 restore(0, reseed=s, first=a) 后自己走，推完 restore(0) 回到决策点接着走。
    # 示例与自检见 tools/clone/env_fork_demo.py。

    def snapshot(self, slot: int = 0) -> dict:
        """把当前局面（上一个回复之后的样子）存进槽位 slot，返回 {"slot", "objects", "ms"}。同一槽位再存会覆盖。不走一步。"""
        self._proc.send({"op": "snapshot", "slot": int(slot)})
        return json.loads(self._proc.recv().decode("utf-8"))

    def restore(self, slot: int = 0, reseed: int | None = None, first: int | None = None, replay: Sequence[int] | None = None,
                **extra: Any) -> Obs:
        """恢复到槽位 slot 的快照（快照本身不变，可反复恢复），返回恢复后的观测。之后依次：
        replay（再重放这些动作）、reseed（换掉以后的全部随机数、重洗抽牌堆：只换玩家看不到的未来）、first（reseed 之后走这一步）。
        引擎只在带 reseed 时才认 first；这里不带 reseed 而给了 first 时，改为恢复之后单独 step(first)，语义仍是“恢复后走这一步”。
        extra 原样并进请求（可选开关：keep_top、auto_single、snapshot 等，见 engine/Sts2Headless/Server.cs 顶部）。"""
        req: dict = {"op": "restore", "slot": int(slot), **extra}
        if replay:
            req["replay"] = [int(x) for x in replay]
        if reseed is not None:
            req["reseed"] = int(reseed) & 0xFFFFFFFF
            if first is not None:
                req["first"] = int(first)
        self._proc.send(req)
        o = parse(self._proc.recv())
        if first is not None and reseed is None:
            o = self.step(first)
        return o

    def drop(self, slot: int | None = None) -> dict:
        """丢掉槽位 slot 的快照（None 为全部），释放内存。返回 {"dropped", "slots"}。"""
        self._proc.send({"op": "drop"} if slot is None else {"op": "drop", "slot": int(slot)})
        return json.loads(self._proc.recv().decode("utf-8"))

    def close(self) -> None:
        self._proc.close()

    def __enter__(self): return self
    def __exit__(self, *exc): self.close()


class VecEnv:
    """N 个引擎进程。请求先全部发出、再依次读取，各进程并行计算。"""

    def __init__(self, n: int, dll: Path = DEFAULT_DLL, labels: bool = False, log: Any = subprocess.DEVNULL,
                 engine: str | None = None, *, recycle_anon_mib: int = 0, trim_anon_mib: int = 0):
        if recycle_anon_mib < 0 or (recycle_anon_mib and not Path("/proc/self/status").is_file()):
            raise ValueError("A simulator memory limit requires Linux procfs and a nonnegative MiB value")
        if trim_anon_mib < 0 or (trim_anon_mib and
                (trim_anon_mib >= recycle_anon_mib or (engine or default_engine()) != "csharp")):
            raise ValueError("Managed heap trimming requires a C# simulator and a threshold below its recycle limit")
        self._trim_anon_kib = trim_anon_mib * 1024
        self._recycle_anon_kib = recycle_anon_mib * 1024
        self._args = (dll, labels, log, engine or default_engine())
        self.envs = [Sts2Env(*self._args) for _ in range(n)]
        self._pending: set[int] = set()
        self._sel: selectors.BaseSelector | None = None
        self._failed: dict[int, EngineError] = {}      # 请求发不出去（进程已退出）的，下一次 recv_ready 当作引擎报错返回
        self._writes: dict[int, memoryview] = {}

    def __len__(self) -> int:
        return len(self.envs)

    def _all(self, reqs: Sequence[dict | None]) -> list[Obs | None]:
        for e, r in zip(self.envs, reqs):
            if r is not None:
                e._proc.send(r)
        return [parse(e._proc.recv()) if r is not None else None for e, r in zip(self.envs, reqs)]

    def reset(self, reqs: Sequence[dict]) -> list[Obs]:
        """reqs[i] 为 {"mode": "run", "character": ..., ...} 或 {"mode": "combat", "spec": {...}}。"""
        return self._all([dict(r, op="reset", labels=self.envs[i].labels) for i, r in enumerate(reqs)])

    def reset_some(self, reqs: dict[int, dict]) -> dict[int, Obs]:
        """只重置部分进程：reqs 为 {进程下标: 请求}。"""
        full: list[dict | None] = [None] * len(self.envs)
        for i, r in reqs.items():
            full[i] = dict(r, op="reset", labels=self.envs[i].labels)
        out = self._all(full)
        return {i: out[i] for i in reqs}

    def step(self, actions: Sequence[int | None]) -> list[Obs | None]:
        """actions[i] 为 None 的进程本轮不动。"""
        return self._all([None if a is None else {"op": "step", "action": int(a)} for a in actions])

    # ---- 异步接口：各进程各自推进，谁先算完先处理谁，避免同步步进时等最慢的进程

    def _selector(self) -> selectors.BaseSelector:
        if self._sel is None:
            self._sel = selectors.DefaultSelector()
            for i, env in enumerate(self.envs):
                self._sel.register(env._proc.p.stdout, selectors.EVENT_READ, i)
        return self._sel

    @staticmethod
    def _write_available(stream, data: memoryview) -> memoryview:
        try:
            return data[os.write(stream.fileno(), data):]
        except BlockingIOError:
            return data

    def _finish_write(self, i: int) -> None:
        stream = self.envs[i]._proc.p.stdin
        self._sel.unregister(stream)
        del self._writes[i]
        os.set_blocking(stream.fileno(), True)

    def _send_reset(self, i: int, req: dict) -> None:
        # A newly recycled simulator can spend several seconds starting the CLR before
        # it reads its first snapshot. A full stdin pipe must not stall the other games.
        proc = self.envs[i]._proc
        data = proc.command(req)
        stream = proc.p.stdin
        os.set_blocking(stream.fileno(), False)
        try:
            remaining = self._write_available(stream, memoryview(data))
            if remaining:
                self._selector().register(stream, selectors.EVENT_WRITE, i)
                self._writes[i] = remaining
        finally:
            if i not in self._writes:
                os.set_blocking(stream.fileno(), True)

    def send(self, i: int, req: dict) -> None:
        """向第 i 个进程发请求（{"op": "step", "action": a} 或 reset 请求），不等待结果。"""
        if req.get("op") == "reset":
            req = dict(req, labels=self.envs[i].labels)
            if self._recycle_anon_kib and self._sel is not None and i not in self._pending:
                self._prepare_actor_reset(i, req)
        try:
            if i in self._writes:
                raise RuntimeError("A request is still being written to this simulator")
            if os.name == "posix" and req.get("op") == "reset":
                self._send_reset(i, req)
            else:
                self.envs[i]._proc.send(req)
        except OSError as e:
            # 引擎进程在两次请求之间退出了（被外面结束等）：写管道报 BrokenPipeError。原来异常一路抛出、整轮评测作废；
            # 现在换一个新进程，这一局在下一次 recv_ready 里按引擎报错返回（调用方结束这一局、照常开下一局）
            self._respawn(i)
            self._failed[i] = EngineError(f"引擎进程已退出，请求发不出去（{type(e).__name__}）")
        self._pending.add(i)

    def send_step(self, i: int, action: int) -> None:
        self.send(i, {"op": "step", "action": int(action)})

    def recv_ready(self, timeout: float | None = None) -> list[tuple[int, Obs | EngineError]]:
        """等到至少一个进程有结果，返回所有已就绪的 (进程下标, 观测)。
        引擎报错时观测换成 EngineError（调用方结束这一局、重新开局即可）；进程已退出的先换一个新进程。"""
        if not self._pending:
            return []
        if self._failed:
            out = [(i, self._failed.pop(i)) for i in list(self._failed) if i in self._pending]
            self._failed.clear()
            for i, _ in out:
                self._pending.discard(i)
            if out:
                return out
        selector = self._selector()
        deadline = time.monotonic() + timeout if timeout is not None else None
        while True:
            out = []
            events = selector.select(timeout)
            handled_write = False
            for key, mask in events:
                i = key.data
                if i not in self._pending:
                    continue
                proc = self.envs[i]._proc
                if mask & selectors.EVENT_WRITE:
                    if key.fileobj is not proc.p.stdin or i not in self._writes:
                        continue
                    handled_write = True
                    try:
                        remaining = self._write_available(key.fileobj, self._writes[i])
                    except OSError as exc:
                        self._respawn(i)
                        self._pending.discard(i)
                        out.append((i, EngineError(f"Engine input failed: {exc}")))
                    else:
                        if remaining:
                            self._writes[i] = remaining
                        else:
                            self._finish_write(i)
                    continue
                if key.fileobj is not proc.p.stdout:
                    continue
                self._pending.discard(i)
                try:
                    out.append((i, parse(proc.recv())))
                except EngineError as e:
                    if i in self._writes or proc.p.poll() is not None:
                        self._respawn(i)
                    out.append((i, e))
            if out or not handled_write or timeout == 0:
                return out
            if deadline is not None:
                timeout = max(0.0, deadline - time.monotonic())
                if not timeout:
                    return out

    def _prepare_actor_reset(self, i: int, req: dict) -> None:
        """At an async episode boundary, recycle at the hard limit or trim a warm CLR heap."""
        old = self.envs[i]
        pid = old._proc.p.pid
        try:
            with open(f"/proc/{pid}/status") as status:
                used = next((int(line.split()[1]) for line in status if line.startswith("RssAnon:")), 0)
        except FileNotFoundError:
            return
        if used < self._recycle_anon_kib:
            if self._trim_anon_kib and used >= self._trim_anon_kib:
                req["trim_managed_heap"] = True
            return
        self._respawn(i, graceful=True)
        print(f"Simulator {pid} replaced by {self.envs[i]._proc.p.pid} at episode reset, anonymous memory {used // 1024} MiB", flush=True)

    def _respawn(self, i: int, *, graceful: bool = False) -> None:
        old = self.envs[i]
        new = Sts2Env(*self._args)
        try:
            if self._sel is not None:
                self._sel.register(new._proc.p.stdout, selectors.EVENT_READ, i)
                try:
                    if i in self._writes:
                        self._finish_write(i)
                    self._sel.unregister(old._proc.p.stdout)
                except BaseException:
                    self._sel.unregister(new._proc.p.stdout)
                    raise
        except BaseException:
            new.close()
            raise
        self.envs[i] = new
        if not graceful:
            old._proc.p.kill()
        old.close()

    @property
    def pending(self) -> set[int]:
        return self._pending

    def close(self) -> None:
        for i in tuple(self._writes):
            # The child may still be starting with a partially delivered request.
            process = self.envs[i]._proc.p
            process.kill()
            process.wait()
            self._finish_write(i)
        if self._sel is not None:
            self._sel.close()
        for e in self.envs:
            e.close()

    def __enter__(self): return self
    def __exit__(self, *exc): self.close()
