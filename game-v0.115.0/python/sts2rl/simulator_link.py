"""One optional, paired compute worker. Only the C34 training simulator crosses the link.

A preemption can interrupt any packet. Replay the same reset and indices on the
original engine; verify its returned prefix before resuming the interrupted step.
"""
import ctypes as C
import fcntl
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import signal
import struct
import subprocess
import sys
import time
import zlib

MAJOR80 = frozenset('combo fairy condemned utopia machina wood'.split())
MAGIC = b"FC80"
MAX_PACKET = 8 << 20
SERVER = 'b28e1401990065e666cac661d2ee17d71aefcf4c3adc3f6e16e40fbbbb49d55c'
C34 = 'bfbe928c876b895e9f7f6a2e92b9f295a599bff04f67fbe6dbaf374f6d6e00cb'

if not __debug__:
    raise RuntimeError("Rollout verification required")


def sha(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def target(folder, slack=45):
    assert folder.parent == Path.home()/'.forest-c34' and re.fullmatch(r'fcpu-[a-f0-9]{16}', folder.name)
    assert folder.resolve() == folder and folder.stat().st_uid == os.getuid() != 0
    assert not folder.stat().st_mode & 0o077
    for f in ('roll', 'roll.pub', 'hosts', 'target.json'):
        p = folder/f
        assert p.is_file() and not p.is_symlink() and p.stat().st_uid == os.getuid() and not p.stat().st_mode & 0o022
    assert not (folder/'roll').stat().st_mode & 0o077
    obj = json.loads((folder/'target.json').read_bytes())
    assert obj['host'] == folder.name and obj['program'] == SERVER
    assert obj['hosts'] == sha(folder/'hosts') and obj['pub'] == sha(folder/'roll.pub')
    assert obj['boot'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    assert obj['until'] > time.time() + slack and type(obj['until']) is int
    assert str(ipaddress.IPv4Address(obj['addr'])) == obj['addr'] and ipaddress.IPv4Address(obj['addr']).is_global
    return obj


class Buffer(C.Structure):
    _fields_ = (("ptr", C.c_void_p), ("size", C.c_size_t), ("pos", C.c_size_t))


class Decoder:
    def __init__(self):
        z = self.lib = C.CDLL("libzstd.so.1")
        z.ZSTD_createDStream.restype = C.c_void_p
        z.ZSTD_initDStream.argtypes = z.ZSTD_freeDStream.argtypes = [C.c_void_p]
        z.ZSTD_DCtx_setMaxWindowSize.argtypes = [C.c_void_p, C.c_size_t]
        z.ZSTD_decompressStream.argtypes = [C.c_void_p, C.POINTER(Buffer), C.POINTER(Buffer)]
        z.ZSTD_isError.argtypes = [C.c_size_t]
        z.ZSTD_decompressStream.restype = z.ZSTD_initDStream.restype = z.ZSTD_DCtx_setMaxWindowSize.restype = C.c_size_t
        self.ctx = z.ZSTD_createDStream()
        if not self.ctx:
            raise MemoryError("No zstd decoder")
        assert not z.ZSTD_isError(z.ZSTD_DCtx_setMaxWindowSize(self.ctx, 8 << 20))
        self.data = C.create_string_buffer(64 << 10)

    def reset(self):
        assert not self.lib.ZSTD_isError(self.lib.ZSTD_initDStream(self.ctx))

    def plain(self, raw, n):
        assert 4 <= n <= MAX_PACKET and 0 < len(raw) <= 2 * MAX_PACKET
        if len(self.data) <= n:
            self.data = C.create_string_buffer(n+1)
        src = Buffer(C.cast(C.c_char_p(raw), C.c_void_p), len(raw), 0)
        out = Buffer(C.addressof(self.data), n+1, 0)
        err = self.lib.ZSTD_decompressStream(self.ctx, C.byref(out), C.byref(src))
        assert not self.lib.ZSTD_isError(err) and src.pos == src.size and out.pos == n
        return self.data[:n]

    def close(self):
        if self.ctx:
            self.lib.ZSTD_freeDStream(self.ctx)
            self.ctx = None


def terminate(p):
    if p is None:
        return
    if p.poll() is None:
        p.kill()
    p.wait(timeout=8)
    p.stdout.close()
    try:
        p.stdin.close()
    except OSError:
        pass


def timeout(sig, frame):
    raise TimeoutError("Simulator reply timed out")


def connect(folder, lane):
    item = target(folder)
    assert re.fullmatch(r'roll-[0-3]-[0-5]', lane)
    cmd = ['/usr/bin/ssh', '-T', '-F', '/dev/null', '-i', str(folder/'roll'), '-o', 'BatchMode=yes',
           '-o', 'IdentitiesOnly=yes', '-o', 'UserKnownHostsFile=' + str(folder/'hosts'),
           '-o', 'StrictHostKeyChecking=yes', '-o', 'ClearAllForwardings=yes', '-o', 'ConnectionAttempts=1',
           '-o', 'LogLevel=ERROR', '-o', 'ConnectTimeout=6', '-o', 'Compression=no',
           'forestroll@'+item['addr'], lane]
    p = None
    try:
        # At most four concurrent new SSH handshakes across all slots.
        with (folder/('handshake-'+lane[5])).open('a') as guard:
            fcntl.flock(guard, fcntl.LOCK_EX)
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            assert p.stdout.read(36) == MAGIC + bytes.fromhex(item['program'])
        return p
    except BaseException:
        terminate(p)
        raise


def local_packet(p, command):
    p.stdin.write(command)
    p.stdin.flush()
    n, = struct.unpack('<I', p.stdout.read(4))
    assert 4 <= n <= MAX_PACKET
    body = p.stdout.read(n)
    assert len(body) == n
    return body


def proof(raw, base):
    # 12 is the cumulative combats of this process; 14 is lifetime vocabulary misses.
    # Verify everything else, including the value-head inputs and the recorded action order.
    assert len(raw) >= 140 and struct.unpack_from('<i', raw)[0] == 30
    wins, step = struct.unpack_from('<ii', raw, 48)
    base = wins if base is None else base
    h = hashlib.sha256(raw[:48])
    h.update(struct.pack('<iii', wins-base, step, 0))
    h.update(memoryview(raw)[60:])
    return h.digest(), base


class Relay:
    def __init__(self, folder, lane, local, report):
        self.folder, self.lane, self.local, self.report = folder, lane, local, report
        self.child = self.z = None
        self.history = []
        self.counter_offset = 0
        self.wins = None
        self.seq = self.load = self.count = self.slow = 0
        self.mode = 'new'
        self.started = time.monotonic()

    def open(self):
        self.z = Decoder()
        self.child = connect(self.folder, self.lane)
        self.mode = 'remote'
        self.report("connected", elapsed=round(time.monotonic()-self.started, 5))

    def remote(self, b, reset):
        if self.mode == 'new':
            self.open()
        if reset:
            self.z.reset()
        p = self.child
        p.stdin.write(b)
        p.stdin.flush()
        seq, compressed, n, crc = struct.unpack('<IIII', p.stdout.read(16))
        assert seq == self.seq + 1 and 0 < compressed <= 2 * MAX_PACKET and 4 <= n <= MAX_PACKET
        block = p.stdout.read(compressed)
        assert len(block) == compressed
        packet = self.z.plain(block, n)
        assert crc == zlib.crc32(packet)
        self.seq += 1
        self.load += 16 + compressed
        return packet

    def recover(self, cause):
        start = time.monotonic()
        self.report("fallback", error=type(cause).__module__+"."+type(cause).__name__, prefix=len(self.history), packets=self.seq)
        self.drop()
        self.mode = 'local'
        self.child = subprocess.Popen(self.local, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        base = None
        signal.alarm(300)
        try:
            for idx, (cmd, expected) in enumerate(self.history):
                buf = local_packet(self.child, cmd)
                actual, base = proof(buf, base)
                if actual != expected:
                    self.report("divergent", frame=idx)
                    raise RuntimeError("Inconsistent resumed simulator state")
        finally:
            signal.alarm(0)
        # A warm remote engine may have finished earlier runs. Its lifetime
        # combat count is the origin of the actor's per-run public checksum.
        # Preserve that origin on the fresh local process for this same run.
        self.counter_offset = 0 if base is None else self.wins - base
        self.report("verified", prefix=len(self.history), offset=self.counter_offset,
                    elapsed=round(time.monotonic()-start, 5))
        self.history.clear()

    def packet(self, b, reset):
        if reset:
            self.history.clear()
            self.wins = None
        if self.mode != 'local':
            t = time.monotonic()
            signal.alarm(95 if self.mode == 'new' or reset else 12)
            try:
                try:
                    packet = self.remote(b, reset)
                    if struct.unpack_from('<i', packet)[0] == -1:
                        raise ValueError("Recheck simulator errors locally")
                    assert len(self.history) < 6001 and len(packet) >= 140
                    assert struct.unpack_from('<i', packet, 52)[0] == len(self.history)
                    digest, self.wins = proof(packet, self.wins)
                finally:
                    signal.alarm(0)
            except Exception as cause:
                self.recover(cause)
            else:
                self.history.append((b, digest))
                self.count += 1
                self.slow += int(time.monotonic()-t > .05)
                if self.count % 4096 == 0:
                    self.report("frames", count=self.count, slow=self.slow, compressed=self.load)
                return packet
        packet = local_packet(self.child, b)
        if self.counter_offset and len(packet) >= 140 and struct.unpack_from("<i", packet)[0] == 30:
            combat, = struct.unpack_from("<i", packet, 48)
            packet = packet[:48] + struct.pack("<i", combat + self.counter_offset) + packet[52:]
        return packet

    def drop(self):
        if self.z is not None:
            self.z.close()
            self.z = None
        terminate(self.child)
        self.child = None

    def loop(self, src, dst):
        try:
            while b := src.readline(2049):
                if len(b) > 2048 or not b.endswith(b'\n'):
                    raise ValueError("Malformed actor command")
                op = json.loads(b)['op']
                if op == 'close':
                    break
                if op not in ('reset', 'step'):
                    raise ValueError("Only native training runs can use this worker")
                packet = self.packet(b, op == 'reset')
                dst.write(struct.pack('<I', len(packet)))
                dst.write(packet)
                dst.flush()
        finally:
            self.drop()


def main():
    os.umask(0o077)
    folder = Path(sys.argv[1])
    lane = sys.argv[2]
    assert re.fullmatch(r'roll-[0-3]-[0-5]', lane)
    assert len(sys.argv) == 5 and Path(sys.argv[3]).is_absolute() and sha(Path(sys.argv[4])) == C34
    assert os.environ.get('FORESTCRAFT_POOL_MODE') == 'native-80'
    signal.signal(signal.SIGALRM, timeout)
    def report(event, **values):
        item = dict(event=event, lane=lane, at=time.time(), pid=os.getpid(), **values)
        with (folder/(lane+'.jsonl')).open('a') as fp:
            fp.write(json.dumps(item, separators=(',', ':')) + '\n')
        if event in ('fallback', 'divergent'):
            (folder/(lane+'.failed')).touch()
    r = Relay(folder, lane, [sys.argv[3],sys.argv[4],'serve'], report)
    r.loop(sys.stdin.buffer, sys.stdout.buffer)


if __name__ == "__main__":
    main()

# Importing this module never opens a connection. Only an eligible actor reset
# can add a worker, and only after checking the local, short-lived opt-in.
ROOT = Path('/content/sv_rl')
NATIVE = dict(op='reset', mode='run', labels=False, character='SHADOWVERSEBYDMOD_CHARACTER_FORESTCRAFT_CHARACTER',
              ascension=10, shadowverse_bosses=True, downfall_run=True, snapshots=True, route_summary=True,
              privileged=True, future_content=True, oracle=True, fixed_boss_hands=False, loop_cut=True, stall_turns=12)
IDS = frozenset('combo fairy evolution unkilling beast condemned utopia natura machina wood'.split())
REQUIRED = dict(rotation_native80=True, full_card_pool=False, rotation_balance_starts=True, nostalgic_cards=True,
                actors=4, envs_per_actor=32, actor_device='cuda', local_cpu_actors=0, engine='csharp',
                run_fraction=0.8, downfall_rotation=True, downfall_full_run=True, skip_easy=False, luck_cv=False,
                fixed_boss_hands=False, manual_gold_start=None, loop_cut=True, stall_turns=12, route_summary=True,
                train_bonus_hp=0, bridge_port=0, search_collect_rooms='', character=NATIVE['character'],
                run_dir='/content/sv_rl/runs/rotation')
MOD = 'ceedc5a64888e7bcdccbabfdcc5e1fd9cc6ae08774d2829a735f87e969f5598d'


def _config(cfg, rank, n):
    return (type(rank) is int and 0 <= rank < 4 and n == 32
            and all(type(getattr(cfg, k, ...)) is type(v) and getattr(cfg, k) == v for k, v in REQUIRED.items())
            and getattr(cfg.model, 'oracle', False) is True and getattr(cfg.model, 'future_content', False) is True)


def _training_request(req, rank):
    if len(req) != len(NATIVE) + 2 or not all(type(req.get(k)) is type(v) and req[k] == v for k, v in NATIVE.items()):
        return False
    seed, ids = req.get('seed'), req.get('archetypes')
    return (isinstance(seed, str) and bool(re.fullmatch(fr'DWF-RUN-TRAIN-{rank}-[0-9]{{6,7}}-[0-9]{{1,19}}', seed))
            and isinstance(ids, list) and len(ids) == 4 and all(type(x) is str for x in ids)
            and len(set(ids)) == 4 and set(ids) <= IDS and bool(MAJOR80.intersection(ids)))


def _approved(active, dll, dotnet, src, rank, i, req):
    """Bind the opt-in to this boot, launch, build, pair and bounded slot set."""
    assert type(i) is int and 0 <= i < 5 and type(rank) is int and 0 <= rank < 4 and _training_request(req, rank)
    parent = active.parent
    assert active == Path.home()/'.forest-c34'/'active.json'
    assert parent.resolve() == parent and parent.stat().st_uid == os.getuid() != 0 and not parent.stat().st_mode & 0o022
    st = active.lstat()
    assert active.is_file() and not active.is_symlink() and st.st_uid == os.getuid() and st.st_mode & 0o777 == 0o600
    assert 0 < st.st_size <= 4096
    flag = json.loads(active.read_bytes())
    assert set(flag) == {'stage','client','config','actor','launch','lease','boot','count','until','host','target'}
    assert type(flag['count']) is int and i < flag['count'] <= 5 and type(flag['until']) is int
    assert re.fullmatch(r'R[0-9]{2,4}', flag['stage']) and re.fullmatch(r'[a-f0-9]{16}', flag['lease'])
    build = ROOT/flag['stage']
    base = build/'game-v0.114.0'
    assert src.resolve() == src == base/'python/sts2rl/simulator_link.py' and sha(src) == flag['client']
    assert sha(src.with_name('actor.py')) == flag['actor']
    assert sha(build/'forestcraft-training.json') == flag['config']
    assert sha(build/'launch.json') == flag['launch']
    launch = json.loads((build/'launch.json').read_bytes())
    assert launch['lease'] == flag['lease'] and launch['boot'] == flag['boot']
    assert dll.resolve() == base/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll' and sha(dll) == C34
    assert dotnet.resolve() == build/'dotnet/dotnet' and dotnet.is_absolute() and dll.is_absolute()
    assert sha(base/'game/v0.115.0/mods/shadowversebydmod/shadowversebydmod.dll') == MOD
    folder = parent/flag['host']
    item = target(folder, slack=240)
    assert flag['target'] == sha(folder/'target.json') and flag['boot'] == item['boot']
    assert flag['host'] == item['host'] and flag['until'] == item['until']
    lane = f'roll-{rank}-{i}'
    assert not os.path.lexists(folder/(lane+'.failed'))
    return folder, lane


def _choice(active, dll, dotnet, src, rank, i, req):
    # Invalid, stale, disabled or unauthorised settings always use the original
    # worker, even for a lane that used the optional route last episode.
    try:
        if i < 5 and active.is_file():
            return _approved(active, dll, dotnet, src, rank, i, req)
    except (AssertionError, KeyError, TypeError, ValueError, OSError, RuntimeError, OverflowError):
        pass
    return None


def _actor_type():
    import selectors
    from sts2env import env as native

    class RelayProcess(native._Process):
        def __init__(self, choice, dll, log):
            self.choice = choice
            folder, lane = choice
            cmd = [sys.executable, '-IBu', __file__, str(folder), lane, str(native.DOTNET), str(dll)]
            env = dict(os.environ, DOTNET_ROOT=str(native.DOTNET.parent), DOTNET_CLI_TELEMETRY_OPTOUT='1',
                       DOTNET_TieredPGO='1', DOTNET_EnableWriteXorExecute='0')
            env.setdefault('STS2_GAME_DIR', str(native.DEFAULT_GAME_DIR))
            env.setdefault('STS2_VOCAB', str(native.REPO/'engine/catalog/vocab.txt'))
            env.setdefault('STS2_NO_DOWNSIDE_RELICS', str(native.REPO/'engine/catalog/no_downside_relics.txt'))
            self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, stderr=log, bufsize=0)

        def _read(self, n):
            try:
                if not 4 <= n <= MAX_PACKET:
                    raise RuntimeError('Malformed verified worker frame')
                return super()._read(n)
            except (native.EngineError, OSError, ValueError) as e:
                # Never turn a failed proof into a recorded loss. An actual
                # local engine error returned as a packet keeps its semantics.
                raise RuntimeError('Simulator state could not be verified') from e

    class TrainingEnv(native.VecEnv):
        def _respawn(self, i, *, graceful=False):
            if isinstance(self.envs[i]._proc, RelayProcess) and not graceful:
                raise RuntimeError('Worker lost before verified recovery')
            return super()._respawn(i, graceful=graceful)

        def _install(self, i, choice):
            dll, _, log, _ = self._args
            old = self.envs[i]._proc
            if i in self._pending or i in self._writes or i in self._reset_after_gc or i in self._failed:
                raise RuntimeError('Only an idle engine can be replaced')
            new = RelayProcess(choice, dll, log)
            try:
                self._sel.register(new.p.stdout, selectors.EVENT_READ, i)
                try:
                    self._sel.unregister(old.p.stdout)
                except BaseException:
                    self._sel.unregister(new.p.stdout)
                    raise
            except BaseException:
                new.close()
                raise
            self.envs[i]._proc = new
            self._trim_after[i] = 0.
            self._trim_misses[i] = 0
            old.close()
            print(f'Optional simulator {choice[1]} pid={new.p.pid} t={time.time():.3f}', flush=True)

        def _prepare_actor_reset(self, i, req):
            if os.environ.get("FORESTCRAFT_POOL_MODE") != "native-80":
                raise RuntimeError("Unexpected collector pool")
            current = self.envs[i]._proc
            choice = _choice(self.flag, self._args[0], native.DOTNET, Path(__file__), self.rank, i, req)
            if isinstance(current, RelayProcess):
                if current.choice == choice and current.p.poll() is None:
                    return False
                self._respawn(i, graceful=True)
                print(f'Local simulator resumed {current.choice[1]} t={time.time():.3f}', flush=True)
                return False
            if choice:
                self._install(i, choice)
                return False
            return super()._prepare_actor_reset(i, req)

    return TrainingEnv


def training_env(cfg, rank, n, **options):
    """Keep original local workers on startup, during practice and without opt-in."""
    from sts2env import VecEnv
    if getattr(cfg, "rotation_native80", False):
        # Set this only in the collector process, including future respawns.
        # Both the optional C80 route and its in-process fallback require the native resolver.
        from .rotation import NATIVE80
        if options.get("engine") != "csharp" or cfg.full_card_pool is not False:
            raise ValueError("Native 80 requires the C34 simulator and a capped pool")
        os.environ["FORESTCRAFT_POOL_MODE"] = NATIVE80
    if not (options.get('engine') == 'csharp' and options.get('recycle_anon_mib', 0) == 768
            and sys.platform == 'linux' and _config(cfg, rank, n)):
        return VecEnv(n, **options)
    env = _actor_type()(n, **options)
    env.rank = rank
    env.flag = Path.home()/'.forest-c34'/'active.json'
    return env
