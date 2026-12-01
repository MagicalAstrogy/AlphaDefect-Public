"""Stage, inspect or revert the one practice collector under its existing service account."""
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import time

base = Path("/content/sv_rl")
old = Path(plan["role_dir"])
stage = Path(plan["stage"])
unit = plan["unit"]
boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
assert boot == plan["boot"]
drop = Path("/etc/systemd/system") / (unit + ".d") / "zzzz-forestcraft-practice.conf"
run = base / "runs/collector"
solver = run / "solver/labeled.jsonl"
files = {"train-config.json": stage / "train-config.json", "bank.jsonl": stage / "bank.jsonl",
         "remote_actors.py": stage / plan["entry"]}
store = stage / "prior.json"


def sha(f):
    with f.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def display(obj):
    print(json.dumps(obj, separators=(",", ":")))


def system(*args, timeout=105):
    subprocess.run(["sudo", "-n", *map(str, args)], check=True, capture_output=True, timeout=timeout)


def state():
    pid = int(subprocess.check_output(["systemctl", "show", unit, "-p", "MainPID", "--value"], text=True))
    proc = Path("/proc") / str(pid)
    args = [os.fsdecode(b) for b in (proc / "cmdline").read_bytes().split(bytes(1)) if b]
    entry = next(Path(a) for a in args if a.endswith("/tools/remote/remote_actors.py"))
    assert entry in {old / plan["entry"], files["remote_actors.py"]}
    cfg = Path(args[args.index("--config") + 1])
    on_trial = entry == files["remote_actors.py"]
    assert sha(cfg) == (plan["files"]["train-config.json"] if on_trial else plan["original_cfg"])
    assert sha(entry) == (plan["files"]["remote_actors.py"] if on_trial else plan["original_entry"])
    assert all(args[args.index(k) + 1] == v for k, v in {
        "--rank0": "500", "--actors": "3", "--envs": "10", "--run-dir": str(run), "--device": "cpu"}.items())
    assert "--weight-port" in args
    env = {}
    for v in (proc / "environ").read_bytes().split(bytes(1)):
        k, sep, val = v.partition(b"=")
        if sep and k in (b"STS2_DLL", b"STS2_GAME_DIR", b"DOTNET_TieredPGO", b"DOTNET_EnableWriteXorExecute"):
            env[os.fsdecode(k)] = os.fsdecode(val)
    native = Path(env["STS2_DLL"])
    runtime = Path(env["STS2_GAME_DIR"]) / "mods/STS2-RitsuLib/compat/0.114.0/STS2-RitsuLib.Runtime.dll"
    assert sha(native) == plan["native"] and sha(runtime) == plan["ritsu"]
    assert env["DOTNET_TieredPGO"] == "1" and env["DOTNET_EnableWriteXorExecute"] == "0"
    return pid, args, on_trial, cfg, native, runtime


def maps(pid, native, runtime):
    children = {}
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            parent = int((proc / "stat").read_text().rsplit(")", 1)[1].split()[1])
            children.setdefault(parent, []).append(proc)
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            pass
    pending = list(children.get(pid, []))
    count = mapped = 0
    while pending:
        child = pending.pop()
        pending.extend(children.get(int(child.name), []))
        try:
            args = (child / "cmdline").read_bytes().split(bytes(1))
            if os.fsencode(native) in args:
                count += 1
                known = {(line[5], int(line[4])) for row in (child / "maps").read_text().splitlines()
                         if len(line := row.split(maxsplit=5)) == 6}
                mapped += all((str(f), f.stat().st_ino) in known for f in (native, runtime))
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            pass
    return count, mapped


def before():
    stamp = json.loads(store.read_bytes())
    assert stamp["boot"] == boot and stamp["old_pid"] == plan["source_pid"]
    return stamp


def revert():
    stamp = before()
    changed = False
    if drop.exists():
        assert drop.read_bytes() == (stage / "service.conf").read_bytes()
        system("rm", "--", drop)
        changed = True
    if solver.is_symlink():
        assert solver.readlink() == files["bank.jsonl"] and sha(solver) == plan["files"]["bank.jsonl"]
        if stamp["empty_file"]:
            saved = stage / "original-empty.jsonl"
            assert saved.stat().st_size == 0
            os.replace(saved, solver)
        else:
            solver.unlink()
    elif stamp["empty_file"] and not solver.exists() and (stage / "original-empty.jsonl").exists():
        os.replace(stage / "original-empty.jsonl", solver)
    if changed:
        system("systemctl", "daemon-reload")
        system("systemctl", "restart", unit)
    pid, args, trial, cfg, *_ = state()
    assert not trial and args == stamp["argv"]
    assert solver.is_file() == stamp["empty_file"] and (not solver.exists() or solver.stat().st_size == 0)
    return dict(pid=pid, cfg=sha(cfg), boot=boot, previous_labels_restored=True)


if action == "stage":
    pid, args, trial, cfg, native, runtime = state()
    assert not trial and pid == plan["source_pid"] and not drop.exists() and not solver.is_symlink()
    assert not solver.exists() or solver.stat().st_size == 0
    assert not (run / "exam.json").exists()
    count, mapped = maps(pid, native, runtime)
    assert count == mapped == 30
    stage.mkdir(exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as archive:
        assert set(archive.getnames()) == set(files)
        for name, dest in files.items():
            blob = archive.extractfile(name).read()
            assert hashlib.sha256(blob).hexdigest() == plan["files"][name]
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                assert dest.read_bytes() == blob
            else:
                tmp = dest.with_suffix(".staged")
                tmp.write_bytes(blob)
                tmp.replace(dest)
    if not (stage / "python").exists():
        (stage / "python").symlink_to(old / "python", target_is_directory=True)
    assert (stage / "python").resolve() == (old / "python").resolve()
    original, modified = (json.loads(f.read_bytes()) for f in (cfg, files["train-config.json"]))
    delta = [k for k in modified if modified[k] != original[k]]
    assert original.keys() == modified.keys() and delta == ["solver_share"] and modified["solver_share"] == .5
    verify = """
import json, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
src, bank, lab, expected = sys.argv[1:]
sys.path.insert(0, str(Path(src) / "python"))
from sts2rl.solver_pool import SolverPool
cfg = SimpleNamespace(run_dir=lab, solver_pool=600, solver_same_seed=.5)
pool = SolverPool(cfg, 500)
pool.labeled.symlink_to(bank)
pool.refresh()
assert len(pool.by_id) == int(expected) and all(x["spec"]["act"] == 2 for x in pool.items[2])
focus = next(iter(pool.by_id.values()))["archetypes"]
rng = np.random.default_rng(808)
actual = [pool.sample(2, rng, i, focus) for i in range(4000)]
assert {r["cert"] for r in actual} == set(pool.by_id) and pool.sample(2,rng,0,["wood","machina","natura","beast"]) is None
assert any(r["seed"].startswith("W") for r in actual) and any(r["seed"].startswith("V") for r in actual)
print(len(pool.by_id))
"""
    with tempfile.TemporaryDirectory(dir=stage) as tmp:
        verified = int(subprocess.check_output([args[0], "-I", "-c", verify, str(stage), str(files["bank.jsonl"]),
                                               tmp, str(plan["rows"])], timeout=50, text=True))
    stamp = dict(old_pid=pid, boot=boot, argv=args, empty_file=solver.exists())
    if store.exists():
        assert json.loads(store.read_bytes()) == stamp
    else:
        store.write_text(json.dumps(stamp))
    display(dict(boot=boot, pid=pid, cfg_delta=delta, original_cfg=sha(cfg), cfg=sha(files["train-config.json"]),
                 verified=verified, entry=sha(files["remote_actors.py"]), bank=sha(files["bank.jsonl"]), count=count,
                 mapped=mapped, native=sha(native), ritsu=sha(runtime), at=time.time()))

elif action == "start":
    stamp = before()
    pid, args, trial, cfg, *_ = state()
    if not trial:
        assert pid == stamp["old_pid"] and args == stamp["argv"]
        new = list(args)
        new[new.index(str(old / plan["entry"]))] = str(files["remote_actors.py"])
        new[new.index("--config") + 1] = str(files["train-config.json"])
        assert all(re.fullmatch(r"[a-zA-Z0-9_./:=+-]+", a) for a in new)
        content = "[Service]\nExecStart=\nExecStart=" + " ".join(new) + "\n"
        assert not drop.exists() or drop.read_text() == content
        for n, f in files.items():
            assert sha(f) == plan["files"][n]
        (stage / "service.conf").write_text(content)
        try:
            if not solver.is_symlink():
                if solver.exists():
                    assert solver.stat().st_size == 0 and stamp["empty_file"]
                    backup = stage / "original-empty.jsonl"
                    assert not backup.exists()
                    os.link(solver, backup)
                swap = solver.with_suffix(".practice-link")
                if swap.is_symlink():
                    assert swap.readlink() == files["bank.jsonl"]
                else:
                    swap.symlink_to(files["bank.jsonl"])
                swap.replace(solver)
            assert solver.readlink() == files["bank.jsonl"]
            system("install", "-m", "0644", stage / "service.conf", drop.with_suffix(".staged"))
            system("mv", "--", drop.with_suffix(".staged"), drop)
            system("systemctl", "daemon-reload")
            system("systemctl", "restart", unit)
            pid, args, trial, cfg, *_ = state()
            assert trial and args == new and pid != stamp["old_pid"]
        except BaseException:
            revert()
            raise
    display(dict(pid=pid, source_pid=stamp["old_pid"], cfg=sha(cfg), entry=sha(files["remote_actors.py"]), boot=boot, at=time.time()))

elif action == "restore":
    display(revert())

elif action == "receipts":
    snap = stage / "stream-owner.json"
    pid = int(json.loads(snap.read_bytes())["pid"])
    with (run / f"practice-stream-{pid}.jsonl").open("rb") as f:
        raw = f.read()
    sys.stdout.buffer.write(gzip.compress(raw[:raw.rfind(b"\n") + 1], compresslevel=2, mtime=0))

elif action == "live":
    pid, args, trial, cfg, native, runtime = state()
    count, mapped = maps(pid, native, runtime)
    s = json.loads((run / "collector.json").read_bytes())
    if trial:
        assert sha(solver) == plan["files"]["bank.jsonl"]
        o = stage / "stream-owner.json"
        if o.exists():
            assert json.loads(o.read_bytes())["pid"] == pid
        else:
            o.write_text(json.dumps({"pid": pid}))
    display(dict(pid=pid, boot=boot, cfg=sha(cfg), native=sha(native), ritsu=sha(runtime), trial=trial,
                 count=count, mapped=mapped, alive=s["alive"], route=s.get("weight_route"), policy=s["version"],
                 restarts=s.get("restarts"), stats_at=s["time"], observed_at=time.time()))

else:
    raise ValueError(action)
