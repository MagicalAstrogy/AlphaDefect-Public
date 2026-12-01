"""Read the published version inside the learner VM without downloading the policy."""
import json
from pathlib import Path
import subprocess
import sys
import time

cache = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(cache / "ritsu-06161"))
from stage import remote


def head(start):
    owner = json.loads((cache / "campaign-ownership.json").read_bytes())
    name = owner["learner_session"]
    assert owner["colab"][name]["boot"] == start["boot"]
    expected = (start["boot"], start["pid"], owner["tag"])
    code = "expected=" + repr(expected) + "\n" + """
import json, os, pickletools, time, zipfile
from pathlib import Path
base = Path('/content/sv_rl')
pid = int((base/'forestcraft-job.pid').read_text())
boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
assert (boot, pid, (base/'.forestcraft-campaign-id').read_text().strip()) == expected
args = (Path('/proc')/str(pid)/'cmdline').read_bytes().split(bytes(1))
assert any(x.endswith(b'/train_defect.py') for x in args)
work = base/'throughput5000/weight-origin-recovery'
reg = json.loads((work/'source.json').read_bytes())
proc = Path('/proc')/str(reg['pid'])
args = [os.fsdecode(x) for x in (proc/'cmdline').read_bytes().split(bytes(1)) if x]
assert reg['boot'] == boot and reg['entry'] in args and args[args.index('--listen-port')+1] == '47325'
cache = Path(args[args.index('--cache-dir')+1])
assert cache.is_relative_to(base/'throughput5000')
listening = {row.split()[9] for row in (proc/'net/tcp').read_text().splitlines()[1:]
             if row.split()[1] == '0100007F:%04X' % 47325 and row.split()[3] == '0A'}
socket_owned = False
versions = []
for fd in (proc/'fd').iterdir():
    try:
        target = os.readlink(fd)
        if target.startswith('socket:[') and target[8:-1] in listening:
            socket_owned = True
        if not target.startswith(str(cache)+'/'):
            continue
        with fd.open('rb') as f:
            if os.pread(f.fileno(),4,0) != bytes([80,75,3,4]):
                continue
            with zipfile.ZipFile(f) as archive:
                key = next(k for k in archive.namelist() if k.endswith('/data.pkl'))
                ops = iter(pickletools.genops(archive.read(key)))
                next(rec for rec in ops if rec[1] == 'version')
                versions.append(next(v for op,v,_ in ops if op.name in ('BININT','BININT1','BININT2')))
    except (FileNotFoundError, zipfile.BadZipFile, StopIteration):
        continue
assert socket_owned
print(json.dumps(dict(version=max(versions, default=-1), boot=boot, learner_pid=pid,
                      origin_pid=reg['pid'], source_port=47325, at=time.time())))
"""
    return json.loads(remote(name, code, timeout=30))


def wait_for_publication(start, timeout=260):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        try:
            current = head(start)
            if current["version"] > start["version"]:
                return current
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
            pass
        time.sleep(4)
    raise RuntimeError("The G4 has not published a policy newer than its restored checkpoint.")
