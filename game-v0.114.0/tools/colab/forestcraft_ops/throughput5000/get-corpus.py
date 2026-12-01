"""Copy the protected checkpoint and authenticated, measured data without changing live policy."""
import hashlib
import io
import json
import os
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import tarfile
import time
from pathlib import Path

w=Path(__file__).resolve().parent
sys.path.insert(0,str(w.parent/"ritsu-06161"))
from stage import remote, ssh, root, save
source="/content/sv_rl/throughput5000/control"
local=w/"corpus"
local.mkdir(exist_ok=True)
reports=root/"python/runs/forestcraft_colab/performance_5000"


def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def pull(name,expected):
    target=local/name
    if target.is_file() and sha(target)==expected:return
    tmp=target.with_suffix(".part")
    if name=="last-before-ritsu.pt":
        run=reports.parent
        for candidate in (run/"latest.pt",run.parent/".forestcraft_recovery/current/forestcraft/latest.pt"):
            if candidate.is_file():
                tmp.unlink(missing_ok=True)
                try:os.link(candidate,tmp)
                except OSError:
                    with candidate.open("rb") as handle:
                        if hashlib.file_digest(handle,"sha256").hexdigest()!=expected:continue
                        handle.seek(0)
                        with tmp.open("wb") as out:shutil.copyfileobj(handle,out,length=1<<20)
                if sha(tmp)==expected:
                    tmp.replace(target);return
                tmp.unlink()
    with tmp.open("wb") as out:
        subprocess.run(ssh("sv-elf")+[shlex.join(["cat",source+"/"+name])],stdout=out,check=True,timeout=360)
    assert sha(tmp)==expected,name
    os.replace(tmp,target)


def read_state():
    data=remote("sv-elf", """
from pathlib import Path
import json
b=Path('/content/sv_rl');w=b/'throughput5000/control';run=b/'runs/forestcraft'
def read(name):return json.loads((w/name).read_text()) if (w/name).exists() else {}
p=int((b/'forestcraft-job.pid').read_text());arg=Path('/proc')/str(p)/'cmdline'
print(json.dumps(dict(live=arg.is_file() and any(x.endswith((b'/train_defect.py',b'/forestcraft-job.sh')) for x in arg.read_bytes().split(bytes(1))),
 pid=p, version=json.loads((run/'status.json').read_text())['version'],enqueued=read('enqueued.json'),switch=read('learner-switch.json'),
 parity=(w/'parity-corpus.pkl').is_file(),frames=len(list(w.glob('trajectory-*.bin'))),error=(w/'capture-errors.jsonl').is_file())))
""")
    return json.loads(data)


def capture_relay():
    token=bytes.fromhex((w.parent/"bridge-token").read_text().strip())
    port=json.loads((w.parent/"ports.json").read_text())["relay"]
    with socket.create_connection(("127.0.0.1",port),15) as sock:
        sock.settimeout(125)
        sock.sendall(token+b"W")
        stream=sock.makefile("rb")
        have=-1
        for _ in range(12):
            sock.sendall(struct.pack("<q",have))
            version,size=struct.unpack("<qQ",stream.read(16))
            assert 0<size<180_000_000 and version>have
            target=local/f"actor-{version}.pt"
            tmp=target.with_suffix(".pending")
            with tmp.open("wb") as f:
                remaining=size
                while remaining:
                    data=stream.read(min(256<<10,remaining))
                    if not data:raise EOFError("Incomplete relay snapshot")
                    f.write(data);remaining-=len(data)
            tmp.replace(target)
            if have>=0:
                if version==have+1:return [have,version]
                (local/f"actor-{have}.pt").unlink()
            have=version
    raise RuntimeError("No adjacent weight publications observed")


if __name__=="__main__":
    while True:
        state=read_state()
        print("learner",state["pid"],state["version"],"received control checkpoint",bool(state["switch"]),flush=True)
        assert state["live"] and not state["error"],state
        if state["switch"]:break
        time.sleep(30)
    sw=state["switch"];save(reports/"control-switch.json",sw)
    pull("last-before-ritsu.pt",sw["sha256"])
    while True:
        state=read_state()
        print("learner",state["version"],"native corpus",state["parity"],"frames",state["frames"],flush=True)
        assert state["live"] and not state["error"],state
        if state["parity"] and state["frames"]==32:break
        time.sleep(15)
    hashes=json.loads(remote("sv-elf",f"from pathlib import Path;import hashlib,json\nw=Path({source!r})\nprint(json.dumps({{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in [w/'parity-corpus.pkl',*w.glob('trajectory-*.bin')]}}))"))
    pull("parity-corpus.pkl",hashes.pop("parity-corpus.pkl"))
    cmd=shlex.join(["tar","-cf","-","-C",source,*sorted(hashes)])
    data=subprocess.check_output(ssh("sv-elf")+[cmd],timeout=90)
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        for name,digest in hashes.items():
            raw=archive.extractfile(name).read()
            assert hashlib.sha256(raw).hexdigest()==digest
            (local/name).write_bytes(raw)
    existing=list(local.glob("actor-*.pt"))
    if len(existing)==2:versions=sorted(int(p.stem.split("-")[1]) for p in existing)
    else:versions=capture_relay()
    assert versions[1]==versions[0]+1
    save(reports/"capture.json",dict(checkpoint=sw["version"],checkpoint_sha=sw["sha256"],parity_sha=sha(local/"parity-corpus.pkl"),frames=hashes,
                                     weights={v:sha(local/f"actor-{v}.pt") for v in versions}))
    print("Verified training inputs and snapshots",versions,flush=True)
