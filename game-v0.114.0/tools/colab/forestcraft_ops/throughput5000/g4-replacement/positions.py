"""Capture training and held-out native frames on the two temporarily available collectors."""
import fcntl
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import time
from credit_exam import call, code, m, transfer_file
from prepare import here, record, read, save, sha

area = here / "positions"
plan_file = here / "positions-plan.json"


def design():
    base = read(here / "standby-eval-design.json")
    seeds = []
    for role in ("gce", "aws"):
        for i in range(192):
            seed = f"FOREST-STUDENT-FRAMES-{role.upper()}-{i:03}"
            phase = hashlib.sha256(seed.encode()).digest()[0] % 8
            seeds.append(dict(role=role, seed=seed, split="held" if i % 8 == 0 else "train", phase=phase))
    assert not {x["seed"] for x in seeds}.intersection(base["seeds"])
    d = {k: base[k] for k in ("checkpoint", "version", "weights", "native")}
    d.update(seeds=seeds, archetypes=["combo","fairy","evolution","unkilling"], stride=8,
             objective="Collect observable v30 multi-choice states for single-policy distillation. Split by full games before play and subsample independently of the outcome. These seeds are separate from all strength evaluations.")
    if plan_file.exists():
        assert read(plan_file) == d
    else:
        save(plan_file, d)
    return d


def launch(role):
    if (here / ("stop-" + role + "-exam")).exists():return
    design()
    for name, file in (("positions-plan.json", plan_file), ("positions_guest.py", here / "positions_guest.py")):
        transfer_file(name, file, call=lambda q, **v:call(role, q, **v),
                      code=lambda q, **v:code(role, q, **v), connection=m.ssh(role))
    with (here / (role + "-exam.lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (here / ("stop-" + role + "-exam")).exists():return
        result = call(role, """
assert int(subprocess.check_output(["systemctl","show",guard["unit"],"-p","MainPID","--value"]))==0
meta=read(w/"workers.json")
assert meta["boot"]==guard["boot"] and meta["role"]==role
assert len(list(w.glob("done-*.json")))==meta["workers"] and sha(w/"positions_guest.py")==source_sha and sha(w/"positions-plan.json")==plan_sha
args=subprocess.check_output(["systemctl","show",guard["unit"],"-p","ExecStart","--value"],text=True)
argv=shlex.split(args.partition("argv[]=")[2].split(" ;",1)[0])
python=next(x for x in argv if x.endswith(("/python","/python3")))
fields=shlex.split(subprocess.check_output(["systemctl","show",guard["unit"],"-p","Environment","--value"],text=True))
env=dict(os.environ)
env.update({k:v for k,v in (x.split("=",1) for x in fields if "=" in x) if k.startswith(("STS2_","DOTNET_"))})
env.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",PYTHONUNBUFFERED="1",
  STS2_NO_DOWNSIDE_RELICS=str(Path(env["STS2_VOCAB"]).parent/"no_downside_relics.txt"))
assert sha(Path(env["STS2_DLL"]))==read(w/"positions-plan.json")["native"]
directory=w/"positions";directory.mkdir(exist_ok=True)
path=w/"positions-starts.json";pids=read(path) if path.exists() else {}
for i in range(meta["workers"]):
 pid=pids.get(str(i));cmd=Path("/proc")/str(pid)/"cmdline"
 if (directory/f"done-{i}").exists() or (cmd.is_file() and os.fsencode(w/"positions_guest.py") in cmd.read_bytes().split(bytes([0]))):continue
 with (directory/f"worker-{i}.log").open("ab") as output:
  p=subprocess.Popen(["nice","-n","10",python,"-I","-u",str(w/"positions_guest.py"),str(i)],cwd=meta["project"],
       env=env,stdout=output,stderr=output,stdin=subprocess.DEVNULL,start_new_session=True)
 pids[str(i)]=p.pid
 tmp=path.with_suffix(".next");tmp.write_text(json.dumps(pids));os.replace(tmp,path)
print(json.dumps(dict(pids=pids,boot=guard["boot"],plan=plan_sha,source=source_sha,time=time.time())))
""", source_sha=sha(here / "positions_guest.py"), plan_sha=sha(plan_file))
        record(role + "-positions-started",result)


def receive(role, rows):
    directory = area / role
    directory.mkdir(exist_ok=True, parents=True)
    allowed = {d["seed"]:d for d in read(plan_file)["seeds"] if d["role"] == role}
    pull = []
    for r in rows:
        seed = r["seed"]
        assert seed in allowed and all(r[k] == v for k,v in allowed[seed].items())
        assert r["n"] == len(range(r["phase"], r["available"], 8))
        dest = directory / (seed + ".pkl.gz")
        if r["n"] and not dest.is_file():pull.append(r)
    for i in range(0, len(pull), 24):
        docs = pull[i:i+24]
        files = {r["seed"] + ".pkl.gz":r for r in docs}
        data = m.remote(role,code(role,"""
import tarfile
with tarfile.open(fileobj=sys.stdout.buffer,mode="w|") as archive:
 for name in files:
  path=w/"positions"/name
  assert path.is_file() and sha(path)==files[name]["sha"]
  archive.add(path,arcname=name,recursive=False)
""",files=files),timeout=150)
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            assert set(archive.getnames()) == set(files)
            for name, doc in files.items():
                body=archive.extractfile(name).read()
                assert len(body)==doc["bytes"] and hashlib.sha256(body).hexdigest()==doc["sha"]
                path=directory/name; temp=path.with_suffix(".incoming"); temp.write_bytes(body); os.replace(temp,path)
    save(directory/"receipts.json",rows)
    record(role+"-positions",dict(plan=sha(plan_file),receipts=sha(directory/"receipts.json"),games=len(rows),
           train=sum(r["n"] for r in rows if r["split"]=="train"),held=sum(r["n"] for r in rows if r["split"]=="held"),
           bytes=sum(r["bytes"] for r in rows),at=time.time()))


def main(role):
    assert role in ("aws","gce")
    with (here/(role+"-positions-controller.lock")).open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not read(here/(role+"-exam-field.json"))["n"]==120:
            if (here/("stop-"+role+"-exam")).exists():return
            time.sleep(8)
        launch(role)
        if not (here/(role+"-positions-started.json")).exists():return
        while True:
            state=call(role,"""
d=w/"positions"
rows=[read(f) for f in sorted(d.glob("FOREST-*.json"))]
errors=[]
for f in d.glob("worker-*.log"):
 lines=f.read_text(errors="replace").splitlines()
 if any("Traceback" in l for l in lines):errors.append([f.name,lines[-1][:250]])
print(json.dumps(dict(rows=rows,errors=errors)))
""")
            if state["errors"]:raise RuntimeError(state["errors"])
            receive(role,state["rows"])
            if len(state["rows"])==192 or (here/(role+"-exam-released.json")).exists():break
            time.sleep(32)


if __name__=="__main__":
    while True:
        try:
            main(sys.argv[1])
            break
        except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
            if isinstance(exc, RuntimeError) and not any(k in str(exc).lower() for k in
                    ("timed out", "timeout", "connection", "broken pipe", "reset by peer")):
                raise
            time.sleep(16)
