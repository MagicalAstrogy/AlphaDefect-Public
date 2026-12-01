"""Replace the completed AWS crossover with the identical production actor and attest fresh PPO intake."""
import hashlib
import importlib
import io
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

local = Path(__file__).resolve().parent
top = local.parent
sys.path[:0] = [str(top/"weight-distribution"), str(top/"hardware"), str(top.parent/"ritsu-06161")]
from stage import root, save, remote
from window import native
actors = importlib.import_module("rtc-actors")
report = root/"python/runs/forestcraft_colab/performance_5000"
run = report/"cpu-collectors/aws-live-groups/after-final-room"
read = lambda path: json.loads(path.read_text())
weight_release = read(report/"weight-distribution/staged-transport-release/aws.json")
previous = read(report/"weight-distribution/serving-zstd/aws.json")["state"]
names = ["python/sts2rl/actor.py", "python/sts2rl/features.py"]
contents = {n: (root/n).read_bytes() for n in names}
hashes = {n: hashlib.sha256(data).hexdigest() for n, data in contents.items()}
basis = {names[0]: "22ddb309737c1eddae455ecd575bd0992124c425db62aec4be409bd6aacae256",
         names[1]: "8695fefe3a9a94888f2215a61fbcb7b19f9e3d0da65b12b057948abbdcc2deb5"}
program = r'''
import fcntl,hashlib,io,json,os,re,shlex,shutil,subprocess,sys,tarfile,tempfile,time
from pathlib import Path
assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==release["boot"]
src=Path(release["updated_project"])
tag=hashlib.sha256(json.dumps([release["profile"],hashes],sort_keys=True).encode()).hexdigest()
w=Path("/content/sv_rl/throughput5000")/("cpu-inference-"+tag[:12])
w.mkdir(exist_ok=True);lock=(w/"update.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX)
dst=w/"release/game-v0.114.0"
def digest(path):
 with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def write(path,record):
 temp=path.with_suffix(".part");temp.write_text(json.dumps(record,indent=2));os.replace(temp,path)
def ctl(*args):subprocess.run(["sudo","-n","systemctl",*args],check=True,timeout=95,stdout=subprocess.DEVNULL)
unit="forestcraft-aws-collector.service"
conf=Path("/etc/systemd/system")/(unit+".d")/"98-forestcraft-cpu-inference.conf"
args=previous["args"].copy();entry=next(i for i,s in enumerate(args) if s.endswith("/tools/remote/remote_actors.py"))
assert args[entry]==str(src/"tools/remote/remote_actors.py")
args[entry]=str(dst/"tools/remote/remote_actors.py")
assert all(re.fullmatch(r"[a-zA-Z0-9_./:=+\-]+",s) for s in args)
text="[Service]\nExecStart=\nExecStart="+shlex.join(args)+"\n"
def pid_args():
 pid=int(subprocess.check_output(["systemctl","show",unit,"-p","MainPID","--value"]))
 argv=(Path("/proc")/str(pid)/"cmdline").read_bytes().split(bytes(1))
 return pid,[os.fsdecode(x) for x in argv if x]
if op=="rollback":
 if conf.exists():
  assert conf.read_text()==text
  subprocess.run(["sudo","-n","rm","--",str(conf)],check=True);ctl("daemon-reload");ctl("restart",unit)
 print(json.dumps(dict(restored=not conf.exists(),pid=pid_args()[0],at=time.time())));sys.exit()
def verify(directory):
 for key,d in hashes.items():assert digest(directory/key)==d
 for key,d in release["hashes"].items():
  if key.endswith(".py"):assert digest(directory/key)==d
if op=="stage":
 if not dst.exists():
  for key,d in basis.items():assert digest(src/key)==d
  target=Path(tempfile.mkdtemp(dir=w));project=target/"game-v0.114.0"
  shutil.copytree(src,project,copy_function=os.link,symlinks=True,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
  with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as tf:
   assert set(tf.getnames())==set(hashes)
   for key,d in hashes.items():
    data=tf.extractfile(key).read();assert hashlib.sha256(data).hexdigest()==d
    original=project/key;tmp=original.with_suffix(".new");tmp.write_bytes(data);tmp.chmod(original.stat().st_mode&0o777);os.replace(tmp,original)
  verify(project);target.rename(dst.parent)
 verify(dst)
 help=subprocess.check_output([args[0],"-I",str(dst/"tools/remote/remote_actors.py"),"--help"],timeout=30)
 assert b"--weight-codec" in help and b"--actor-threads" in help
 print(json.dumps(dict(project=str(dst),tag=tag,source=release["profile"],updated=hashes,boot=release["boot"])));sys.exit()
verify(dst);live,current=pid_args();recfile=w/"applied.json"
if conf.is_file():
 assert conf.read_text()==text and current==args
else:
 wrapper=Path("/content/sv_rl/throughput5000/cpu-actor-groups-after-final-room/launch.py")
 assert str(wrapper) in current and [a for a in current if a!=str(wrapper)]==previous["args"]
 assert digest(Path(args[args.index("--config")+1]))==previous["cfg_sha"]
 assert (conf.parent/"97-forestcraft-cpu-batch-trial.conf").is_file()
 resolution=w/"unit.conf";resolution.write_text(text)
 subprocess.run(["sudo","-n","install","-m","0644",str(resolution),str(conf)],check=True);ctl("daemon-reload")
 try:
  ctl("restart",unit);newpid,actual=pid_args();assert newpid!=live and actual==args
 except BaseException:
  assert conf.read_text()==text
  subprocess.run(["sudo","-n","rm","--",str(conf)],check=True);ctl("daemon-reload");ctl("restart",unit);raise
 write(recfile,dict(previous_pid=live,pid=newpid,tag=tag,entry=args[entry],at=time.time(),boot=release["boot"]))
print(recfile.read_text())
'''

def operate(op):
    packet = io.BytesIO()
    if op == "stage":
        with tarfile.open(fileobj=packet, mode="w") as archive:
            for key, data in contents.items():
                member = tarfile.TarInfo(key)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
    params = dict(release=weight_release, previous={k: previous[k] for k in ("args", "cfg_sha")},
                  hashes=hashes, basis=basis, op=op)
    header = "\n".join(k+"="+repr(v) for k,v in params.items())+"\n"
    return json.loads(remote("aws", header+program, packet.getvalue(), timeout=170))

def main():
    assert read(run/"paired-result.json")["conditional_block_interval"][0] > 1
    assert read(run/"both-selected.json")["assignment"]["treated"] == [600,601]
    assert read(run/"integrated-parity.json")["field_output_tensors_equal"] == 336
    assert "39 passed" in (local/"integrated-tests.log").read_text()
    staged = operate("stage")
    save(run/"integrated-staged.json", staged)
    if (run/"integrated-accepted.json").is_file():
        return
    cutoff_file = run/"integrated-cutoff.json"
    if not cutoff_file.is_file():
        save(cutoff_file, dict(version=native(2**31)["version"], at=time.time()))
    cutoff = read(cutoff_file)["version"]
    change = operate("apply")
    save(run/"integrated-process.json", change)
    end = time.monotonic()+420
    ready = {}
    while time.monotonic() < end:
        try:
            process = actors.state("aws")
            status = process["status"]
            train = native(cutoff+1)
            for r in train["records"]:
                if r["epochs"] and not r["skipped"]:
                    for rank in ("600","601"):
                        contribution = r["ranks"].get(rank)
                        if contribution and contribution[0] and contribution[1] > cutoff:
                            ready[rank] = dict(update=r["version"], used=contribution[0], min_policy=contribution[1])
            if (len(ready)==2 and process["pid"]==change["pid"] and process["cfg_sha"]==previous["cfg_sha"] and
                process["dll"]==previous["dll"] and status.get("version",0)>cutoff and status.get("alive")==2 and
                status.get("weight_codec")=="zstd" and status.get("started",0)>=change["at"]-9):
                save(run/"integrated-accepted.json", dict(change=change, ranks=ready, cutoff=cutoff, process=process, verified=time.time()))
                print("Production CPU grouping reached PPO", ready, flush=True)
                return
        except (RuntimeError, subprocess.SubprocessError, OSError, ValueError):
            pass
        time.sleep(9)
    save(run/"integrated-rollback.json", operate("rollback"))
    raise RuntimeError("The integrated AWS source did not complete its live acceptance window")

if __name__ == "__main__":
    main()
