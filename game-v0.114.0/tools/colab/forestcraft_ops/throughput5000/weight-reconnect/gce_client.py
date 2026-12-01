"""Install the verified preferred-codec recovery on the existing GCE collector."""
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

here=Path(__file__).resolve().parent
t=here.parent
c=t/"certified-practice"
sys.path.insert(0,str(t/"puppet-revival"))
from stage_puppets import m,read,run,save,overlay
from roll_common import credit
from donors import credit_live,hits
from role_stage import cpu_role
out=run/"performance_5000/weight-reconnect"
west=t.parent/"gce-west4"
test="python/tests/test_weight_reconnect.py"
bridge="python/sts2rl/bridge.py"
entry="tools/remote/remote_actors.py"
relay="tools/remote/collector_relay.py"
original=read(t/"puppet-revival/gce-admission.json")


def record(name,doc):
    for folder in (here,out):save(folder/(name+".json"),doc)


def design():
    release=read(west/"release.json")
    index=read(west/"file-hashes.json")
    source=read(west/"source-process.json")["sources"]
    assert all(index["game-v0.114.0/"+n][0]==h for n,h in source.items())
    new=m.sha(m.root/bridge)
    assert new!=source[bridge] and m.sha(m.root/relay)==index["game-v0.114.0/"+relay][0]
    base=read(west/"active-stage.json")["updated_project"]
    spec=dict(role_dir=base,stage="/content/sv_rl/throughput5000/weight-retry-"+new[:12]+"/game-v0.114.0",
              boot=original["boot"],unit="forestcraft-gce-collector.service",worlds=30,rank="500",native=original["native"],
              ritsu=original["ritsu"],config_sha=original["config"],release=release["bundle"],sources=source,
              replacements={bridge:new,test:m.sha(m.root/test)},relay=index["game-v0.114.0/"+relay][0],
              entry=entry,test=test,bridge=bridge,old_bridge=source[bridge],entry_sha=source[entry])
    if (here/"design.json").exists():assert read(here/"design.json")==spec
    else:record("design",spec)
    return spec


def provider(active,body,payload=b"",timeout=60,**kwargs):
    spec=read(here/"design.json")
    inc={k:spec[k] for k in ("boot","unit","config_sha","worlds","rank")}
    inc["role_dir"]=spec["stage" if active else "role_dir"]
    context=dict(inc=inc,newsha=spec["native"],work_prefix="native-puppets-")
    for i in range(4):
        try:
            return credit("gce",body,payload,timeout=timeout,context=context,plan=spec,**kwargs)
        except (RuntimeError,subprocess.TimeoutExpired) as exc:
            if (not isinstance(exc,subprocess.TimeoutExpired) and not any(s in str(exc) for s in
                    ("Connection timed out","Connection reset","Connection closed","Broken pipe"))) or i==3:raise
            time.sleep(i*2+2)


def resources():
    index=read(west/"file-hashes.json")
    prefix="game-v0.114.0/"
    return {n[len(prefix):]:v[0] for n,v in index.items() if n.startswith((prefix+"python/sts2rl/",prefix+"python/sts2env/"))
            and not n.endswith(".py")}


ASSETS="""
for n,h in asset_files.items():
 src=original/n;dst=stage/n
 assert digest(src)==h
 if not dst.exists():dst.symlink_to(src)
 assert digest(dst)==h
for name in ("engine","game"):
 dst=stage/name
 if not dst.exists():dst.symlink_to(original/name,target_is_directory=True)
 assert dst.resolve()==(original/name).resolve()
"""


STAGE="""
pid,args,env=state()
original=Path(plan["role_dir"]);stage=Path(plan["stage"])
assert pid==incumbent and args[args.index("--actors")+1]=="3" and args[args.index("--envs")+1]=="10"
assert args[args.index("--weight-codec")+1]=="zstd" and "--weight-port" in args
cfg=json.loads(Path(args[args.index("--config")+1]).read_text())
assert cfg["solver_share"]==0 and cfg["full_card_pool"] and cfg["nostalgic_cards"]
native=Path(env["STS2_DLL"]);assert digest(native)==plan["native"]
assert all(digest(original/n)==h for n,h in plan["sources"].items())
stage.mkdir(parents=True,exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as arc:
 assert set(arc.getnames())==set(plan["replacements"])
 for n,h in plan["replacements"].items():
  p=stage/n;p.parent.mkdir(parents=True,exist_ok=True)
  b=arc.extractfile(n).read();assert hashlib.sha256(b).hexdigest()==h
  if p.is_file():assert p.read_bytes()==b
  else:
   tmp=p.with_suffix(".incoming");tmp.write_bytes(b);tmp.replace(p)
for n,h in {**plan["sources"],"tools/remote/collector_relay.py":plan["relay"]}.items():
 if n in plan["replacements"]:continue
 src=original/n;dst=stage/n;dst.parent.mkdir(parents=True,exist_ok=True)
 if not dst.exists():
  if n==plan["entry"]:shutil.copyfile(src,dst)
  else:dst.symlink_to(src)
 assert digest(dst)==h
for folder in ("sts2rl","sts2env"):
 pkg=original/"python"/folder
 for f in pkg.glob("*.py"):
  dst=stage/"python"/folder/f.name
  if not dst.exists():dst.symlink_to(f)
  if dst!=stage/plan["bridge"]:assert digest(dst)==digest(f)
"""+ASSETS+"""
verify="import runpy,sys; from pathlib import Path; sys.path.insert(0,sys.argv.pop(1)); from sts2rl import bridge; assert Path(bridge.__file__).resolve()==Path(sys.argv.pop(1)); target=sys.argv.pop(1); sys.argv=[target]; runpy.run_path(target,run_name='__main__')"
proc=subprocess.run([args[0],"-I","-c",verify,str(stage/"python"),str(stage/plan["bridge"]),str(stage/plan["test"])],
 text=True,capture_output=True,timeout=25)
assert proc.returncode==0 and "Ran 2 tests" in proc.stderr and "skipped" not in proc.stderr and proc.stderr.strip().endswith("OK"),proc.stderr[-800:]
print(json.dumps(dict(boot=inc["boot"],pid=pid,bridge=digest(stage/plan["bridge"]),entry=digest(stage/plan["entry"]),
 config=inc["config_sha"],native=digest(native),sources=len(plan["sources"]),assets=asset_files,real_reconnect_cases=2,at=time.time())))
"""


def change(on,prior):
    body="""
pid,args,env=state();dest=Path("/etc/systemd/system")/(unit+".d")/"zzzzz-forestcraft-weight-retry.conf"
old=str(Path(plan["role_dir"])/plan["entry"]);new=str(Path(plan["stage"])/plan["entry"])
src=Path(plan["stage"])/"weight-service.conf"
def system(*a):subprocess.run(["sudo","-n",*map(str,a)],check=True,capture_output=True,timeout=105)
if enable:
 import re
 assert pid==expected and not dest.exists() and args.count(old)==1 and all(re.fullmatch(r"[A-Za-z0-9_./:=+-]+",a) for a in args)
 newargs=[new if x==old else x for x in args]
 text="[Service]"+chr(10)+"ExecStart="+chr(10)+"ExecStart="+" ".join(newargs)+chr(10)
 src.write_text(text)
 assert digest(Path(plan["stage"])/plan["bridge"])==plan["replacements"][plan["bridge"]]
 try:
  system("install","-m","0644",src,dest.with_suffix(".staged"));system("mv","--",dest.with_suffix(".staged"),dest)
  system("systemctl","daemon-reload");system("systemctl","restart",unit)
 except BaseException:
  if dest.exists() and dest.read_text()==text:
   system("rm","--",dest);system("systemctl","daemon-reload");system("systemctl","restart",unit)
  raise
else:
 assert pid==expected and dest.read_text()==src.read_text()
 system("rm","--",dest);system("systemctl","daemon-reload");system("systemctl","restart",unit)
 newargs=[old if x==new else x for x in args]
pid2=int(subprocess.check_output(["systemctl","show",unit,"-p","MainPID","--value"],text=True))
newproc=Path("/proc")/str(pid2)
actual=[os.fsdecode(x) for x in (newproc/"cmdline").read_bytes().split(bytes(1)) if x]
assert pid2!=pid and actual==newargs
print(json.dumps(dict(boot=inc["boot"],pid=pid2,previous=pid,all_other_arguments_preserved=True,at=time.time())))
"""
    return provider(not on,body,enable=on,expected=prior,timeout=155)


def active_pid():
    q=m.remote("gce",'''import json,os,subprocess
from pathlib import Path
pid=int(subprocess.check_output(["systemctl","show","forestcraft-gce-collector.service","-p","MainPID","--value"],text=True))
args=(Path("/proc")/str(pid)/"cmdline").read_bytes().split(bytes(1))
print(json.dumps(dict(boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),pid=pid,
 entry=next(os.fsdecode(v) for v in args if v.endswith(b"/tools/remote/remote_actors.py")))))''',timeout=24)
    q=json.loads(q);assert q["boot"]==original["boot"];return q


def verify(pid,cut):
    for _ in range(70):
        try:
            r=credit_live("gce",lambda role,body,**kw:provider(True,body,**kw))
            if r["pid"]==pid and r["count"]==r["maps"]==30 and r["alive"]==3 and r["route"]=="direct" and r["policy"]>cut:
                if not (here/"mapped.json").exists():
                    sample=m.native(2**31,node=m.leader);record("mapped",dict(**r,cut=sample["version"]))
                lower=read(here/"mapped.json")["cut"]
                p=hits(["500","501","502"],lower)
                if len(p)==3:
                    spec=read(here/"design.json")
                    assert r["native"]==spec["native"] and r["ritsu"]==spec["ritsu"]
                    record("admission",dict(**r,cut=lower,ranks=p,boot=spec["boot"],role_dir=spec["stage"],
                                            config=spec["config_sha"],bridge=spec["replacements"][bridge],at=time.time()))
                    return
        except (RuntimeError,KeyError,OSError,subprocess.SubprocessError,ValueError):pass
        time.sleep(7)
    raise TimeoutError("New GCE collector has not supplied all three optimizer ranks")


def deploy():
    spec=design()
    old=read(c/"restored.json")
    assert old["boot"]==spec["boot"] and old["cfg"]==spec["config_sha"]
    if not (here/"preflight.json").exists():
        packet=overlay({n:(m.root/n).read_bytes() for n in spec["replacements"]})
        r=provider(False,STAGE,packet,incumbent=old["pid"],asset_files=resources(),timeout=100)
        assert r["bridge"]==spec["replacements"][bridge] and r["real_reconnect_cases"]==2
        record("preflight",r)
    while not (c/"restored-admission.json").exists() or not (here/"local-verified.json").exists():
        if read(run/"archetypes_state.json")["mastered"]:return
        time.sleep(10)
    assert read(here/"local-verified.json")["bridge"]==spec["replacements"][bridge]
    # Include a full post-restart baseline on the original GCE profile before comparing this module.
    first=read(c/"restored-admission.json")
    while time.time()<first["at"]+620:
        if read(run/"archetypes_state.json")["mastered"]:return
        time.sleep(12)
    if (here/"admission.json").exists():return
    cur=m.native(2**31,node=m.leader)
    if not (here/"cut.json").exists():record("cut",dict(version=cur["version"],learner=cur["pid"],at=time.time()))
    try:
        if not (here/"started.json").exists():
            active=active_pid()
            if active["entry"]==str(Path(spec["stage"])/entry):
                launch=dict(pid=active["pid"],boot=active["boot"],previous=old["pid"],recovered_acknowledgement=True,at=time.time())
            else:launch=change(True,old["pid"])
            record("started",launch)
        verify(read(here/"started.json")["pid"],read(here/"cut.json")["version"])
    except BaseException:
        current=active_pid()
        if current["entry"]==str(Path(spec["stage"])/entry):
            record("rolled-back",change(False,current["pid"]))
        raise


if __name__=="__main__":
    with (here/"roll.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        deploy()
