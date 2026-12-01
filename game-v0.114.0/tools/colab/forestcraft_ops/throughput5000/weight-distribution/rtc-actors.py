"""Activate only the weight port on verified serving actors, retain the previous launch command."""
import importlib
import json
import os
import sys
import time
from pathlib import Path

here=Path(__file__).resolve().parent
rtc=importlib.import_module("webrtc-pair")
gce=importlib.import_module("gce-field")
out=rtc.out
def read(path):return json.loads(path.read_text())
body="""
import fcntl,hashlib,json,os,shlex,signal,subprocess,sys,time
from pathlib import Path
b=Path("/content/sv_rl")
assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==stage["boot"]
unit="forestcraft-"+node+"-collector.service";managed=node in ("aws","gce");dest=Path(stage["updated_project"])
w=dest.parents[1]/"actor-weight-route";w.mkdir(exist_ok=True)
def process():
 pid=int(subprocess.check_output(["systemctl","show",unit,"-p","MainPID","--value"])) if managed else int((b/"collector.pid").read_text())
 pr=Path("/proc")/str(pid);args=[os.fsdecode(v) for v in (pr/"cmdline").read_bytes().split(bytes(1)) if v]
 env=dict(os.fsdecode(s).split("=",1) for s in (pr/"environ").read_bytes().split(bytes(1)) if b"=" in s)
 cwd=Path(os.readlink(pr/"cwd"));cfg=cwd/args[args.index("--config")+1];rd=cwd/args[args.index("--run-dir")+1]
 return dict(pid=pid,args=args,cfg_sha=hashlib.sha256(cfg.read_bytes()).hexdigest(),dll=env["STS2_DLL"],cwd=str(cwd),run_dir=str(rd)),env
def write(p,v):
 t=p.with_suffix(".incoming");t.write_text(json.dumps(v));os.replace(t,p)
"""
def call(node,code,**kwargs):
    release=out/"staged-transport-release"/(node+".json")
    stage=read(release if release.is_file() else out/"staged-transport"/(node+".json"))
    header="\n".join(k+"="+repr(v) for k,v in dict(stage=stage,node=node,**kwargs).items())+"\n"
    return json.loads(rtc.remote(node,header+body+code,timeout=165))
def state(node):
    return call(node,'''
p,env=process();s=json.loads((Path(p["run_dir"])/"collector.json").read_text());p["status"]=s
print(json.dumps(p))
''')
def change(node,mode):
    directory=out/"serving-routes"/node;original=directory/"original.json"
    if not original.is_file():
        p=state(node);assert (("--weight-port" in p["args"])==(node=="gce")) and "native-526567384b79/" in p["dll"];rtc.save(original,p)
    original_state=read(original);assert mode in ("direct","relay","zstd")
    status=call(node,'''
lock=(w/"transition.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX)
prev,env=process();pid=prev["pid"];proc=Path("/proc")/str(pid)
record=w/(mode+"-process.json")
orig=original["args"]
assert prev["cfg_sha"]==original["cfg_sha"] and prev["dll"]==original["dll"]
updated=orig.copy()
i=next(i for i,v in enumerate(orig) if v.endswith("/tools/remote/remote_actors.py"))
updated[i]=str(dest/"tools/remote/remote_actors.py")
if mode=="direct":
 updated+=["--weight-port","47326","--weight-codec","zstd"]
elif node=="gce":
 assert orig[orig.index("--weight-port")+1]=="47324" and orig[orig.index("--weight-codec")+1]=="zlib"
 updated[updated.index("--weight-codec")+1]="zstd"
else:
 assert "--weight-port" not in orig and "--weight-codec" not in orig
 updated+=["--weight-codec","zstd"]
for name,h in stage["hashes"].items():
 if name.endswith(".py"):assert hashlib.sha256((dest/name).read_bytes()).hexdigest()==h
assert orig[orig.index("--port")+1]=="47321" and "--weight-deltas" in orig
args=orig if mode=="relay" else updated
if prev["args"]==args:
 print(json.dumps(dict(pid=pid,previous=pid,mode=mode,unchanged=True,at=time.time())));sys.exit()
assert prev["args"]==(updated if mode=="relay" else orig)
assert all(not any(x in v for x in ("\\n","\\r","$","%")) for v in args)
if managed:
 conf=Path("/etc/systemd/system")/(unit+".d")/"96-forestcraft-weights.conf"
 text="[Service]\\nExecStart=\\nExecStart="+shlex.join(updated)+"\\n"
 if mode!="relay":
  assert not conf.exists() or conf.read_text()==text
  local=w/"wei.conf";local.write_text(text);subprocess.run(["sudo","-n","install","-m","0644",str(local),str(conf)],check=True)
 else:
  assert conf.read_text()==text;subprocess.run(["sudo","-n","rm","--",str(conf)],check=True)
 subprocess.run(["sudo","-n","systemctl","daemon-reload"],check=True);subprocess.run(["sudo","-n","systemctl","restart",unit],check=True,timeout=100)
 new=int(subprocess.check_output(["systemctl","show",unit,"-p","MainPID","--value"]))
 assert new>0 and new!=pid
else:
 assert Path("/proc/self/cgroup").read_text().strip()=="0::/" and os.getpgid(pid)==pid and os.path.samefile(args[0],proc/"exe")
 trans=w/(mode+"-"+str(time.time_ns()));trans.mkdir()
 born=(proc/"stat").read_text().rsplit(")",1)[1].split()[19]
 helper=trans/"stop-collector.py"
 helper.write_text("import os,select,signal\\nfrom pathlib import Path\\npid="+str(pid)+"\\np=Path('/proc')/str(pid)\\n"
   +"fd=os.pidfd_open(pid)\\nassert p.joinpath('stat').read_text().rsplit(')',1)[1].split()[19]=="+repr(born)+"\\n"
   +"assert "+repr(os.fsencode(prev["args"][i]))+" in p.joinpath('cmdline').read_bytes().split(bytes(1))\\n"
   +"signal.pidfd_send_signal(fd,signal.SIGTERM)\\nf=select.poll();f.register(fd,select.POLLIN)\\n"
   +"if not f.poll(90000):\\n signal.pidfd_send_signal(fd,signal.SIGKILL);assert f.poll(10000)\\n")
 launcher=trans/"forestcraft-collector.sh"
 launcher.write_text("set -euo pipefail\\ncd "+shlex.quote(prev["cwd"])+"\\nexec 8>"+shlex.quote(str(trans/"startup.lock"))+"\\nflock -n 8\\n"
   +"echo $$ >"+shlex.quote(str(trans/"next.pid"))+"\\nmv "+shlex.quote(str(trans/"next.pid"))+" "+shlex.quote(str(b/"collector.pid"))+"\\n"
   +shlex.join([sys.executable,str(helper)])+"\\nexec 9>"+shlex.quote(str(b/"collector.lock"))+"\\nflock 9\\nexec "+shlex.join(args)+"\\n")
 logfile=b/("candidate/collector.log" if node=="sv-elf-gpu1" else "collector.log")
 with logfile.open("ab") as f:
  child=subprocess.Popen(["bash",str(launcher)],cwd=prev["cwd"],env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
 new=child.pid
rec=dict(pid=new,previous=pid,mode=mode,boot=stage["boot"],at=time.time(),config_sha=prev["cfg_sha"],dll=prev["dll"],args=args)
write(record,rec);print(json.dumps(rec))
''',original=original_state,mode=mode)
    rtc.save(directory/(mode+"-process.json"),status);return status
def ready(node,mode,codec,bound,after,seconds=340):
    deadline=time.monotonic()+seconds
    while time.monotonic()<deadline:
        try:
            p=state(node);s=p["status"]
            if s.get("weights_t",0)>after and s.get("weight_route","relay")==mode and s.get("weight_codec","zlib")==codec and s["version"]>bound and s.get("alive")==int(p["args"][p["args"].index("--actors")+1]) and s.get("restarts")==0:
                assert ("--weight-port" in p["args"])==(mode=="direct")
                return p
        except (OSError,ValueError,KeyError,RuntimeError):pass
        time.sleep(7)
    raise RuntimeError("Waiting for fresh "+mode+" "+codec+" serving policies on "+node)
if __name__=="__main__":print(change(sys.argv[1],sys.argv[2]))
