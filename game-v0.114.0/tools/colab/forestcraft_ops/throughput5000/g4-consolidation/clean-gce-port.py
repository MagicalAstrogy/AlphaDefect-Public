"""Remove the retired L4-only weight port from the active GCE collector while retaining its Zstd path."""
from pathlib import Path
import hashlib,importlib,json,os,subprocess,sys,time
from controller import c,d,name,out,read,save
sys.path[:0]=[str(d.parent/"weight-distribution"),str(d.parent/"hardware")]
gce=importlib.import_module("gce-field")
from window import native

def change():
 assert read(out/"single-colab-confirmed.json")["new_primary"]==name
 assert read(out/"old-gce-key-revoked.json")["receipt"]["installed"] is False
 assert read(out.parent/"tpu-v6e1/two-core-before.json")["wall_seconds"]>=600
 current=native(2**31,node=name)
 floor=current["version"]
 old_hash="4f9876b35eed609d100281b7417daab321f9c2c8a1ae03026fea50c3811923db"
 result=gce.node(gce.inspect_code+r'''
import shlex,tempfile
old=process();args=old["args"];args_sha=hashlib.sha256(chr(0).join(args).encode()).hexdigest()
folder=Path("/etc/systemd/system")/(unit+".d");file=folder/"96-forestcraft-weights.conf"
backup=work/"collector-before-g4-port-cleanup.conf";label=work/"g4-collector-port-change.json"
if "--weight-port" not in args:
 rec=json.loads(label.read_text());assert rec["after_argv_sha"]==args_sha;print(json.dumps(rec));sys.exit()
assert args_sha==expected and args[args.index("--weight-port")+1]=="47324" and args[args.index("--port")+1]=="47321"
assert args[args.index("--weight-codec")+1]=="zstd" and "--weight-deltas" in args
assert [args[args.index("--"+k)+1] for k in ("actors","envs","rank0","actor-threads")]==["3","10","500","2"]
prior=file.read_text();lines=prior.splitlines(keepends=True)
start_line,=[line for line in lines if line.startswith("ExecStart=") and shlex.split(line[len("ExecStart="):])==args]
assert str(file) in subprocess.check_output(["systemctl","show",unit,"-p","DropInPaths","--value"],text=True).split()
def content(a):return prior.replace(start_line,"ExecStart="+shlex.join(a)+"\n",1)
if not backup.exists():backup.write_text(prior)
else:assert prior==backup.read_text()
suffix=args.index("--weight-port");updated=args[:suffix]+args[suffix+2:]
def install(raw):
 local=work/"g4-collector-port-candidate.conf";local.write_text(raw)
 temp=folder/"96-forestcraft-weights.staging"
 subprocess.run(["sudo","-n","install","-m","0644",str(local),str(temp)],check=True)
 subprocess.run(["sudo","-n","mv","-f","--",str(temp),str(file)],check=True)
 subprocess.run(["sudo","-n","systemctl","daemon-reload"],check=True)
 subprocess.run(["sudo","-n","systemctl","restart",unit],check=True,timeout=95)
try:
 install(content(updated))
 for _ in range(20):
  try:
   now=process()
   if now["args"]==updated and now["config_sha"]==old["config_sha"] and now["dll"]==old["dll"]:break
  except (FileNotFoundError,ProcessLookupError,ValueError,KeyError):pass
  time.sleep(.5)
 else:raise RuntimeError("GCE collector did not adopt the exact validated G4 port-only change")
except Exception:
 install(prior);raise
rec=dict(pid=now["pid"],previous_pid=old["pid"],before_argv_sha=args_sha,after_argv_sha=hashlib.sha256(chr(0).join(updated).encode()).hexdigest(),
 config=now["config_sha"],dll=now["dll"],codec="zstd",port=47321,boot=stage["boot"],time=time.time())
write(label,rec);print(json.dumps(rec))
''',expected=old_hash)
 save(out/"gce-collector-port-change.json",dict(cutoff=floor,**result))
def main():
 if not (out/"gce-collector-port-change.json").is_file():change()
 rec=read(out/"gce-collector-port-change.json");cut=rec["cutoff"];deadline=time.monotonic()+780
 while time.monotonic()<deadline:
  a=gce.status();s=a.get("status",{})
  if a["pid"]==rec["pid"] and "--weight-port" not in a["args"] and s.get("weight_route")=="relay" and s.get("weight_codec")=="zstd" and s.get("version",-1)>cut and s.get("alive")==3:
   n=native(cut+1,node=name)
   hits={}
   for row in n["records"]:
    if row["epochs"]<=0 or row["skipped"] or row["rows"]!=sum(v[0] for v in row["ranks"].values()):continue
    for k in ("500","501","502"):
     v=row["ranks"].get(k)
     if v and v[0]>0 and v[1]>cut:hits.setdefault(k,dict(first=row["version"],used=v[0],min_policy=v[1]))
   if len(hits)==3:
    save(out/"gce-current-weight-route.json",dict(cutoff=cut,version=n["version"],gce_pid=a["pid"],learner_pid=n["pid"],ranks=hits,
     live_engines=s.get("envs",10)*s.get("actors",3),installed_version=s["version"],codec=s["weight_codec"],route=s["weight_route"],
     port=s["weight_port"],fresh_transfer_s=s.get("weight_transfer_s"),at=time.time()))
    print("Confirmed GCE contributors on the permanent G4 weight relay",n["version"],flush=True);return
  time.sleep(7)
 raise RuntimeError("No genuine fresh GCE PPO rows on the new primary route within the validation window")
if __name__=="__main__":main()
