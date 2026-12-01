"""Native reward revision identities and calls for the four registered Forestcraft workers."""
import hashlib,importlib,io,json,os,shutil,subprocess,sys,tarfile,time
from pathlib import Path
w=Path(__file__).resolve().parent;t=w.parent;u=t/"tpu-v6e1";c=t.parent;sys.path.insert(0,str(u))
m=importlib.import_module("tpu-control")
import controller as g4
s=importlib.import_module("field-stream");pops=importlib.import_module("pipeline-trial")
run=m.root/"python/runs/forestcraft_colab";out=run/"performance_5000/lycoris-rewards"
prefix="game-v0.114.0/";binpath="engine/Sts2Headless/bin/Release/net9.0";native_key=prefix+binpath+"/Sts2Headless.dll"
read=m.read;sha=m.sha
def record(key,doc):
 m.save(w/(key+".json"),doc);m.save(out/(key+".json"),doc)
def meta(role):return read(w/(role+"-release.json"))
def src(role):
 q=meta(role);d=Path(q["directory"]);return d/"extracted" if role=="g4" else d/"verified"/q["bundle"][:12]
def level_trial():
 q=read(out.parent/"g4-consolidation/local-recycle-replays.json");rows=q["matched"]
 assert len(rows)==4 and len({v["sha"] for v in rows})==1 and {v["threshold_mib"] for v in rows}=={520,560} and min(v["episodes"] for v in rows)>=400
 win=[v for v in rows if v["threshold_mib"]==560];ref=[v for v in rows if v["threshold_mib"]==520]
 return 560 if max(v["wall_s"] for v in win)<min(v["wall_s"] for v in ref) else 520
def overlay(files):
 buf=io.BytesIO()
 with tarfile.open(fileobj=buf,mode="w:gz",compresslevel=2) as tf:
  for name,v in files.items():
   ent=tarfile.TarInfo(name);ent.size=len(v);tf.addfile(ent,io.BytesIO(v))
 return buf.getvalue()
def credit(role,body,payload=b"",timeout=45,context=None,**opts):
 assert role in ("gce","aws")
 if context is None:
  context=dict(inc=read(w/(role+"-incumbent.json")),newsha=meta("g4")["native"],work_prefix="native-lycoris-")
 code='\n'.join(k+"="+repr(v) for k,v in dict(**context,**opts).items())+'\n'+'''
import hashlib,io,json,os,shutil,subprocess,sys,tarfile,tempfile,time
from pathlib import Path
assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==inc["boot"]
base=Path("/content/sv_rl");work=base/"throughput5000"/(work_prefix+newsha[:12]);unit=inc["unit"]
def digest(p):
 with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def state():
 pid=int(subprocess.check_output(["systemctl","show",unit,"-p","MainPID","--value"],text=True));pr=Path("/proc")/str(pid)
 args=[os.fsdecode(v) for v in (pr/"cmdline").read_bytes().split(bytes(1)) if v];entry=Path(inc["role_dir"])/"tools/remote/remote_actors.py";assert str(entry) in args
 env={s.split("=",1)[0]:s.split("=",1)[1] for v in (pr/"environ").read_bytes().split(bytes(1)) if (s:=os.fsdecode(v)).partition("=")[0] in ("STS2_DLL","STS2_DOTNET","STS2_GAME_DIR")}
 cfg=Path(args[args.index("--config")+1]);assert digest(cfg)==inc["config_sha"]
 assert args[args.index("--rank0")+1]==inc["rank"] and int(args[args.index("--actors")+1])*int(args[args.index("--envs")+1])==inc["worlds"]
 return pid,args,env
'''+body
 return json.loads(m.remote(role,code,payload,timeout=timeout))
def ready():
 spec=meta("g4")
 suite=(w/"full-worktree.log").read_text().splitlines()[-1];assert suite.startswith("48 passed, 1 skipped")
 for role in ("g4","tpu"):
  report=read(w/(role+"-tests.json"));assert report["bundle"]==meta(role)["bundle"] and report["native"]==spec["native"]
 q=read(w/"case-result.json");assert q["candidate"]==spec["native"] and q["prefix"]==265 and q["repaired"]["kind"]=="REWARDS" and q["follow"][-1]["act"]==1
 neg=read(t/"native-incidents-late/lycoris-active-controls/result.json");assert len(neg)>=16 and all(z["stuck"] and not z["done"] and z["actions_expected"]==z["action_index"] for z in neg)
 return dict(worktree=suite,cases=len(neg),fixed_seed=q["seed"],native=spec["native"],threshold=level_trial())
