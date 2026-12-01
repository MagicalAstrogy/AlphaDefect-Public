"""Certify the TPU runtime and attribute only rows fed into a completed G4 PPO update."""
import importlib,json,os,subprocess,sys,time
from pathlib import Path
m=importlib.import_module("tpu-control")
def register():
 own=m.read(m.c/"campaign-ownership.json");host=m.read(m.w/"host.json");runtime=m.read(m.w/"release.json")
 assert own["learner_session"]==m.leader and m.name not in own.get("retired_colab",{})
 old=own["colab"].get(m.name);entry=dict(boot=host["boot"],release=runtime["bundle"],rank=900,role="tpu_collector")
 if old is not None:assert old==entry
 own["colab"][m.name]=entry;m.save(m.c/"campaign-ownership.json",own)
 unit="forestcraft-colab-monitor-tpu-v6e1.service"
 if subprocess.run(["systemctl","--user","is-active","--quiet",unit]).returncode:
  subprocess.run(["systemd-run","--user","--unit="+unit,"--collect","-p","Restart=on-failure","-p","RestartSec=12s",
                  "/usr/bin/python3",str(m.c/"collector-monitor.py"),m.name],capture_output=True,check=True)
def actual(probe=None):
 return (probe or m.call)(r'''
import psutil
plan=json.loads((w/"shape.json").read_text());rec=json.loads((w/"collector-start.json").read_text());p=psutil.Process(rec["pid"])
assert int((b/"collector.pid").read_text())==p.pid and os.getsid(p.pid)==p.pid
rt=w/"release"
if plan.get("release_field"):
 spec=json.loads((w/"adaptive-release.json").read_text());assert spec["bundle"]==plan["release_field"]==rec["release"];rt=w/("standby-"+spec["bundle"][:12])
args=p.cmdline();assert str(rt/"game-v0.114.0/tools/remote/remote_actors.py") in args
assert args[args.index("--device")+1]=="tpu" and args[args.index("--rank0")+1]=="900"
actors=[ch for ch in p.children() if any("spawn_main" in v for v in ch.cmdline())]
active=actors[0] if len(actors)==1 else None
natives=[x for x in p.children(recursive=True) if x.name()=="dotnet" and any(i.endswith("/Sts2Headless.dll") for i in x.cmdline())]
expected=rt/"game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
assert all(str(expected) in n.cmdline() and n.environ().get("STS2_GAME_DIR")==str(rt/"game-v0.114.0/game/v0.114.0") for n in natives)
log=w/"collect.log"
with log.open("rb") as stream:
 stream.seek(max(rec.get("log_offset",0),log.stat().st_size-120000));lines=stream.read().decode(errors="replace").splitlines()
first=next((line for line in lines if "Actor completed policy, value and shaping inference on xla:" in line),None)
sfile=b/"runs/collector/collector.json";status=json.loads(sfile.read_text()) if sfile.is_file() else {}
if status.get("started",0)<rec["time"]-1:status={}
mapped=False
if active:
 mapped=any("libtpu.so" in v for v in (Path("/proc")/str(active.pid)/"maps").read_text().splitlines())
print(json.dumps(dict(boot=expected_boot,ppid=p.pid,actor=active.pid if active else None,native_engines=len(natives),native_sha=sha(expected),
 libtpu_mapped=mapped,real_game_inference=first,mode=status.get("device"),latest_version=status.get("version"),sent=status.get("sent",0),
 restarts=status.get("restarts",0),connected=status.get("connected"),error=status.get("actor_err"),last_log_time=log.stat().st_mtime,time=time.time())))
''')
def main():
 plan=m.read(m.w/"shape.json");cut=plan["baseline_version"];limit=time.monotonic()+1350
 while time.monotonic()<limit:
  try:
   proof=actual();m.record("collector-latest",proof);assert proof["native_sha"]==m.read(m.w/"release.json")["native"]
   rows=m.native(cut+1,node=m.leader);assert rows["pid"]==m.current_learner()["pid"]
   first=next((r for r in sorted(rows["records"],key=lambda q:q["version"]) if r["epochs"]>0 and r["skipped"]==0 and
               r["rows"]==sum(v[0] for v in r["ranks"].values()) and r["ranks"].get("900",[0,-1])[0]>0 and r["ranks"]["900"][1]>cut),None)
   if first and proof["libtpu_mapped"] and proof["native_engines"]==plan["envs"] and proof["real_game_inference"] and proof["sent"]>0 and proof["mode"]=="tpu":
    proof.update(first_ppo=first,learner_pid=rows["pid"],rank=900,field_shape=plan,cu_h=m.read(m.w/"allocation.json")["cu_per_hour"])
    m.record("first-ppo",proof);register()
    print("Verified actual TPU actor and accepted PPO rows",first["version"],first["ranks"]["900"],flush=True);return
  except (OSError,RuntimeError,ValueError,subprocess.SubprocessError) as e:
   print("Waiting for real TPU collector",type(e).__name__,flush=True)
  time.sleep(12)
 raise RuntimeError("No confirmed TPU actor and PPO update before the trial deadline")
if __name__=="__main__":main()
