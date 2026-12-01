"""Deploy a verified OpenXLA candidate for a matched live TPU rollout and restore the measured incumbent if needed."""
import fcntl,importlib,json,os,subprocess,sys,time
from pathlib import Path

TRAINING_PYTHON = os.path.expanduser(os.environ.get("FORESTCRAFT_PYTHON") or sys.executable)

m=importlib.import_module("tpu-control");ops=importlib.import_module("pipeline-trial");s=ops.s
stage=m.read(m.w/"compiled-staged.json");label="compiled240"
def physical():
 entry="compiled-package-parity.py";m.transfer(entry,m.w/"parity.py")
 program=m.code('''
import importlib.util
spec=importlib.util.spec_from_file_location("host",w/"tpu_host.py");host=importlib.util.module_from_spec(spec);spec.loader.exec_module(host)
host.rt=Path(directory);host.game=host.rt/"game-v0.114.0";python=host.game/"python"
assert sha(python/"sts2rl/tpu_actor.py")==actor_hash and sha(python/"sts2rl/model.py")==model_hash
args=[str(w/"xla-env312/bin/python"),"-I","-u",str(w/entry),"--backend","TPU","--native-smoke","--wide","--collector-cache",str(b/"runs/collector"),
 "--source",str(python),"--config",str(w/"train-config.json"),"--corpus",str(w/"parity-corpus.pkl"),"--weights",str(w/"parity-weight-1305.pt"),str(w/"parity-weight.pt"),"--report",str(w/"compiled-final-parity.json")]
with (w/"compiled-final-parity.log").open("wb") as f:result=subprocess.run(args,env=host.env_base(),cwd=w,stdin=subprocess.DEVNULL,stdout=f,stderr=f,timeout=240)
assert result.returncode==0
q=json.loads((w/"compiled-final-parity.json").read_text());q["compiled_buckets"]=[l for l in (w/"compiled-final-parity.log").read_text().splitlines() if l.startswith("Compiled TPU policy for ")]
assert q["compiled_buckets"] and q["native_policy_preflight"]["real_frames"]==32 and q["backend"]=="TPU"
print(json.dumps(q))
''',directory=stage["directory"],entry=entry,actor_hash=m.read(m.w/"compiled-release/release.json")["changed"]["game-v0.114.0/python/sts2rl/tpu_actor.py"],model_hash=m.read(m.w/"compiled-release/release.json")["changed"]["game-v0.114.0/python/sts2rl/model.py"])
 q=json.loads(m.remote(m.name,program,timeout=270))
 assert len(q["rows"])==14 and not q["aten_fallbacks"] and max(r[k] for r in q["rows"] for k in ("probability","value","phi"))<2e-4
 m.record("compiled-final-parity",q)
def actual():
 return m.call('''
c=json.loads((w/"collector-start.json").read_text());pid=c["pid"];p=Path("/proc")/str(pid)/"cmdline";args=[os.fsdecode(a) for a in p.read_bytes().split(bytes(1)) if a] if p.is_file() else []
with (w/"collect.log").open("rb") as f:
 f.seek(c["log_offset"]);log=f.read(450000).decode(errors="replace").splitlines()
print(json.dumps(dict(pid=pid,boot=expected_boot,shape=json.loads((w/"shape.json").read_text()),release=c["release"],
 entry=next((a for a in args if a.endswith("/remote_actors.py")),None),compression=int(args[args.index("--trajectory-compression-level")+1]) if "--trajectory-compression-level" in args else 1,
 compiled_buckets=sorted(set(l for l in log if l.startswith("Compiled TPU policy for "))),fallbacks=sorted(set(l for l in log if l.startswith("Using lazy TPU policy for "))),time=time.time())))
''')
def restore(old):
 now=actual()
 if now["entry"]:
  if now["release"]==old["release"]:return
  assert now["release"]==stage["bundle"]
  s.ops.wait_empty(now["pid"],now["entry"])
 n=m.native(2**31,node=m.leader);plan=dict(old["shape"],baseline_version=n["version"],time=time.time())
 proc=ops.activate(plan,old["package"]);m.record("compiled-restored",ops.live_proof(proc["pid"],plan["baseline_version"],780))
def prepare():
 outcome=m.read(m.w/"pipeline-selection.json");inc=actual();assert inc["release"]==outcome["sha"] and inc["entry"] and inc["shape"]["envs"]==240
 live=s.ops.adm.actual();assert live["ppid"]==inc["pid"] and live["native_engines"]>=200 and not live["restarts"] and live["connected"]
 active=m.read(m.w/"active-collector.json");assert inc["release"]==active["release_field"]
 inc.update(package=active["package"],reference="two-core-pipeline240.json" if outcome["selected"] else "two-core-gce240.json")
 m.record("compiled-incumbent",inc)
def main():
 lock=(m.w/"compiled-field.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 while not (m.w/"pipeline-selection.json").exists() or not (m.w/"compiled-package-tests.log").exists() or not (m.w/"compiled-local-validated.json").exists():time.sleep(8)
 if (m.w/"compiled-selection.json").exists() or (m.w/"compiled-restored.json").exists():return
 if m.read(m.root/"python/runs/forestcraft_colab/archetypes_state.json")["mastered"]:return
 # This comparison uses the original management relay before changing external routes.
 assert m.read(s.override)["guest_port"]==47327 and m.read(s.override)["route"]=="origin"
 if not (m.w/"compiled-incumbent.json").exists():prepare()
 old=m.read(m.w/"compiled-incumbent.json")
 try:
  if not (m.w/"compiled-drained.json").exists():m.record("compiled-drained",s.ops.wait_empty(old["pid"],old["entry"]))
  if not (m.w/"compiled-final-parity.json").exists():physical()
  if not (m.w/"compiled-plan.json").exists():
   n=m.native(2**31,node=m.leader);assert n["pid"]==m.current_learner()["pid"]
   plan=dict(old["shape"],release_field=stage["bundle"],time=time.time(),baseline_version=n["version"],trajectory_compression_level=old["compression"],reference=old["reference"])
   m.record("compiled-plan",plan)
  plan=m.read(m.w/"compiled-plan.json")
  if not (m.w/"compiled-collector.json").exists():m.record("compiled-collector",ops.activate(plan,"compiled-release"))
  if not (m.w/"compiled-first-ppo.json").exists():m.record("compiled-first-ppo",ops.live_proof(m.read(m.w/"compiled-collector.json")["pid"],plan["baseline_version"],830))
  new=m.read(m.w/"compiled-first-ppo.json");q=actual();assert q["compiled_buckets"] and q["pid"]==new["ppid"] and q["release"]==stage["bundle"]
  m.record("compiled-live-buckets",q)
  if not (m.report/"two-core-compiled240.json").is_file():
   subprocess.run([TRAINING_PYTHON,"-u",str(m.w/"measure.py"),label],cwd=m.w,timeout=1450,check=True)
  report=m.read(m.report/"two-core-compiled240.json");base=m.read(m.report/old["reference"]);host=s.probe.capture("wide240-compiled",report["label"],new["ppid"])
  assert report["wall_seconds"]>=600 and min(host["native_counts"])>=200 and 240 in host["native_counts"] and host["restarts"]==[0]
  s.fresh.audit("two-core-compiled240.json","wide240-compiled")
  keep=report["valid_sps"]>base["valid_sps"] and report["tpu_sps"]>base["tpu_sps"]
  if keep:
   active=m.read(m.w/"active-collector.json");active.update(package="compiled-release",release_field=stage["bundle"],first_ppo=new["first_ppo"]["version"],verified_effective_ppo=report["tpu_sps"],selection_time=time.time());m.record("active-collector",active)
   own=m.read(m.c/"campaign-ownership.json");e=own["colab"][m.name];assert e["release"] in (old["release"],stage["bundle"]);e["release"]=stage["bundle"];m.save(m.c/"campaign-ownership.json",own)
  else:restore(old)
  m.record("compiled-selection",dict(selected=keep,baseline=base["valid_sps"],candidate=report["valid_sps"],baseline_tpu=base["tpu_sps"],
      candidate_tpu=report["tpu_sps"],sha=stage["bundle"] if keep else old["release"],time=time.time()))
 except BaseException:
  if not (m.w/"compiled-restored.json").is_file():restore(old)
  raise
if __name__=="__main__":main()
