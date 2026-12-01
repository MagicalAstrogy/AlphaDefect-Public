"""Compare earlier single policies on the same 240 unused game seeds during the capacity wait."""
import fcntl
import gzip
import json
import os
from pathlib import Path
import shutil
import sys
import time
import standby_exam as original
from prepare import here,t,old,run,record,read,save,sha
m=original.m

def package(version):
    import torch
    base=read(here/"standby-eval-design.json");d=here/f"v{version}";d.mkdir(exist_ok=True)
    if version==25130:
        src=t/"pair-practice/checkpoints/after.pt";expected=read(src.with_suffix(".json"))["sha"]
    else:
        src=run/"best"/f"v{version}.pt";expected=read(here/"best-history.json")["files"][src.name]
    assert sha(src)==expected
    weights=d/"ema.pt"
    if not weights.exists():
        ck=torch.load(src,mmap=True,map_location="cpu",weights_only=False)
        state={k:ck["ema"].get(k,v).to(v.dtype) for k,v in ck["state"].items()} if version==25130 else ck
        assert len(state)==163 and all(torch.is_tensor(x) for x in state.values())
        tmp=weights.with_suffix(".next");torch.save(dict(version=version,checkpoint=expected,state=state),tmp);tmp.replace(weights)
    z=d/"ema.gz"
    if not z.exists():
        tmp=z.with_suffix(".pending")
        with weights.open("rb") as src,tmp.open("wb") as dst,gzip.GzipFile(fileobj=dst,filename="",mode="wb",compresslevel=1,mtime=0) as f:
            shutil.copyfileobj(src,f,4<<20)
        tmp.replace(z)
    info=dict(base,version=version,checkpoint=expected,weights=sha(weights),compressed_sha=sha(z),
           runtime_stage="/content/sv_rl/tpu-v6e1/"+base["runtime_stage"],
           purpose="Paired comparison with the last portable single-model EMA using identical A10 seeds and the same physical TPU and native engine.")
    save(d/"design.json",info)
    return d,info

def launch(version):
    d,info=package(version)
    for name,file in ((f"v{version}-eval-ema.gz",d/"ema.gz"),(f"v{version}-eval-design.json",d/"design.json")):
        if (here/"stop-standby-eval").exists():return
        m.transfer(name,file)
    with (here/"tpu-use.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (here/"stop-standby-eval").exists():return
        s=m.call('''
import importlib.util,psutil
assert info["tpu_boot"]==expected_boot and info["version"]==version
prefix="standby-assessment-v"+str(version);d=w/prefix;d.mkdir(exist_ok=True)
listen=w/"live-assessment.json"
if listen.exists():
 previous=json.loads(listen.read_text())
 if psutil.pid_exists(previous["pid"]) and psutil.Process(previous["pid"]).status()!="zombie" and previous["entry"] in psutil.Process(previous["pid"]).cmdline():
  assert previous["version"]==version;print(json.dumps(previous));sys.exit()
assert not any(p.name()=="dotnet" and any("Sts2Headless" in x for x in p.cmdline()) for p in psutil.process_iter() if p.is_running() and p.status()!="zombie")
for src,name,expected in ((w/("v"+str(version)+"-eval-ema.gz"),"standby-eval-ema.gz",info["compressed_sha"]),
   (w/("v"+str(version)+"-eval-design.json"),"standby-eval-design.json",design_sha),(w/"standby_eval_guest.py","standby_eval_guest.py",script)):
 assert sha(src)==expected
 if not (d/name).exists():os.link(src,d/name)
 assert sha(d/name)==expected
mod=importlib.util.spec_from_file_location("host",w/"tpu_host.py");host=importlib.util.module_from_spec(mod);mod.loader.exec_module(host)
host.rt=Path(info["runtime_stage"]);host.game=host.rt/"game-v0.114.0";env=host.env_base()
env["STS2_DLL"]=str(host.game/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll");assert sha(Path(env["STS2_DLL"]))==info["native"]
entry=d/"standby_eval_guest.py"
with (d/"exam.log").open("ab") as sink:
 p=subprocess.Popen([str(w/"xla-env312/bin/python"),"-I","-u",str(entry)],cwd=d,env=env,stdin=subprocess.DEVNULL,stdout=sink,stderr=sink,start_new_session=True)
data=dict(version=version,pid=p.pid,entry=str(entry),birth=psutil.Process(p.pid).create_time(),boot=expected_boot,at=time.time())
listen.write_text(json.dumps(data));print(json.dumps(data))
''',version=version,info=info,design_sha=sha(d/"design.json"),script=sha(here/"standby_eval_guest.py"))
        record("standby-active",s);record("earlier-start-"+str(version),s)

def harvest(version):
    d=here/f"v{version}";baseline=read(here/"standby-eval-runs.json");assert len(baseline)==240
    by_seed={r["seed"]:r for r in baseline}
    q=m.call('''
d=w/("standby-assessment-v"+str(version));p=d/"standby-eval-results.jsonl";live=d/"standby-eval-live.json";end=d/"standby-eval-end.json"
rows=[json.loads(l) for l in p.open("rb") if l.endswith(bytes([10]))] if p.is_file() else []
print(json.dumps(dict(rows=rows,live=json.loads(live.read_text()) if live.exists() else None,end=json.loads(end.read_text()) if end.exists() else None)))
''',version=version)
    rows=q.pop("rows");assert len(rows)==len({r["seed"] for r in rows}) and all(r["seed"] in by_seed for r in rows)
    file=d/"runs.json";save(file,rows)
    record("earlier-ema-"+str(version),dict(q,n=len(rows),expected=len(baseline),complete=len(rows)==240,version=version,
         earlier_wins=sum(r["win"] for r in rows),earlier_stuck=sum(r["stuck"] for r in rows),
         current_wins_on_matched=sum(by_seed[r["seed"]]["win"] for r in rows),current_gained=sum(by_seed[r["seed"]]["win"] and not r["win"] for r in rows),
         current_lost=sum(r["win"] and not by_seed[r["seed"]]["win"] for r in rows),records=sha(file),at=time.time()))
    return len(rows)==240 or q["end"] is not None

def main():
    while not read(here/"standby-eval-field.json")["full"]:
        if (here/"stop-standby-eval").exists():return
        time.sleep(8)
    for version in (25130,24444):
        if (here/"stop-standby-eval").exists():return
        if not (here/("earlier-start-"+str(version)+".json")).exists():launch(version)
        while not (here/"stop-standby-eval").exists():
            if harvest(version):break
            time.sleep(25)
if __name__=="__main__":main()
