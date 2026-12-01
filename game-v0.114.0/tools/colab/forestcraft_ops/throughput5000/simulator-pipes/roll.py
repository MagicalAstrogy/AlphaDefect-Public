"""Physically verify and deploy asynchronous simulator resets on the existing TPU actor."""
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

from package import p,q,t,u,en,te,build,out,read,save,record,sha
sys.path.insert(0,str(q))
import tpu_roll
from role_stage import m,overlay


def selected_cases():
    cases=read(t/"forest-training-mix/late-acts.json")
    return [next(r["state"] for r in cases if r["act"]==act) for act in (1,2)]


def pair_check(before,after,role):
    assert len(before)==len(after)==2
    for a,b in zip(before,after):
        assert a["act"]==b["act"] and a["bytes"]==b["bytes"] and a["bytes"]>65536
        assert a["frames"]==b["frames"] and len(a["frames"])==7 and a["pool_restored"] and b["pool_restored"]
    old=statistics.median(v["send_seconds"] for v in before)
    new=statistics.median(v["send_seconds"] for v in after)
    assert new<old*.65,(role,old,new)
    doc=dict(original=before,candidate=after,median_before_s=old,median_after_s=new,role=role,time=time.time())
    record(role+"-overlap",doc)
    print(role,"native cold reset writes",round(old,3),round(new,3),flush=True)


def local():
    release=build()
    old=read(q/"tpu-release.json")
    data=json.dumps(selected_cases()).encode()
    observed=[]
    for spec in (old,release):
        image=Path(spec["directory"])/"verified"/spec["bundle"][:12]
        r=subprocess.run([sys.executable,"-I",str(p/"real_reset.py"),str(image)],input=data,capture_output=True,timeout=140,
                         env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1"))
        if r.returncode:raise RuntimeError(r.stderr.decode(errors="replace")[-900:])
        observed.append(json.loads(next(v.partition(b" ")[2] for v in r.stdout.splitlines() if v.startswith(b"FORESTCRAFT_RESET "))))
    pair_check(*observed,"local")


def staged():
    rel=build();parent=read(q/"tpu-release.json");folder=Path(rel["directory"])
    stage=p/"tpu-staged.json";case="game-v0.114.0/python/tests/fixtures/forestcraft_glade_boss_pair.json"
    tree=folder/"verified"/rel["bundle"][:12]
    if not stage.is_file():
        files={n:(tree/n).read_bytes() for n in [*rel["changed"],case]}
        files.update({"native_probe.py":(q/"native_probe.py").read_bytes(),"file-hashes.json":(folder/"file-hashes.json").read_bytes(),
                      "manifest.json":(folder/"release.json").read_bytes()})
        plan=dict(role="tpu",boot=read(u/"host.json")["boot"],parent=rel["parent"],bundle=rel["bundle"],stage=rel["runtime_stage"],
                  native=rel["native"],old_native=parent["native"],ritsu=read(q/"tpu-preflight.json")["probe"]["ritsu"],file_count=rel["files"],
                  changes=rel["changed"],payload={n:hashlib.sha256(b).hexdigest() for n,b in files.items()})
        result=json.loads(m.remote(m.name,m.code((q/"stage_guest.py").read_text(),plan=plan),overlay(files),timeout=165))
        assert result["bundle"]==rel["bundle"] and result["native"]==rel["native"] and result["probe"]["actions"]==103
        record("tpu-staged",result)
    info=read(stage)
    if not (p/"tpu-overlap.json").is_file():
        body="""
with tempfile.TemporaryDirectory(dir=w) as folder:
 script=Path(folder)/'real_reset.py';script.write_text(program)
 results=[]
 for image in paths:
  proc=subprocess.run([str(w/'xla-env312/bin/python'),'-I',str(script),image],input=json.dumps(cases).encode(),capture_output=True,timeout=135,
                      env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
  if proc.returncode:raise RuntimeError(proc.stderr.decode(errors='replace')[-700:])
  results.append(json.loads(next(x.partition(b' ')[2] for x in proc.stdout.splitlines() if x.startswith(b'FORESTCRAFT_RESET '))))
print(json.dumps(results))
"""
        # Keep the local probe fixtures off the SSH command line and out of the actor's snapshot pools.
        code=m.code("import tempfile\nplans=json.loads(sys.stdin.buffer.read());cases=plans['cases'];program=plans['probe']\n"+body,
                    paths=[info["previous_directory"],info["remote_directory"]])
        result=json.loads(m.remote(m.name,code,json.dumps(dict(cases=selected_cases(),probe=(p/"real_reset.py").read_text())).encode(),timeout=285))
        pair_check(*result,"tpu")
    return info


def main():
    rel=build()
    for name in ("public","packaged"):
        result=read(p/(name+"-suite.json"))
        assert result["bundle"]==rel["bundle"] and result["source"]==rel["changed"][en]
    if not (p/"local-overlap.json").exists():local()
    while not (q/"after-exam-design.json").is_file():
        if read(m.root/"python/runs/forestcraft_colab/archetypes_state.json")["mastered"]:return
        time.sleep(5)
    assert read(q/"after-exam-design.json")["version"]>=read(q/"active-field.json")["cut"]+600
    if read(m.root/"python/runs/forestcraft_colab/archetypes_state.json")["mastered"]:return
    tpu_roll.manage(p,dict(rel,config_member="forestcraft-lesson-config.json"),staged,record)


if __name__=="__main__":
    if sys.argv[1:]==["local"]:local()
    else:main()
