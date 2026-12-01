"""Report the staged native engine selected by the serving process on both credit workers."""
import hashlib
import json
import os
import sys
from pathlib import Path

d=Path(__file__).resolve().parent;c=d.parents[1]
sys.path.insert(0,str(c/"ritsu-06161"))
from stage import remote,root,save
out=root/"python/runs/forestcraft_colab/performance_5000/native-identity"
needle="print(json.dumps(dict(observed_at=time.time(),"
extra='''# The native executable can be upgraded independently of the Python collector.
sampled=None
for engine in children:
    try:
        if engine.name()!="dotnet":continue
        actual=next((Path(v) for v in engine.cmdline() if v.endswith("/Sts2Headless.dll")),None)
        if actual is None or not actual.is_relative_to(base):continue
        game=Path(engine.environ()["STS2_GAME_DIR"])
        ritsu=game/"mods/STS2-RitsuLib/compat/0.114.0/STS2-RitsuLib.Runtime.dll"
        mem=Path("/proc")/str(engine.pid)/"maps"
        maps=mem.read_text().splitlines()
        def loaded(file):
            return file.is_file() and any(l.endswith(" "+str(file)) and l.split()[4]==str(file.stat().st_ino) for l in maps)
        stage=next((p.parent for p in actual.parents if p.name=="release"),None)
        manifest=last_json(stage/"staged.json") if stage else {}
        sampled=dict(pid=engine.pid,engine_dll=str(actual),game_dir=str(game),ritsu=str(ritsu),
                     native_mapped=loaded(actual),ritsu_mapped=loaded(ritsu),bundle=manifest.get("bundle"))
        if sampled["native_mapped"] and sampled["bundle"]:revision=sampled["bundle"]
        break
    except (OSError,KeyError,psutil.Error):continue
'''
for node in ("gce","aws"):
    path=c/(node+"-credit")/"health.py"
    old=remote(node,"from pathlib import Path;import sys;sys.stdout.buffer.write(Path('/content/sv_rl/health.py').read_bytes())",timeout=32)
    if extra.encode() in old:s=old
    else:
        assert old.count(needle.encode())==1
        s=old.decode().replace(needle,extra+needle+"sampled_native=sampled,").encode()
    a=hashlib.sha256(old).hexdigest();b=hashlib.sha256(s).hexdigest()
    script='''import hashlib,json,os,subprocess,sys
from pathlib import Path
base=Path("/content/sv_rl");p=base/"health.py";tmp=base/"health-native-verified.py"
def sha(v):return hashlib.sha256(v).hexdigest()
assert sha(p.read_bytes()) in (previous,updated)
data=sys.stdin.buffer.read();assert sha(data)==updated
tmp.write_bytes(data);tmp.chmod(p.stat().st_mode&0o777)
proc=subprocess.run([str(base/".venv/bin/python"),str(tmp)],check=True,capture_output=True,timeout=15)
v=json.loads(proc.stdout);r=v["sampled_native"]
assert v["live"] and r["native_mapped"] and r["ritsu_mapped"] and r["bundle"]==v["revision"]==bundle
assert v["actual_shape"]["live_engines"]>=1 and len(v["status"])>0
os.replace(tmp,p)
print(json.dumps(dict(node=node,health_sha256=updated,prior_source=previous,native=r,collector_pid=v["pid"],actual_shape=v["actual_shape"])))
'''
    bundle=json.loads((out/"manifest.json").read_text())["bundle"]
    rec=json.loads(remote(node,f"previous={a!r}\nupdated={b!r}\nbundle={bundle!r}\nnode={node!r}\n"+script,s,timeout=60))
    path.write_bytes(s);save(out/("health-"+node+".json"),rec)
    print(node,rec["collector_pid"],rec["native"]["bundle"][:12],flush=True)
