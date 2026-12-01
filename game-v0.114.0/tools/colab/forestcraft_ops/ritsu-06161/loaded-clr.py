"""Read the running CLR's loader rundown from each already-identified training and evaluation engine."""
import concurrent.futures
import hashlib
import io
import json
import tarfile
from pathlib import Path

from stage import d, nodes, remote, reports, save

folder = d / "rundown/bin/Release/net9.0"
paths = [*folder.glob("*.dll"), folder/"Rundown.runtimeconfig.json", folder/"Rundown.deps.json"]
hashes = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
blob = io.BytesIO()
with tarfile.open(fileobj=blob, mode="w:gz") as tf:
    for p in paths:
        tf.add(p, arcname=p.name, recursive=False)
data = blob.getvalue()

def inspect(node):
    if node=="sv-elf":
        evidence=json.loads((reports/"runtime-eval.json").read_text())[node]
    else:
        evidence=json.loads((reports/(node+"-modules.json")).read_text())
    desired={str(i["pid"]):i["role"] for i in sorted(evidence["engines"],key=lambda e:e["role"]!="evaluator")}
    src=r"""
import hashlib,io,json,os,subprocess,sys,tarfile,time
from pathlib import Path
b=Path('/content/sv_rl');w=b/'ritsu-06161';out=w/'rundown';out.mkdir(exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as tf:
    assert set(tf.getnames())==set(hashes)
    for n,h in hashes.items():
        chunk=tf.extractfile(n).read();assert hashlib.sha256(chunk).hexdigest()==h
        t=out/(n+'.new');t.write_bytes(chunk);t.replace(out/n)
game=w/'release/game-v0.114.0/game/v0.114.0'
runtime=game/'mods/STS2-RitsuLib/compat/0.114.0/STS2-RitsuLib.Runtime.dll'
records=[]
for pid,role in desired.items():
    proc=Path('/proc')/pid
    assert os.fsencode('STS2_GAME_DIR='+str(game)) in (proc/'environ').read_bytes().split(bytes(1))
    assert any(l.endswith(' '+str(runtime)) and l.split()[4]==str(runtime.stat().st_ino) for l in (proc/'maps').read_text().splitlines())
    rec=json.loads(subprocess.check_output([str(b/'dotnet/dotnet'),str(out/'Rundown.dll'),pid],text=True,timeout=20))
    assert rec['pid']==int(pid) and rec['identities']==['STS2-RitsuLib.Runtime, Version=0.6.16.1, Culture=neutral, PublicKeyToken=null']
    rec.update(role=role,game_dir=str(game),observed_at=time.time());records.append(rec)
print(json.dumps(records))
"""
    result=json.loads(remote(node,f"hashes={hashes!r}\ndesired={desired!r}\n"+src,data,timeout=140,nice=True))
    print(node,len(result),"live CLR loader results",flush=True)
    return node,result

if __name__=="__main__":
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        records=dict(pool.map(inspect,nodes))
    assert sum(map(len,records.values()))==130
    save(reports/"loaded-clr.json",records)
