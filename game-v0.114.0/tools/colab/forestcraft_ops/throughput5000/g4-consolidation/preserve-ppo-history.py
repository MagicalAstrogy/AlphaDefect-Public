"""Preserve the retiring learner's committed provenance, including the earlier Windows collector records."""
import gzip,hashlib,importlib,io,json,os,tarfile
from pathlib import Path
from controller import c,d,out,read,remote,root,save
move=importlib.import_module("handoff-control")
cut=read(out/"source-held.json")["version"]
code=move.old_program('''
import tarfile
assert load(w/"held.json")["version"]==cut and load(w/"target-permit.json")["source_stopped"]
with tarfile.open(fileobj=sys.stdout.buffer,mode="w|gz",compresslevel=2) as tf:
 for p in sorted((b/"throughput5000").glob("*/ppo-ranks.jsonl")):tf.add(p,arcname=p.parent.name+"/ppo-ranks.jsonl",recursive=False)
''',cut=cut)
blob=remote("sv-elf",code,timeout=65)
folder=d/"history";f=folder/f"incumbent-ppo-through-v{cut}.tar.gz";f.write_bytes(blob)
official={};versions={};files={}
with (root/"python/runs/forestcraft_colab/log.jsonl").open("rb") as log:
 for l in log:
  if not l.endswith(b"\n"):continue
  r=json.loads(l)
  if r["version"]<=cut:official[r["version"]]=[r[k] for k in ("total_steps","remote_used","epochs","nan_skipped")]
with tarfile.open(fileobj=io.BytesIO(blob)) as tf:
 for m in tf:
  fbytes=tf.extractfile(m).read();files[m.name]=dict(bytes=len(fbytes),sha=hashlib.sha256(fbytes).hexdigest())
  for raw in fbytes.splitlines():
   a=json.loads(raw);v=a["version"]
   if v<1535 or v not in official or v-1 not in official:continue
   ranks=a["ranks"];wanted={k:o for k,o in ranks.items() if 800<=int(k)<900}
   if not wanted:continue
   full=sum(o["used"] for o in ranks.values());rem=sum(o["used"] for k,o in ranks.items() if int(k)>=100)
   if (a["total_steps"],rem,a["epochs"],a["nan_skipped"])!=tuple(official[v]):continue
   assert full==a["rows"]==official[v][0]-official[v-1][0]
   entry=dict(a,ranks=wanted,all_used=full,remote_used=rem)
   if v in versions:assert versions[v]==entry
   versions[v]=entry
assert any("800" in v["ranks"] and "801" in v["ranks"] for v in versions.values())
watch=c/"windows-4090";filename=watch/"previous-canonical-audits.jsonl.gz";temp=filename.with_suffix(".tmp")
with gzip.open(temp,"wt",encoding="utf-8") as wf:
 for v in sorted(versions):wf.write(json.dumps(versions[v])+"\n")
os.replace(temp,filename)
sums={k:sum(v["ranks"].get(k,{}).get("used",0) for v in versions.values() if v["epochs"]>0 and v["nan_skipped"]==0) for k in ("800","801","802")}
save(out/"ppo-history-preserved.json",dict(boot=move.intent["source_boot"],boundary=cut,archive=str(f),archive_sha=hashlib.sha256(blob).hexdigest(),
 files=files,windows_versions=len(versions),windows_rows=sums))
print("Saved incumbent per-update provenance",cut,sums)
