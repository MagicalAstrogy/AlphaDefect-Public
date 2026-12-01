"""Republish each active Colab role with its own unchanged Python policy and the verified reward fix."""
import copy,gzip,hashlib,io,json,os,shutil,tarfile,tempfile,time
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

w=Path(__file__).resolve().parent;t=w.parent;u=t/"tpu-v6e1";g=t/"g4-consolidation"
root=PROJECT_ROOT;out=root/"python/runs/forestcraft_colab/performance_5000/lycoris-rewards"
prefix="game-v0.114.0/";native="engine/Sts2Headless/bin/Release/net9.0/"
def read(p):return json.loads(p.read_text())
def save(p,v):
 p.parent.mkdir(exist_ok=True,parents=True);q=p.with_suffix(".pending");q.write_text(json.dumps(v,ensure_ascii=False,indent=2)+"\n");q.replace(p)
def sha(p):
 with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def index(directory):
 return {str(f.relative_to(directory)):sha(f) for f in directory.rglob("*") if f.suffix in (".cs",".csproj") and not {"bin","obj"}.intersection(f.relative_to(directory).parts)}
def make(role):
 if (w/(role+"-release.json")).is_file():return read(w/(role+"-release.json"))
 gp=read(g/"memory-runtime.json");old=Path(gp["directory"]) if role=="g4" else u/read(u/"active-collector.json")["package"]
 parent=read(old/("manifest.json" if role=="g4" else "release.json"))["bundle"]
 archive="forestcraft-g4.tar.gz" if role=="g4" else "tpu-collector.tar.gz";assert sha(old/archive)==parent
 src=old/"extracted" if role=="g4" else old/"verified"/parent[:12]
 original=read(old/"file-hashes.json");target=original.copy();overlay={}
 assert original[prefix+native+"Sts2Headless.dll"][0]==read(w/"source-original.json")["native"]
 for x in ("Sts2Headless.dll","Sts2Headless.pdb"):overlay[prefix+native+x]=(w/"published"/x).read_bytes()
 test=prefix+"python/tests/test_forestcraft.py";needle='def test_final_boss_rewards_and_ending_after_moelle(engine):'
 cases=(src/test).read_text();assert cases.count(needle)==1 and 'def test_lycoris_victory_' not in cases
 overlay[test]=cases.replace(needle,(w/"test-snippet.py").read_text()+needle).encode()
 fixture=prefix+"python/tests/fixtures/forestcraft_lycoris_boss.json";overlay[fixture]=(w/"forestcraft_lycoris_boss.json").read_bytes()
 assert fixture not in original
 for path,data in overlay.items():
  h=hashlib.sha256(data).hexdigest();assert original.get(path,[None])[0]!=h;target[path]=[h,original.get(path,[None,0o644])[1]]
 with tempfile.TemporaryDirectory(dir=w,prefix=role+"-build-") as temporary:
  folder=Path(temporary)/"package";folder.mkdir();arc=folder/archive
  with arc.open("wb") as raw,gzip.GzipFile(filename="",mode="wb",fileobj=raw,compresslevel=3,mtime=0) as gz,tarfile.open(fileobj=gz,mode="w|") as dst,tarfile.open(old/archive,"r|gz") as inp:
   for ent in inp:
    if ent.name in overlay:
     item=copy.copy(ent);data=overlay[ent.name];item.size=len(data);dst.addfile(item,io.BytesIO(data))
    else:dst.addfile(ent,inp.extractfile(ent) if ent.isfile() else None)
   for name in sorted(set(overlay)-set(original)):
    ent=tarfile.TarInfo(name);ent.mode=target[name][1];ent.size=len(overlay[name]);dst.addfile(ent,io.BytesIO(overlay[name]))
  digest=sha(arc);image=folder/"extracted" if role=="g4" else folder/"verified"/digest[:12];image.mkdir(parents=True)
  with tarfile.open(arc) as tf:
   tf.extractall(image,filter="data");actual={ent.name:[sha(image/ent.name),ent.mode&0o777] for ent in tf if ent.isfile()}
  assert actual==target
  save(folder/"file-hashes.json",target);files={n:target[n][0] for n in overlay}
  nh=target[prefix+native+"Sts2Headless.dll"][0];assert nh==read(w/"case-result.json")["candidate"]
  if role=="g4":
   sources=index(w/"source/engine/Sts2Headless");previous=read(old/"source-hashes.json")
   assert sources==index(root/"engine/Sts2Headless") and set(previous)==set(sources) and [n for n in sources if previous[n]!=sources[n]]==["Engine/RunSession.cs"]
   spec=dict(bundle=digest,base=parent,previous_primary=parent,files=files,total_files=len(target),unchanged=len(target)-len(files),runtime_version="0.6.16.1")
   save(folder/"source-hashes.json",sources);save(folder/"manifest.json",spec);dest=t/("native-"+digest[:12])
  else:
   spec=dict(bundle=digest,parent=parent,size=arc.stat().st_size,files=len(target),changed=files,native=nh)
   save(folder/"release.json",spec);dest=u/"lycoris-compiled-release"
  if dest.exists():assert sha(dest/archive)==digest
  else:folder.rename(dest)
  result=dict(role=role,package=dest.name,directory=str(dest),runtime_stage="throughput5000/"+dest.name if role=="g4" else "standby-"+digest[:12],
     bundle=digest,parent=parent,native=nh,files=len(target),changed=files,source_archive=archive,at=time.time())
  save(w/(role+"-release.json"),result);save(out/(role+"-release.json"),result);print(role,digest,len(target),flush=True);return result
if __name__=="__main__":
 for name in ("g4","tpu"):make(name)
