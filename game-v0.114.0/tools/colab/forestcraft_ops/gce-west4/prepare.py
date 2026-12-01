"""Rebuild the existing real GCE sampler with the verified native runtime and its exact active Python sources."""
import io,tarfile
from common import *
process=read(w/"source-process.json");g=read(t/"lycoris-rewards/g4-release.json")
source=Path(g["directory"]);prefix="game-v0.114.0/"
index=read(source/"file-hashes.json")
before=source/g["source_archive"]
assert sha(before)==g["bundle"] and process["env"]["STS2_DLL"].endswith(g["native"][:12]+"/engine/Sts2Headless.dll")
assert process["config_sha"]==sha(old/"train-config.json")
differences=[n for n,h in process["sources"].items() if (index.get(prefix+n) or [""])[0]!=h]
checked={
 "game":{k.removeprefix(prefix+"game/v0.114.0/"):v[0] for k,v in index.items() if k.startswith(prefix+"game/v0.114.0/")},
 "dotnet":{k.removeprefix("dotnet/"):v[0] for k,v in index.items() if k.startswith("dotnet/")},
 "engine":{"Sts2Headless.dll":g["native"]},
 "catalog":{n:index[prefix+"engine/catalog/"+n][0] for n in ("vocab.txt","no_downside_relics.txt")}}
body="""
import hashlib,io,json,sys,tarfile
from pathlib import Path
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==process['boot']
env=process['env'];folders=dict(game=Path(env['STS2_GAME_DIR']),dotnet=Path(env['STS2_DOTNET']).parent,engine=Path(env['STS2_DLL']).parent,catalog=Path(env['STS2_VOCAB']).parent)
for family,entries in checked.items():
 for n,h in entries.items():
  with (folders[family]/n).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h,n
entry=next(Path(p) for p in process['argv'] if p.endswith('/remote_actors.py'));root=entry.parents[2]
buffer=io.BytesIO()
with tarfile.open(fileobj=buffer,mode='w:gz',compresslevel=2) as tf:
 for name in diff:
  f=root/name;data=f.read_bytes();assert hashlib.sha256(data).hexdigest()==process['sources'][name]
  item=tarfile.TarInfo(name);item.size=len(data);tf.addfile(item,io.BytesIO(data))
sys.stdout.buffer.write(buffer.getvalue())
"""
envelope="\n".join(k+"="+repr(v) for k,v in dict(process=process,checked=checked,diff=differences).items())+"\n"
raw=ssh(old/"gce.conf",envelope+body,timeout=130)
with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
    assert sorted(tf.getnames())==sorted(differences);updated={prefix+n:tf.extractfile(n).read() for n in differences}
newindex=dict(index);seen=set()
archive=w/"runtime.tar.gz"
with tarfile.open(before,"r:gz") as src,tarfile.open(archive.with_suffix(".part"),"w:gz",compresslevel=3) as dest:
    for item in src:
        if item.isdir():dest.addfile(item);continue
        assert item.isfile() and item.name in index
        if item.name in updated:
            v=updated[item.name];item.size=len(v);dest.addfile(item,io.BytesIO(v));newindex[item.name]=[hashlib.sha256(v).hexdigest(),index[item.name][1]];seen.add(item.name)
        else:dest.addfile(item,src.extractfile(item))
assert seen==set(updated)
archive.with_suffix(".part").replace(archive)
with tarfile.open(archive) as tf:
    verified={i.name:[hashlib.file_digest(tf.extractfile(i),"sha256").hexdigest(),i.mode&0o777] for i in tf if i.isfile()}
assert verified==newindex
assert all(verified[prefix+n][0]==h for n,h in process["sources"].items())
save(w/"file-hashes.json",newindex)
record("release",dict(bundle=sha(archive),parent=g["bundle"],native=g["native"],files=len(verified),sampler_files=len(process["sources"]),
                    identical_game_files=len(checked["game"]),dotnet_files=len(checked["dotnet"]),exact_python_overlays=sorted(differences),
                    config_sha=process["config_sha"],python=process["python"],ritsu=checked["game"]["mods/STS2-RitsuLib/compat/0.114.0/STS2-RitsuLib.Runtime.dll"],
                    at=time.time()))
print("Verified GCE role bundle",sha(archive),len(verified),flush=True)
