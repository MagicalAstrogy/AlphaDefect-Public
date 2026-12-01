"""Build and verify the TPU data-collection revision against its serving parent."""
import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

p=Path(__file__).resolve().parent
t=p.parent;q=t/"glade-lesson";u=t/"tpu-v6e1";sys.path.insert(0,str(q))
from build_roles import read,save,sha,root,run
out=run/"performance_5000/simulator-pipes";out.mkdir(exist_ok=True)
en="game-v0.114.0/python/sts2env/env.py";te="game-v0.114.0/python/tests/test_forestcraft.py"


def record(name,doc):
    save(p/(name+".json"),doc);save(out/(name+".json"),doc)


def build():
    parent=read(q/"tpu-release.json")
    if (p/"release.json").exists():
        result=read(p/"release.json")
        assert result["parent"]==parent["bundle"]
        return result
    original=Path(parent["directory"])
    archive=original/parent["source_archive"];assert sha(archive)==parent["bundle"]
    image=original/"verified"/parent["bundle"][:12]
    index=read(original/"file-hashes.json")
    patched=(root/"python/sts2env/env.py").read_bytes()
    begin='@pytest.mark.skipif(os.name != "posix", reason="requires POSIX simulator pipes and signals")'
    end="def test_padded_actor_preserves_legal_actions_values_and_shaping("
    public=(root/"python/tests/test_forestcraft.py").read_text()
    before=(image/te).read_text()
    assert begin not in before and before.count(end)==public.count(begin)==public.count(end)==1
    newtest=before.replace(end,public[public.index(begin):public.index(end)]+end,1).encode()
    updates={en:patched,te:newtest}
    hashes={k:hashlib.sha256(v).hexdigest() for k,v in updates.items()}
    assert all(sha(image/k)==index[k][0]!=hashes[k] for k in updates)
    baseline=read(original/"release.json");target=u/"pipe-compiled-release"
    with tempfile.TemporaryDirectory(dir=p) as tmp:
        folder=Path(tmp)/"stage";folder.mkdir();new=folder/parent["source_archive"]
        with new.open("wb") as raw,gzip.GzipFile(fileobj=raw,mode="wb",filename="",mtime=0,compresslevel=3) as gf,tarfile.open(fileobj=gf,mode="w") as tf,tarfile.open(archive) as src:
            for member in src:
                if member.isdir():tf.addfile(member);continue
                assert member.isfile()
                if member.name in updates:
                    data=updates[member.name];member.size=len(data);tf.addfile(member,io.BytesIO(data))
                else:tf.addfile(member,src.extractfile(member))
        digest=sha(new)
        expected={n:[hashes.get(n,v[0]),v[1]] for n,v in index.items()}
        with tarfile.open(new) as tf:
            actual={m.name:[hashlib.file_digest(tf.extractfile(m),"sha256").hexdigest(),m.mode&0o777] for m in tf if m.isfile()}
        assert expected==actual and len(actual)==parent["files"]
        dest=folder/"verified"/digest[:12];dest.mkdir(parents=True)
        with tarfile.open(new) as tf:tf.extractall(dest,filter="data")
        runtime=dict(bundle=digest,parent=parent["bundle"],size=new.stat().st_size,files=len(expected),changed=hashes,
                     native=baseline["native"],lesson_config_sha256=baseline["lesson_config_sha256"])
        save(folder/"release.json",runtime);save(folder/"file-hashes.json",expected)
        if target.exists():assert sha(target/parent["source_archive"])==digest
        else:folder.rename(target)
    result=dict(**runtime,package=target.name,directory=str(target),runtime_stage="standby-"+digest[:12],
                old_source=index[en][0],config_sha=parent["config_sha"],at=time.time())
    record("release",result)
    return result


def suite(role):
    rel=build();package=Path(rel["directory"])/"verified"/rel["bundle"][:12]
    local=root if role=="public" else package/"game-v0.114.0"
    dll=package/"game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    assert sha(dll)==rel["native"] and sha(local/"python/sts2env/env.py")==rel["changed"][en]
    env=dict(os.environ,PYTHONPATH=str(local/"python"),STS2_DOTNET=str(package/"dotnet/dotnet"),STS2_DLL=str(dll),
             STS2_GAME_DIR=str(package/"game-v0.114.0/game/v0.114.0"),DOTNET_EnableWriteXorExecute="0",DOTNET_TieredPGO="1",
             STS2_VOCAB=str(local/"engine/catalog/vocab.txt"),STS2_NO_DOWNSIDE_RELICS=str(local/"engine/catalog/no_downside_relics.txt"),
             OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    log=p/(role+"-suite.log")
    tests=["python/tests/test_forestcraft.py","tools/remote/test_collector_relay.py"]
    if role=="public":
        tests.append("tools/colab/test_sync_forestcraft.py")
    with log.open("wb") as f:
        subprocess.run([sys.executable,"-m","pytest","-q","--durations=3",*tests],
                       env=env,cwd=local,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=650)
    summary=next(x for x in reversed(log.read_text().splitlines()) if "passed" in x)
    assert summary.startswith("50 passed, 1 skipped" if role=="public" else "47 passed, 1 skipped"),summary
    record(role+"-suite",dict(bundle=rel["bundle"],source=rel["changed"][en],suite=summary,at=time.time()))
    print(role,summary,flush=True)


if __name__=="__main__":
    if sys.argv[1:]:suite(sys.argv[1])
    else:print(build()["bundle"])
