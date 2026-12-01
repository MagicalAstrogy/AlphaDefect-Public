"""Combine the validated native reward fix with sparse publication and atomic trainer status."""
import gzip
import io
import hashlib
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import time
here=Path(__file__).resolve().parent;t=here.parent;c=t.parent;io_lab=t/'checkpoint-io';z=t/'calamity-rewards'
sys.path.insert(0,str(z))
from release_roles import read,save,sha,root,run,member_hashes
out=run/'performance_5000/sparse-primary'
def record(name,doc):
    save(here/(name+'.json'),doc);save(out/(name+'.json'),doc)
def build():
    parent=read(z/'g4-release.json');previous=read(io_lab/'g4-release.json');start=read(io_lab/'g4-started.json')
    assert parent['parent']==previous['bundle']==start['release'] and parent['prior_cap']==start['cap']
    assert read(z/'g4-suite.json')['bundle']==parent['bundle'] and read(io_lab/'g4-cold-restore.json')['files']==previous['files']
    old=Path(parent['directory']);arc=parent['source_archive'];idx=read(old/'file-hashes.json');live=read(Path(previous['directory'])/'file-hashes.json')
    keys=['python/sts2rl/train.py','python/sts2rl/checkpoint_io.py','python/tests/test_checkpoint_io.py']
    patch={'game-v0.114.0/'+name:(root/name).read_bytes() for name in keys}
    assert all(idx[k]==live[k] for k in patch)
    index={**idx,**{k:[hashlib.sha256(v).hexdigest(),idx[k][1]] for k,v in patch.items()}}
    delta={k:v[0] for k,v in index.items() if idx[k]!=v};effective={k:v[0] for k,v in index.items() if live.get(k)!=v}
    assert set(delta)==patch.keys() and set(effective)==set(parent['changed'])|set(delta) and len(index)==769
    samples=read(io_lab/'sparse/native-entry-smoke.json');assert samples[0]['version']==samples[1]['start'] and all(x['all_fields_equal'] and x['status_updates'] for x in samples)
    if (here/'g4-release.json').is_file():
        info=read(here/'g4-release.json');assert info['delta']==delta and info['changed']==effective and sha(Path(info['directory'])/arc)==info['bundle'];return info
    assert sha(old/arc)==parent['bundle']
    with tempfile.TemporaryDirectory(dir=here) as temp:
        dest=Path(temp)/'pkg';dest.mkdir();archive=dest/arc
        with archive.open('wb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',filename='',compresslevel=3,mtime=0) as gz,tarfile.open(fileobj=gz,mode='w') as new,tarfile.open(old/arc) as src:
            for item in src:
                if item.isdir():new.addfile(item);continue
                assert item.isfile()
                if item.name in patch:
                    buf=patch[item.name];item.size=len(buf);new.addfile(item,io.BytesIO(buf))
                else:new.addfile(item,src.extractfile(item))
        digest=sha(archive);target=t/('native-'+digest[:12]);img=dest/'extracted';img.mkdir()
        with tarfile.open(archive) as tf:assert member_hashes(tf)==index;tf.extractall(img,filter='data')
        assert all(sha(img/k)==v[0] for k,v in index.items());save(dest/'file-hashes.json',index)
        shutil.copyfile(old/'source-hashes.json',dest/'source-hashes.json')
        manifest=read(old/'manifest.json');manifest.update(bundle=digest,base=parent['bundle'],previous_primary=previous['bundle'],files=effective,unchanged=len(index)-len(effective))
        save(dest/'manifest.json',manifest)
        if target.exists():assert sha(target/arc)==digest
        else:dest.rename(target)
    info=dict(**{k:v for k,v in parent.items() if k not in ('directory','bundle','parent','source_native','runtime_stage','package','changed','at')},
         directory=str(target),bundle=digest,parent=parent['bundle'],previous_primary=previous['bundle'],source_native=previous['native'],runtime_stage='throughput5000/'+target.name,
         package=target.name,changed=effective,delta=delta,at=time.time())
    record('g4-release',info);return info

def suites():
    import os,subprocess
    spec=build();img=Path(spec['directory'])/'extracted';game=img/'game-v0.114.0'
    env=dict(os.environ,STS2_DOTNET=str(img/'dotnet/dotnet'),STS2_DLL=str(game/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'),STS2_GAME_DIR=str(game/'game/v0.114.0'),
         STS2_VOCAB=str(game/'engine/catalog/vocab.txt'),STS2_NO_DOWNSIDE_RELICS=str(game/'engine/catalog/no_downside_relics.txt'),PYTHONPATH=str(game/'python'),
         OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',DOTNET_EnableWriteXorExecute='0',DOTNET_TieredPGO='1')
    test='python/tests/test_forestcraft.py::test_evaluator_commits_real_fixed_seed_results';args=[[test],['python/tests','tools/remote/test_collector_relay.py','--deselect',test]]
    part=[]
    for i,items in enumerate(args):
        path=here/f'g4-tests-{i}.log'
        with path.open('wb') as f:subprocess.run([sys.executable,'-m','pytest','-q','-p','no:cacheprovider',*items],cwd=game,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=650)
        part.append(path.read_text().strip().splitlines()[-1])
    assert part[0].startswith('1 passed in') and part[1].startswith('53 passed, 1 deselected in'),part
    public=[(io_lab/'sparse'/f'public-{i}.log').read_text().strip().splitlines()[-1] for i in ('eval','main')]
    assert public[0].startswith('1 passed in') and public[1].startswith('57 passed, 1 skipped, 1 deselected in'),public
    record('g4-suite',dict(bundle=spec['bundle'],native=spec['native'],passed=54,public_passed=58,public_skipped=1,archive=part,worktree=public,at=time.time()))
if __name__=='__main__':
    if 'test' in sys.argv:suites()
    else:print(build()['bundle'])
