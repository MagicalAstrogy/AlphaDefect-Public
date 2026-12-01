"""Assemble the verified post-combat fix around each role's currently admitted runtime."""
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

here=Path(__file__).resolve().parent;t=here.parent;c=t.parent;old_watch=t/'checkpoint-io'
w=t/'forest-training-mix/conditional-previews';case=t/'native-incidents-late/calamity-reward'
sys.path.insert(0,str(t/'glade-lesson'))
from build_roles import root,run,save,read,sha,member_hashes
out=run/'performance_5000/calamity-rewards'

def record(name,data):
    save(here/(name+'.json'),data);save(out/(name+'.json'),data)

def original(role):
    return read(old_watch/'g4-release.json' if role=='g4' else w/'tpu-release.json')

def build(role):
    proof=read(case/'verified.json');base=original(role)
    assert base['native']==proof['incumbent'] and proof['controls']==27 and proof['common_actions']==172
    folder=Path(base['directory']);archive=base['source_archive'];idx=read(folder/'file-hashes.json')
    verify=read(old_watch/'g4-admission.json' if role=='g4' else w/'tpu-admission.json');assert verify['native_sha']==base['native']
    parent=folder/'extracted' if role=='g4' else folder/'verified'/base['bundle'][:12]
    prefix='game-v0.114.0/';bp=prefix+'engine/Sts2Headless/bin/Release/net9.0/'
    patch={bp+n:(case/'published'/n).read_bytes() for n in ['Sts2Headless.dll','Sts2Headless.pdb']}
    assert hashlib.sha256(patch[bp+'Sts2Headless.dll']).hexdigest()==proof['candidate']
    for name,digest in proof['regression'].items():
        assert sha(root/name)==digest and prefix+name not in idx;patch[prefix+name]=(root/name).read_bytes()
    conf=base['config_member'];current=read(parent/conf);assert sha(parent/conf)==base['config_sha']
    if role=='g4':
        source=read(old_watch/'g4-started.json')
        assert source['release']==base['bundle'] and source['cap']==current['total_steps']==400000000
        assert source['config_sha']==base['config_sha'] and current['checkpoint_write_ahead']==8 and current['save_every']==5
        cfg=here/'train-config.json';save(cfg,dict(current,total_steps=600000000));patch[conf]=cfg.read_bytes();config_sha=sha(cfg)
        dst_cfg=c/'recover-primary/configurations'/(config_sha+'.json')
        if dst_cfg.exists():assert sha(dst_cfg)==config_sha
        else:shutil.copyfile(cfg,dst_cfg)
    else:config_sha=base['config_sha']
    index={**idx,**{k:[hashlib.sha256(data).hexdigest(),idx.get(k,[None,0o644])[1]] for k,data in patch.items()}}
    changes={k:index[k][0] for k in patch}
    f=here/(role+'-release.json')
    if f.exists():
        spec=read(f);assert spec['parent']==base['bundle'] and spec['changed']==changes
        assert sha(Path(spec['directory'])/archive)==spec['bundle'];return spec
    assert sha(folder/archive)==base['bundle']
    with tempfile.TemporaryDirectory(dir=here) as tmp:
        ready=Path(tmp)/'package';ready.mkdir();dst=ready/archive
        with dst.open('wb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',filename='',mtime=0,compresslevel=3) as zipped,tarfile.open(fileobj=zipped,mode='w') as target,tarfile.open(folder/archive) as source:
            for item in source:
                if item.isdir():target.addfile(item);continue
                assert item.isfile()
                if item.name in patch:
                    v=patch[item.name];item.size=len(v);target.addfile(item,io.BytesIO(v))
                else:target.addfile(item,source.extractfile(item))
            for key in sorted(patch.keys()-idx.keys()):
                item=tarfile.TarInfo(key);item.size=len(patch[key]);item.mode=index[key][1];target.addfile(item,io.BytesIO(patch[key]))
        digest=sha(dst);dest=t/('native-'+digest[:12]) if role=='g4' else t/'tpu-v6e1/calamity-compiled-release'
        img=ready/'extracted' if role=='g4' else ready/'verified'/digest[:12];img.mkdir(parents=True)
        with tarfile.open(dst) as tf:assert member_hashes(tf)==index;tf.extractall(img,filter='data')
        assert all(sha(img/k)==v[0] for k,v in index.items());save(ready/'file-hashes.json',index)
        if role=='g4':
            s=read(folder/'source-hashes.json')
            for name,v in proof['source_changes'].items():
                assert s[name]==v['before'] and sha(root/'engine/Sts2Headless'/name)==v['after'];s[name]=v['after']
            save(ready/'source-hashes.json',s)
            save(ready/'manifest.json',dict(bundle=digest,base=base['bundle'],previous_primary=base['bundle'],files=changes,
                  runtime_version='0.6.16.1',total_files=len(index),unchanged=len(index)-len(changes),total_steps=600000000))
        else:
            save(ready/'release.json',dict(bundle=digest,parent=base['bundle'],size=dst.stat().st_size,files=len(index),changed=changes,
                  native=proof['candidate'],lesson_config_sha256=config_sha))
        if dest.exists():assert sha(dest/ archive)==digest
        else:ready.rename(dest)
    spec=dict(role=role,package=dest.name,directory=str(dest),bundle=digest,parent=base['bundle'],native=proof['candidate'],source_native=base['native'],
              runtime_stage='throughput5000/'+dest.name if role=='g4' else 'standby-'+digest[:12],files=len(index),changed=changes,source_archive=archive,
              config_member=conf,config_sha=config_sha,previous_config=base['config_sha'],at=time.time())
    if role=='g4':spec.update(prior_cap=current['total_steps'],next_cap=600000000)
    record(role+'-release',spec);return spec


def suite(role):
    spec=build(role);folder=Path(spec['directory']);img=folder/'extracted' if role=='g4' else folder/'verified'/spec['bundle'][:12];game=img/'game-v0.114.0'
    env=dict(os.environ,STS2_DOTNET=str(img/'dotnet/dotnet'),STS2_GAME_DIR=str(game/'game/v0.114.0'),STS2_DLL=str(game/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'),
             STS2_VOCAB=str(game/'engine/catalog/vocab.txt'),STS2_NO_DOWNSIDE_RELICS=str(game/'engine/catalog/no_downside_relics.txt'),
             PYTHONPATH=str(game/'python'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',DOTNET_EnableWriteXorExecute='0',
             DOTNET_TieredPGO='1',PYTHONDONTWRITEBYTECODE='1')
    primary='python/tests/test_forestcraft.py::test_evaluator_commits_real_fixed_seed_results'
    # Run the dedicated C# fixture and the two-worker evaluator separately from the suite's long-lived engine.
    sets=[['python/tests/test_forestcraft_calamity.py'],[primary],['python/tests','tools/remote/test_collector_relay.py','--ignore=python/tests/test_forestcraft_calamity.py','--deselect',primary]]
    result=[]
    for i,tests in enumerate(sets):
        log=here/f'{role}-suite-{i}.log'
        with log.open('wb') as stream:subprocess.run([sys.executable,'-m','pytest','-p','no:cacheprovider','-q',*tests],cwd=game,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=780)
        result.append(log.read_text().strip().splitlines()[-1])
    assert all(x.startswith('1 passed in') for x in result[:2])
    expected='51 passed, 1 deselected in' if role=='g4' else '49 passed, 1 skipped, 1 deselected in'
    assert result[-1].startswith(expected),result
    record(role+'-suite',dict(bundle=spec['bundle'],native=spec['native'],passed=53 if role=='g4' else 51,skipped=0 if role=='g4' else 1,
         results=result,at=time.time()))

if __name__=='__main__':
    if sys.argv[1]=='build':
        for role in ('g4','tpu'):print(role,build(role)['bundle'],flush=True)
    else:suite(sys.argv[1])
