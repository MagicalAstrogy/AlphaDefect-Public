"""Build a byte-verified learner release from the staged preview and its current training profile."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

here = Path(__file__).resolve().parent
t = here.parent
sys.path.insert(0, str(t / 'glade-lesson'))
from build_roles import member_hashes, read, save, sha, root, run

out = run / 'performance_5000/checkpoint-io'
previews = t / 'forest-training-mix/conditional-previews'
python_files = ['python/sts2rl/train.py', 'python/sts2rl/config.py',
                'python/sts2rl/checkpoint_io.py', 'python/tests/test_checkpoint_io.py']

def record(name, value):
    save(here / (name + '.json'), value)
    save(out / (name + '.json'), value)


def build():
    parent = read(previews / 'g4-release.json')
    source = read(t / 'step-continuation/started.json')
    suite = read(previews / 'g4-suite.json')
    assert source['release'] == parent['parent'] and suite['bundle'] == parent['bundle']
    assert suite['result'] == '49 passed' and source['native'] == parent['source_native']
    folder = Path(parent['directory']); archive = parent['source_archive']
    assert sha(folder/archive) == parent['bundle']
    snapshots = read(out/'native-entry-smoke.json')
    assert snapshots[1]['start'] == snapshots[0]['version'] and all(q['captured'] and q['all_fields_equal'] and q['full_native'] for q in snapshots)
    staged = folder/'extracted'; index = read(folder/'file-hashes.json')
    active = read(t/source['stage'].split('/')[-1]/'file-hashes.json')
    patch = {'game-v0.114.0/'+n:(root/n).read_bytes() for n in python_files}
    assert sha(staged/'game-v0.114.0/python/sts2rl/train.py').startswith('526dbe1592b2')
    assert sha(staged/'game-v0.114.0/python/sts2rl/config.py').startswith('103630e215a1')
    conf = parent['config_member']; cfg = read(staged/conf)
    assert cfg['total_steps'] == source['cap'] and cfg['save_every']==5 and cfg['epochs']==3
    assert cfg['grad_accum']*cfg['minibatch']==2048 and cfg['actors']*cfg['envs_per_actor']==240
    assert 'checkpoint_write_ahead' not in cfg and sha(staged/conf)==parent['config_sha']
    cfg['checkpoint_write_ahead'] = 8
    cfgpath=here/'train-config.json';save(cfgpath,cfg);patch[conf]=cfgpath.read_bytes()
    idx={**index,**{k:[hashlib.sha256(body).hexdigest(), index.get(k,[None,0o644])[1]] for k,body in patch.items()}}
    changes={k:h[0] for k,h in idx.items() if index.get(k)!=h};effective={k:h[0] for k,h in idx.items() if active.get(k)!=h}
    assert set(changes)==patch.keys() and set(effective)==(changes.keys()|parent['changed'].keys())
    assert len(idx)==len(index)+2 and not(active.keys()-idx.keys())
    if (here/'g4-release.json').is_file():
        spec=read(here/'g4-release.json');assert spec['changes']==effective and spec['parent']==parent['bundle']
        assert sha(Path(spec['directory'])/archive)==spec['bundle'];return spec
    with tempfile.TemporaryDirectory(dir=here) as tmp:
        ready=Path(tmp)/'package';ready.mkdir(); dest=ready/archive
        with dest.open('wb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',filename='',mtime=0,compresslevel=3) as zipped,tarfile.open(fileobj=zipped,mode='w') as new,tarfile.open(folder/archive) as old:
            for item in old:
                if item.isdir():new.addfile(item);continue
                assert item.isfile()
                if item.name in patch:
                    body=patch[item.name];item.size=len(body);new.addfile(item,io.BytesIO(body))
                else:new.addfile(item,old.extractfile(item))
            for key in sorted(patch.keys()-index.keys()):
                item=tarfile.TarInfo(key);item.size=len(patch[key]);item.mode=idx[key][1];new.addfile(item,io.BytesIO(patch[key]))
        digest=sha(dest);target=t/('native-'+digest[:12]);image=ready/'extracted';image.mkdir()
        with tarfile.open(dest) as tf:assert member_hashes(tf)==idx;tf.extractall(image,filter='data')
        assert all(sha(image/k)==v[0] for k,v in idx.items())
        save(ready/'file-hashes.json',idx);shutil.copyfile(folder/'source-hashes.json',ready/'source-hashes.json')
        save(ready/'manifest.json',dict(**{k:v for k,v in read(folder/'manifest.json').items() if k not in ('bundle','base','previous_primary','files','total_files','unchanged')},
             bundle=digest,base=parent['bundle'],previous_primary=source['release'],files=effective,total_files=len(idx),unchanged=len(idx)-len(effective)))
        if target.exists():assert sha(target/archive)==digest
        else:ready.rename(target)
    spec=dict(role='g4',directory=str(target),bundle=digest,parent=parent['bundle'],previous_primary=source['release'],native=parent['native'],
              source_native=source['native'],runtime_stage='throughput5000/'+target.name,package=target.name,files=len(idx),changes=effective,delta=changes,
              config_member=conf,config_sha=sha(cfgpath),previous_config=parent['config_sha'],source_archive=archive,at=time.time())
    record('g4-release',spec)
    # Register this configuration separately so the incumbent remains independently restorable.
    registered=t.parent/'recover-primary/configurations'/(spec['config_sha']+'.json')
    if registered.exists():assert sha(registered)==spec['config_sha']
    else:shutil.copyfile(cfgpath,registered)
    return spec


def test(spec):
    image=Path(spec['directory'])/'extracted';game=image/'game-v0.114.0'
    env=dict(os.environ,STS2_DOTNET=str(image/'dotnet/dotnet'),STS2_GAME_DIR=str(game/'game/v0.114.0'),
             STS2_DLL=str(game/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'),STS2_VOCAB=str(game/'engine/catalog/vocab.txt'),
             STS2_NO_DOWNSIDE_RELICS=str(game/'engine/catalog/no_downside_relics.txt'),PYTHONPATH=str(game/'python'),PYTHONDONTWRITEBYTECODE='1',
             OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',DOTNET_EnableWriteXorExecute='0',DOTNET_TieredPGO='1')
    evaluator='python/tests/test_forestcraft.py::test_evaluator_commits_real_fixed_seed_results'
    results=[]
    for i,args in enumerate([[evaluator],['python/tests','tools/remote/test_collector_relay.py','--deselect',evaluator]]):
        name=here/f'g4-tests-{i}.log'
        with name.open('wb') as log:subprocess.run([sys.executable,'-m','pytest','-q','-p','no:cacheprovider',*args],env=env,cwd=game,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=660)
        results.append(name.read_text().strip().splitlines()[-1])
    assert results[0].startswith('1 passed in') and results[1].startswith('51 passed, 1 deselected in'), results
    record('g4-suite',dict(bundle=spec['bundle'],native=spec['native'],invocations=results,passed=52,at=time.time()))

if __name__=='__main__':
    spec=build()
    if 'test' in sys.argv:test(spec)
    print(spec['bundle'],spec['files'])
