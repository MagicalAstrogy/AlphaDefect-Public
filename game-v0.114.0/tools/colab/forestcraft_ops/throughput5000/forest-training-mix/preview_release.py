"""Create each candidate around the currently admitted role, preserving its training configuration."""
import argparse
import gzip
import hashlib
import io
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import time

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'glade-lesson'))
from build_roles import member_hashes, read, save, sha, root, run
from verify_previews import work

out=run/'performance_5000/learning-diagnostics/preview-releases'


def record(name,doc):
    save(work/(name+'.json'),doc);save(out/(name+'.json'),doc)


def build(role):
    verified=read(work/'verified.json')
    source=here.parent/('glade-lesson/g4-release.json' if role=='g4' else 'simulator-pipes/release.json')
    old=read(source);src=Path(old['directory']);admission=read(here.parent/('step-continuation/admission.json' if role=='g4' else 'simulator-pipes/tpu-admission.json'))
    assert admission['native_sha']==old['native']==verified['incumbent']
    if (work/(role+'-release.json')).is_file():
        candidate=read(work/(role+'-release.json'))
        assert candidate['parent']==old['bundle'] and candidate['native']==verified['candidate']
        assert sha(Path(candidate['directory'])/candidate['source_archive'])==candidate['bundle']
        return candidate
    name=old.get('source_archive','tpu-collector.tar.gz')
    original=src/name;assert sha(original)==old['bundle']
    members=read(src/'file-hashes.json')
    bin_path='game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/'
    additions={bin_path+f.name:f for f in (work/'published').glob('Sts2Headless.*') if f.suffix in ('.dll','.pdb')}
    test='game-v0.114.0/'+verified['new_test'];additions[test]=root/verified['new_test']
    assert len(additions)==3 and test not in members and sha(additions[test])==verified['test_sha']
    assert members[bin_path+'Sts2Headless.dll'][0]==old['native'] and sha(additions[bin_path+'Sts2Headless.dll'])==verified['candidate']
    index={**members,**{k:[sha(path), members.get(k,[None,0o644])[1]] for k,path in additions.items()}}
    changed={k:index[k][0] for k in additions}
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        ready=Path(tmp)/'bundle';ready.mkdir();dst=ready/name
        with dst.open('wb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',filename='',mtime=0,compresslevel=3) as zipped,tarfile.open(fileobj=zipped,mode='w') as tf,tarfile.open(original) as parent:
            for item in parent:
                if item.isdir():tf.addfile(item);continue
                assert item.isfile()
                if item.name in additions:
                    body=additions[item.name].read_bytes();item.size=len(body);tf.addfile(item,io.BytesIO(body))
                else:tf.addfile(item,parent.extractfile(item))
            item=tarfile.TarInfo(test);body=additions[test].read_bytes();item.size=len(body);item.mode=0o644;tf.addfile(item,io.BytesIO(body))
        with tarfile.open(dst) as tf:assert member_hashes(tf)==index
        digest=sha(dst)
        target=here.parent/('native-'+digest[:12]) if role=='g4' else here.parent/'tpu-v6e1/preview-compiled-release'
        img=ready/'extracted' if role=='g4' else ready/'verified'/digest[:12]
        img.mkdir(parents=True)
        with tarfile.open(dst) as tf:tf.extractall(img,filter='data')
        assert all(sha(img/k)==v[0] for k,v in index.items())
        conf=old.get('config_member','tpu-training.json')
        if conf not in index:
            found=[k for k,v in index.items() if v[0]==old['config_sha']];assert len(found)==1,found;conf=found[0]
        assert sha(img/conf)==old['config_sha']
        save(ready/'file-hashes.json',index)
        if role=='g4':
            manifest=read(src/'manifest.json')
            source_hashes=read(src/'source-hashes.json')
            for file,change in verified['changes'].items():
                rel=file.removeprefix('engine/Sts2Headless/');assert source_hashes[rel]==change['before'];source_hashes[rel]=change['after']
            assert all(sha(root/'engine/Sts2Headless'/k)==v for k,v in source_hashes.items())
            save(ready/'source-hashes.json',source_hashes)
            save(ready/'manifest.json',{**manifest,'bundle':digest,'base':old['bundle'],'previous_primary':old['bundle'],
                 'files':changed,'total_files':len(index),'unchanged':len(index)-len(changed)})
        else:
            save(ready/'release.json',dict(bundle=digest,parent=old['bundle'],size=dst.stat().st_size,files=len(index),
                 changed=changed,native=verified['candidate'],lesson_config_sha256=old['config_sha']))
        if target.exists():assert sha(target/name)==digest
        else:ready.rename(target)
    info=dict(role=role,package=target.name,directory=str(target),bundle=digest,parent=old['bundle'],native=verified['candidate'],
              source_native=old['native'],runtime_stage='throughput5000/'+target.name if role=='g4' else 'standby-'+digest[:12],
              files=len(index),changed=changed,source_archive=name,config_member=conf,config_sha=old['config_sha'],at=time.time())
    record(role+'-release',info)
    return info


def suite(role):
    spec=build(role)
    dest=Path(spec['directory'])
    img=dest/'extracted' if role=='g4' else dest/'verified'/spec['bundle'][:12]
    game=img/'game-v0.114.0';dll=game/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'
    assert sha(dll)==spec['native']
    env=dict(os.environ,STS2_DOTNET=str(img/'dotnet/dotnet'),STS2_GAME_DIR=str(game/'game/v0.114.0'),
             STS2_DLL=str(dll),STS2_VOCAB=str(game/'engine/catalog/vocab.txt'),STS2_NO_DOWNSIDE_RELICS=str(game/'engine/catalog/no_downside_relics.txt'),
             PYTHONPATH=str(game/'python'),PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',DOTNET_EnableWriteXorExecute='0',DOTNET_TieredPGO='1')
    log=work/(role+'-suite.log')
    previous=read(here.parent/'glade-lesson/g4-suite.json' if role=='g4' else here.parent/'simulator-pipes/packaged-suite.json')
    assert previous['bundle']==spec['parent']
    pattern=re.compile(r'(\d+) passed(?:, (\d+) skipped)? in [0-9.]+s(?: \([0-9:]+\))?')
    parent=pattern.fullmatch(previous.get('result') or previous['suite'])
    # The evaluator spawns its own native engine. Release the other tests' module-scoped
    # simulator in between invocations so that both do not retain a full .NET heap.
    evaluator='python/tests/test_forestcraft.py::test_evaluator_commits_real_fixed_seed_results'
    sets=([evaluator],['python/tests','tools/remote/test_collector_relay.py','--deselect',evaluator])
    if log.exists() and ' failed' in log.read_text() and not log.with_suffix('.first-attempt.log').exists():
        log.rename(log.with_suffix('.first-attempt.log'))
    summaries=[]
    with log.open('wb') as combined:
        for i,tests in enumerate(sets):
            part=work/(role+'-suite-'+str(i+1)+'.log')
            with part.open('wb') as stream:
                job=subprocess.run([sys.executable,'-m','pytest','-q','-p','no:cacheprovider',*tests],cwd=game,env=env,
                                   stdout=stream,stderr=subprocess.STDOUT,timeout=680)
            data=part.read_bytes();combined.write(data);combined.flush();job.check_returncode()
            summary=data.decode().splitlines()[-1];summaries.append(summary)
    matches=[pattern.fullmatch(re.sub(r', \d+ deselected','',s)) for s in summaries]
    assert all(matches) and parent,summaries
    passed=sum(int(a[1]) for a in matches);skipped=sum(int(a[2] or 0) for a in matches)
    assert (passed,skipped)==(int(parent[1])+3,int(parent[2] or 0)),summaries
    result=f'{passed} passed'+(f', {skipped} skipped' if skipped else '')
    record(role+'-suite',dict(native=spec['native'],bundle=spec['bundle'],result=result,invocations=summaries,at=time.time()))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('op',choices=['build','suite','suites']);ap.add_argument('role',nargs='?',choices=['g4','tpu']);a=ap.parse_args()
    if a.op=='build':build(a.role)
    elif a.op=='suite':suite(a.role)
    else:
        while not (out.parent/'conditional-preview-games/result.json').is_file():
            if read(run/'archetypes_state.json')['mastered']:sys.exit(0)
            time.sleep(15)
        for role in ('g4','tpu'):
            if not (work/(role+'-suite.json')).is_file():suite(role)
