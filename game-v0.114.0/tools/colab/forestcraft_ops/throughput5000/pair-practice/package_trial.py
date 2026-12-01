"""Prepare a frozen TPU-only curriculum trial over its accepted native image."""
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
from prepare import here,t,out,record,read,save,sha,tree,root,run
sys.path.insert(0,str(t/'glade-lesson'));from build_roles import member_hashes
def build():
    base=read(t/'arrow-release/tpu-release.json');verified=read(here/'verified.json');design=read(here/'design.json')
    assert verified['native']==base['native']==design['native'] and sha(here/'training.jsonl')==verified['bank'] and verified['pairs']==6 and verified['different_fresh_seeds']==1189
    src=Path(base['directory']);img=tree('tpu',base);old=read(src/'file-hashes.json');arc=base['source_archive'];assert sha(src/arc)==base['bundle']
    conf=base['config_member'];cfg=read(img/conf);assert sha(img/conf)==base['config_sha'] and cfg['solver_share']==0 and cfg['solver_same_seed']==.5
    cfg.update(design['target_changes'])
    entry='game-v0.114.0/tools/remote/remote_actors.py';original=(img/entry).read_text()
    before='target=traj_loop, args=(a.host, a.port, token, q, stop_t, status,'
    assert original.count(before)==1 and original.count('def main()')==1
    observer=(t/'certified-practice/receipt_queue.py').read_text()
    # Twelve independent batches of source-owner audits can be recovered even if an observer read is delayed.
    observer=observer.replace('self.until = time.monotonic() + 7200','self.until = time.monotonic() + 10800')
    code=original.replace('def main()',observer+'\n\ndef main()').replace(before,before.replace('token, q,','token, ReceiptQueue(q, run_dir),'))
    compile(code,entry,'exec')
    bank_name='forestcraft-paired-training.jsonl'
    changes={conf:(json.dumps(cfg,ensure_ascii=False,indent=2)+'\n').encode(),entry:code.encode(),bank_name:(here/'training.jsonl').read_bytes()}
    delta={n:hashlib.sha256(v).hexdigest() for n,v in changes.items()};index={**old,**{k:[v,old.get(k,[None,0o644])[1]] for k,v in delta.items()}}
    result=here/'release.json'
    if result.exists():
        s=read(result);assert s['changed']==delta and s['parent']==base['bundle'] and sha(Path(s['directory'])/arc)==s['bundle'];return s
    with tempfile.TemporaryDirectory(dir=here) as temp:
        folder=Path(temp)/'image';folder.mkdir();blob=folder/arc
        with blob.open('wb') as raw,gzip.GzipFile(fileobj=raw,filename='',mode='wb',mtime=0,compresslevel=3) as zipped,tarfile.open(fileobj=zipped,mode='w') as dest,tarfile.open(src/arc) as source:
            for m in source:
                if m.isdir():dest.addfile(m);continue
                assert m.isfile()
                if m.name in changes:
                    data=changes[m.name];m.size=len(data);dest.addfile(m,io.BytesIO(data))
                else:dest.addfile(m,source.extractfile(m))
            for n in sorted(changes.keys()-old.keys()):
                m=tarfile.TarInfo(n);m.mode=index[n][1];m.size=len(changes[n]);dest.addfile(m,io.BytesIO(changes[n]))
        digest=sha(blob);stage=folder/'verified'/digest[:12];stage.mkdir(parents=True)
        with tarfile.open(blob) as bag:assert member_hashes(bag)==index
        with tarfile.open(blob) as bag:bag.extractall(stage,filter='data')
        assert all(sha(stage/n)==v[0] for n,v in index.items())
        local=t/'tpu-v6e1/pair-practice-release'
        doc=dict(bundle=digest,parent=base['bundle'],native=base['native'],size=blob.stat().st_size,files=len(index),changed=delta,
                 lesson_config_sha256=delta[conf],training_bank_sha256=verified['bank'],bank_member=bank_name)
        save(folder/'release.json',doc);save(folder/'file-hashes.json',index)
        if local.exists():assert sha(local/arc)==digest
        else:folder.rename(local)
    info=dict(role='tpu',directory=str(local),package=local.name,bundle=digest,parent=base['bundle'],native=base['native'],source_native=base['native'],
              runtime_stage='standby-'+digest[:12],source_archive=arc,files=len(index),changed=delta,config_member=conf,config_sha=delta[conf],
              previous_config=base['config_sha'],bank_member=bank_name,bank=verified['bank'],at=time.time())
    record('release',info);return info
def verify():
    spec=build();img=tree('tpu',spec);game=img/'game-v0.114.0'
    if (here/'suite.json').exists():assert read(here/'suite.json')['bundle']==spec['bundle'];return
    env=dict(os.environ,STS2_DLL=str(game/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'),STS2_DOTNET=str(img/'dotnet/dotnet'),
             STS2_GAME_DIR=str(game/'game/v0.114.0'),STS2_VOCAB=str(game/'engine/catalog/vocab.txt'),STS2_NO_DOWNSIDE_RELICS=str(game/'engine/catalog/no_downside_relics.txt'),
             PYTHONPATH=str(game/'python'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    focus='python/tests/test_forestcraft.py::test_evaluator_commits_real_fixed_seed_results';stats=[]
    for i,tests in enumerate(([focus],['python/tests','tools/remote/test_collector_relay.py','--deselect',focus])):
        f=here/f'trial-suite-{i}.log'
        with f.open('wb') as output:subprocess.run([sys.executable,'-m','pytest','-q','-p','no:cacheprovider',*tests],cwd=game,env=env,stdout=output,stderr=subprocess.STDOUT,check=True,timeout=1200)
        stats.append(f.read_text().strip().splitlines()[-1])
    n=sum(int(s.split()[0]) for s in stats);assert n==read(t/'arrow-release/tpu-suite.json')['passed']
    record('suite',dict(bundle=spec['bundle'],native=spec['native'],checks=n,rows=stats,at=time.time()))
if __name__=='__main__':verify()
