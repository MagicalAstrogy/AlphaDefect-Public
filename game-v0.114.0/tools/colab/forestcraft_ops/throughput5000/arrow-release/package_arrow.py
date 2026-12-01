"""Build each incumbent role's own ReadyToRun image with the repaired arrow target lookup."""
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time

here=Path(__file__).resolve().parent;t=here.parent
sys.path.insert(0,str(t/'glade-lesson'))
from build_roles import root, run, read, save, sha, member_hashes
u=t/'tpu-v6e1';case=t/'boss-confirmation/arrow-branches'
out=run/'performance_5000/arrow-release';out.mkdir(exist_ok=True)
def record(name,r):
    for d in (out,here):save(d/(name+'.json'),r)
def source(role):
    return read((t/('macro-cuts' if role=='g4' else 'puppet-revival'))/(role+'-release.json'))
def tree(role,spec):
    p=Path(spec['directory'])
    return p/'extracted' if role=='g4' else p/'verified'/spec['bundle'][:12]
def build(role):
    old=source(role);proof=read(case/'verified.json');assert proof['passed']==78 and proof['renewed']==42 and proof['native']==old['native']
    test='python/tests/test_forestcraft.py';fixture='python/tests/fixtures/forestcraft_arrow_boss_pair.json'
    current=(root/test).read_text();a=current.index('def test_eradicating_arrow_finishes_aeonglass_and_starts_test_subject(')
    b=current.index('def test_lycoris_victory_releases_first_boss_rewards(',a)
    add=current[a:b].rstrip()+'\n';prefix='game-v0.114.0/'
    incumbent=(tree(role,old)/prefix/test).read_text()
    assert add not in incumbent and 'def test_glade_ward_finishes' in incumbent and 'DecisionKind' in incumbent
    candidate_test=incumbent.rstrip()+'\n\n\n'+add;compile(candidate_test,test,'exec')
    patch={prefix+test:candidate_test.encode(),prefix+fixture:(root/fixture).read_bytes()}
    for n in ('Sts2Headless.dll','Sts2Headless.pdb'):
        patch[prefix+'engine/Sts2Headless/bin/Release/net9.0/'+n]=(case/'candidate'/n).read_bytes()
    pins={'ModShim.cs':(sha(case/'diagnostic/engine/Sts2Headless/ModShim.cs'),proof['project_files']['engine/Sts2Headless/ModShim.cs'])}
    return native_image(role,old,patch,work=here,write=record,native=proof['candidate'],source_changes=pins,
                        added={prefix+fixture},tpu_package='arrow-compiled-release')

def native_image(role,old,patch,*,work,write,native,source_changes,added,tpu_package):
    folder=Path(old['directory']);arc=old['source_archive'];assert sha(folder/arc)==old['bundle']
    previous=read(folder/'file-hashes.json');delta={k:hashlib.sha256(v).hexdigest() for k,v in patch.items()}
    assert delta['game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll']==native
    index={**previous,**{k:[v,previous.get(k,[None,0o644])[1]] for k,v in delta.items()}}
    assert set(index)-set(previous)==added
    if (work/(role+'-release.json')).is_file():
        spec=read(work/(role+'-release.json'));assert spec['changed']==delta and spec['parent']==old['bundle'] and sha(Path(spec['directory'])/arc)==spec['bundle'];return spec
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        new=Path(tmp)/'package';new.mkdir();blob=new/arc
        with blob.open('wb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',filename='',mtime=0,compresslevel=3) as zipout,tarfile.open(fileobj=zipout,mode='w') as dest,tarfile.open(folder/arc) as src:
            for m in src:
                if m.isdir():dest.addfile(m);continue
                assert m.isfile()
                if m.name in patch:
                    body=patch[m.name];m.size=len(body);dest.addfile(m,io.BytesIO(body))
                else:dest.addfile(m,src.extractfile(m))
            for name in sorted(patch.keys()-previous.keys()):
                m=tarfile.TarInfo(name);m.size=len(patch[name]);m.mode=index[name][1];dest.addfile(m,io.BytesIO(patch[name]))
        digest=sha(blob);where=t/('native-'+digest[:12]) if role=='g4' else u/tpu_package
        img=new/'extracted' if role=='g4' else new/'verified'/digest[:12];img.mkdir(parents=True)
        with tarfile.open(blob) as f:assert member_hashes(f)==index
        with tarfile.open(blob) as f:f.extractall(img,filter='data')
        assert all(sha(img/n)==val[0] for n,val in index.items())
        save(new/'file-hashes.json',index);cfg=old['config_member'];assert sha(img/cfg)==delta.get(cfg,old['config_sha'])
        if role=='g4':
            pins=read(folder/'source-hashes.json')
            for path,(before,after) in source_changes.items():
                assert pins.get(path)==before
                pins[path]=after
            save(new/'source-hashes.json',pins)
            save(new/'manifest.json',dict(bundle=digest,base=old['bundle'],previous_primary=old['bundle'],files=delta,runtime_version='0.6.16.1',total_files=len(index),
                unchanged=len(index)-len(delta),total_steps=read(img/cfg)['total_steps']))
        else:save(new/'release.json',dict(bundle=digest,parent=old['bundle'],size=blob.stat().st_size,files=len(index),changed=delta,native=native,lesson_config_sha256=old['config_sha']))
        if where.exists():assert sha(where/arc)==digest
        else:new.rename(where)
    spec=dict(role=role,package=where.name,directory=str(where),bundle=digest,parent=old['bundle'],previous_primary=old['bundle'],
              native=native,source_native=old['native'],runtime_stage=('throughput5000/'+where.name if role=='g4' else 'standby-'+digest[:12]),
              files=len(index),changed=delta,source_archive=arc,config_member=cfg,config_sha=delta.get(cfg,old['config_sha']),previous_config=old['config_sha'],at=time.time())
    if role=='g4':spec.update(prior_cap=old['next_cap'],next_cap=old['next_cap'])
    write(role+'-release',spec)
    return spec
def suite(role,*,work=here,write=record,expected=None):
    spec=read(work/(role+'-release.json'));img=tree(role,spec);game=img/'game-v0.114.0'
    env=dict(os.environ,STS2_DLL=str(game/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'),STS2_DOTNET=str(img/'dotnet/dotnet'),
             STS2_GAME_DIR=str(game/'game/v0.114.0'),STS2_VOCAB=str(game/'engine/catalog/vocab.txt'),STS2_NO_DOWNSIDE_RELICS=str(game/'engine/catalog/no_downside_relics.txt'),
             PYTHONPATH=str(game/'python'),PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',DOTNET_TieredPGO='1',DOTNET_EnableWriteXorExecute='0')
    focus='python/tests/test_forestcraft.py::test_evaluator_commits_real_fixed_seed_results'
    rows=[]
    for i,tests in enumerate(([focus],['python/tests','tools/remote/test_collector_relay.py','--deselect',focus])):
        f=work/f'{role}-suite-{i}.log'
        with f.open('wb') as log:subprocess.run([sys.executable,'-m','pytest','-q','-p','no:cacheprovider',*tests],cwd=game,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1300)
        rows.append(f.read_text().strip().splitlines()[-1])
    parent_suite=read((t/('macro-cuts' if role=='g4' else 'puppet-revival'))/(role+'-suite.json'))
    n=sum(int(v.split()[0]) for v in rows);assert n==(parent_suite['passed']+1 if expected is None else expected)
    write(role+'-suite',dict(bundle=spec['bundle'],native=spec['native'],passed=n,rows=rows,at=time.time()))
if __name__=='__main__':
    for role in ('g4','tpu'):build(role);print('Packaged',role,flush=True)
    for role in ('g4','tpu'):
        if not (here/(role+'-suite.json')).exists():suite(role)
