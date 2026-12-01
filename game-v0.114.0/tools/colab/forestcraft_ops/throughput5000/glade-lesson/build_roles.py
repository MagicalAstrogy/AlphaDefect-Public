"""Package the tested encounter fix around each role's actual deployed runtime and its validated config."""
import copy,gzip,hashlib,io,json,os,shutil,tarfile,tempfile,time
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

w=Path(__file__).resolve().parent;t=w.parent;c=t.parent;u=t/'tpu-v6e1';l=t/'lycoris-rewards';case=t/'native-incidents-late/glade-chain';cap=t/'step-continuation'
root=PROJECT_ROOT;run=root/'python/runs/forestcraft_colab';out=run/'performance_5000/glade-lesson'
def read(p):return json.loads(p.read_text())
def save(p,v):
    p.parent.mkdir(exist_ok=True,parents=True);tmp=p.with_suffix('.pending');tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def record(n,v):save(w/(n+'.json'),v);save(out/(n+'.json'),v)
def member_hashes(tf):
    return {e.name:[hashlib.file_digest(tf.extractfile(e),'sha256').hexdigest(),e.mode&0o777] for e in tf if e.isfile()}
def make(role):
    if (w/(role+'-release.json')).is_file():return read(w/(role+'-release.json'))
    old=read(l/(role+'-release.json'));src=Path(old['directory']);archive=src/old['source_archive'];assert sha(archive)==old['bundle']
    hashes=read(src/'file-hashes.json');orig=src/'extracted' if role=='g4' else src/'verified'/old['bundle'][:12]
    prefix='game-v0.114.0/';binary=prefix+'engine/Sts2Headless/bin/Release/net9.0/';patch={};verified=read(case/'verified.json')
    assert old['native']==verified['source'] and verified['prefix']==103 and verified['after']['stage']==1
    for n in ('Sts2Headless.dll','Sts2Headless.pdb'):patch[binary+n]=(case/'published'/n).read_bytes()
    assert hashlib.sha256(patch[binary+'Sts2Headless.dll']).hexdigest()==verified['candidate']
    test='python/tests/test_forestcraft.py';origin=(orig/(prefix+test)).read_text();public=(root/test).read_text()
    start='def test_glade_ward_finishes_the_queen_and_starts_aeonglass(';end='def test_lycoris_victory_releases_first_boss_rewards('
    assert start not in origin and origin.count(end)==public.count(end)==public.count(start)==1
    patch[prefix+test]=origin.replace(end,public[public.index(start):public.index(end)]+end,1).encode()
    fixture='python/tests/fixtures/forestcraft_glade_boss_pair.json';patch[prefix+fixture]=(root/fixture).read_bytes()
    if role=='g4':
        conf=cap/'train-config.json';conf_member='forestcraft-training.json'
        assert read(conf)['total_steps']==400_000_000
    else:
        orig_cfg=read(c/'recover-primary/train-config.json');field=read(run/'performance_5000/learning-diagnostics/lesson-intake-late.json')
        changes=field['config'];assert set(changes)=={'run_start_probs','boss_act_probs','second_boss_share','boss_chain_share'}
        assert field['decisions']==32768 and field['completed_events']['chains_completed']>0
        conf=w/'tpu-lesson-config.json';save(conf,dict(orig_cfg,**changes));conf_member='forestcraft-lesson-config.json'
    patch[conf_member]=conf.read_bytes()
    with tempfile.TemporaryDirectory(dir=w) as temp:
        dest=Path(temp)/'package';dest.mkdir();new=dest/old['source_archive']
        with new.open('wb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',filename='',mtime=0,compresslevel=3) as zipped,tarfile.open(fileobj=zipped,mode='w') as result,tarfile.open(archive) as base:
            seen=set()
            for m in base:
                if m.isdir():result.addfile(m);continue
                assert m.isfile()
                if m.name in patch:
                    body=patch[m.name];m.size=len(body);result.addfile(m,io.BytesIO(body));seen.add(m.name)
                else:result.addfile(m,base.extractfile(m))
            for key in sorted(set(patch)-seen):
                body=patch[key];m=tarfile.TarInfo(key);m.size=len(body);m.mode=0o644;result.addfile(m,io.BytesIO(body))
        digest=sha(new);idx={**hashes,**{n:[hashlib.sha256(body).hexdigest(),hashes.get(n,[None,0o644])[1]] for n,body in patch.items()}}
        with tarfile.open(new) as tf:assert member_hashes(tf)==idx
        target=t/('native-'+digest[:12]) if role=='g4' else u/'glade-compiled-release'
        image=dest/'extracted' if role=='g4' else dest/'verified'/digest[:12];image.mkdir(parents=True)
        with tarfile.open(new) as tf:tf.extractall(image,filter='data')
        changed={n:idx[n][0] for n in patch};save(dest/'file-hashes.json',idx)
        if role=='g4':
            original=read(src/'source-hashes.json');updated=original.copy()
            for n in original:
                actual=sha(root/'engine/Sts2Headless'/n);expect=sha(case/'source/engine/Sts2Headless'/n);assert actual==expect
                updated[n]=actual
            assert [n for n,h in updated.items() if original[n]!=h]==['ModShim.cs']
            save(dest/'source-hashes.json',updated)
            save(dest/'manifest.json',dict(bundle=digest,base=old['bundle'],previous_primary=old['bundle'],files=changed,
                 total_files=len(idx),unchanged=len(idx)-len(patch),runtime_version='0.6.16.1',total_steps=400_000_000))
        else:
            save(dest/'release.json',dict(bundle=digest,parent=old['bundle'],size=new.stat().st_size,files=len(idx),changed=changed,
                 native=verified['candidate'],lesson_config_sha256=sha(conf)))
        if target.exists():assert sha(target/old['source_archive'])==digest
        else:dest.rename(target)
    q=dict(role=role,package=target.name,directory=str(target),bundle=digest,parent=old['bundle'],native=verified['candidate'],source_native=old['native'],
           runtime_stage='throughput5000/'+target.name if role=='g4' else 'standby-'+digest[:12],files=len(idx),changed=changed,
           source_archive=old['source_archive'],config_member=conf_member,config_sha=sha(conf),at=time.time())
    record(role+'-release',q);print(role,digest,len(idx),flush=True);return q
if __name__=='__main__':
    for role in ('g4','tpu'):make(role)
