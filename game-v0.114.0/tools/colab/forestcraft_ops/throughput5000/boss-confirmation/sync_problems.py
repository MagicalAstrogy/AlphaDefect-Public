"""Preserve the native solver's exported training snapshots and resolved pools from the active run."""
import collections,hashlib,io,json,os,sys,tarfile,time
from pathlib import Path
here=Path(__file__).resolve().parent;t=here.parent;sys.path.insert(0,str(t/'puppet-revival'));import primary_roll as pr
from release import save
public=pr.run/'solver';public.mkdir(parents=True,exist_ok=True);start=pr.read(pr.here/'g4-started.json')
code=pr.g4.remote_program("""
import io,tarfile
assert int((b/'forestcraft-job.pid').read_text())==expected_pid and Path('/proc/sys/kernel/random/boot_id').read_text().strip()==expected_boot
base=b/'runs/forestcraft/solver/pending'
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz',compresslevel=2) as tar:
 for path in sorted(base.glob('*.json')):
  body=path.read_bytes();doc=json.loads(body)
  assert doc['id']==path.stem and 'spec' in doc and path.is_file() and not path.is_symlink()
  member=tarfile.TarInfo(path.name);member.size=len(body);member.mode=0o644;tar.addfile(member,io.BytesIO(body))
""",expected_pid=start['pid'],expected_boot=start['boot'])
archive=public/'pending-from-g4.tar.gz'
raw=archive.read_bytes() if archive.is_file() else pr.m.remote(pr.m.leader,code,timeout=130)
character=pr.read(pr.run/'config.json')['character']
digest=hashlib.sha256(raw).hexdigest();acts=collections.Counter();pool_hashes=collections.Counter();ids=set();valid_pool=0
with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as arc:
 for it in arc:
  assert it.isfile() and Path(it.name).name==it.name and it.name.endswith('.json') and it.size<2_000_000
  d=json.load(arc.extractfile(it));assert d['id']==Path(it.name).stem and it.name not in ids;ids.add(it.name)
  sp=d['spec'];assert sp['character']==character and sp['act']==d['label']['act']
  acts[sp['act']]+=1;state=json.loads(sp['player_snapshot']).get('archetype_run_data')
  if state and state['FullCardPoolEnabled'] and state['NostalgicCardsEnabled'] and state['ResolvedPoolChecksum'] and len(sp.get('archetypes',[]))==4 and set(sp['archetypes'])==set(state['ResolvedActiveArchetypeIds']):
   valid_pool+=1;pool_hashes[state['ResolvedPoolChecksum']]+=1
assert len(ids)==400 and valid_pool==len(ids)
dest=public/'pending-from-g4.tar.gz';tmp=dest.with_suffix('.incoming');tmp.write_bytes(raw);tmp.replace(dest)
save(public/'pending-manifest.json',dict(learner=start['pid'],runtime=start['release'],archive=dest.name,sha256=digest,bytes=len(raw),snapshots=len(ids),
    per_act=dict(acts),resolved_pool_records=valid_pool,distinct_pool_checksums=len(pool_hashes),source='training actor solver/pending',at=time.time()))
print(len(ids),dict(acts),valid_pool,len(raw))
