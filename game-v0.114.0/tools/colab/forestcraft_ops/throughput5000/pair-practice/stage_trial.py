"""Install a reversible set of native training witnesses alongside the current TPU role."""
import hashlib
import json
from pathlib import Path
import sys
import time
from package_trial import here,t,run,read,save,sha,tree,record
sys.path.insert(0,str(t/'arrow-release'))
import roll_roles as arrow
base=read(t/'arrow-release/tpu-release.json')
candidate=read(here/'release.json')
def stage():
    assert (t/'tpu-direct-serving/maintenance').is_file()
    assert read(here/'suite.json')['checks']==55 and candidate['native']==base['native'] and candidate['parent']==base['bundle']
    src=Path(candidate['directory']);img=tree('tpu',candidate)
    bodies={n:(img/n).read_bytes() for n in candidate['changed']}
    bodies.update({'file-hashes.json':(src/'file-hashes.json').read_bytes(),'release.json':(src/'release.json').read_bytes()})
    basics=(t/'glade-lesson/stage_guest.py').read_text().split('def main(plan):')[0]
    guest=basics+"""
assert Path('/proc/self/cgroup').read_text().strip()=='0::/'
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==expected_boot
lab=Path('/content/sv_rl/tpu-v6e1');manifest=read(lab/'adaptive-release.json');assert manifest['bundle'] in (parent,new)
original=lab/('standby-'+parent[:12]);dest=lab/('standby-'+new[:12])
with tarfile.open(fileobj=sys.stdin.buffer,mode='r|gz') as arc:items={m.name:arc.extractfile(m).read() for m in arc if m.isfile()}
assert {k:hashlib.sha256(v).hexdigest() for k,v in items.items()}==expected
spec,index=map(json.loads,(items['release.json'],items['file-hashes.json']));assert spec['bundle']==new and spec['parent']==parent and spec['native']==native
stage_tree(original,dest,index,spec['changed'],items)
inc=read(original/cfg_name);next=read(dest/cfg_name);assert {k for k in inc.keys()|next.keys() if inc.get(k)!=next.get(k)}=={'solver_same_seed','solver_share'}
assert next['solver_share']==.3 and next['solver_same_seed']==0 and inc['solver_share']==0 and inc['solver_same_seed']==.5
bank=dest/spec['bank_member'];assert digest(bank)==bank_sha==spec['training_bank_sha256']
rows=[json.loads(l) for l in bank.open()];assert len(rows)==len({r['id'] for r in rows})==16
directory=Path('/content/sv_rl/runs/collector/solver');directory.mkdir(parents=True,exist_ok=True)
# The temporary marker is a separate copy. Concurrent labeler additions never change the release archive.
mark=directory/('.forestcraft-pair-trial-'+bank_sha[:12]+'.jsonl');labels=directory/'labeled.jsonl'
install_file(mark,bank.read_bytes())
try:os.link(mark,labels)
except FileExistsError:
 assert labels.samefile(mark) and digest(labels)==bank_sha,'Existing solver labels belong to another operation'
s=labels.stat();validate=lab/('preflight-'+new[:12]);validate.mkdir(exist_ok=True)
script=validate/'check_label_input.py'
program="""+repr("""
import json,sys
from pathlib import Path
p=Path(sys.argv[1]);sys.path.insert(0,str(p/'game-v0.114.0/python'))
from sts2rl.config import TrainConfig
from sts2rl.solver_pool import SolverPool
import numpy as np
cfg=TrainConfig.from_args(['--config',str(p/'forestcraft-lesson-config.json')]);cfg.run_dir='/content/sv_rl/runs/collector'
pool=SolverPool(cfg,900);pool.refresh()
ids=set(pool.by_id);assert len(ids)==16
rng=np.random.default_rng(542604);picked=set()
for k in range(300):
 q=pool.sample(2,rng,k,archetypes=cfg.active_archetypes);assert q and q.get('next_encounter') and q['seed'].startswith('W')
 picked.add(q['cert'])
assert picked==ids and pool.sample(2,rng,501,archetypes=['beast','wood','machina','natura']) is None
print(json.dumps(dict(ids=sorted(ids),actual_samples=300)))
""")+"""
install_file(script,program.encode())
checked=subprocess.run([str(lab/'xla-env312/bin/python'),'-I',str(script),str(dest)],capture_output=True,timeout=60)
if checked.returncode:raise RuntimeError(checked.stderr.decode(errors='replace')[-1000:])
result=json.loads(checked.stdout)
assert result['ids']==sorted(r['id'] for r in rows)
rit=digest(dest/'game-v0.114.0/game/v0.114.0/mods/STS2-RitsuLib/compat/0.114.0/STS2-RitsuLib.Runtime.dll')
assert rit==ritsu and digest(dest/'game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll')==native
print(json.dumps(dict(boot=expected_boot,bundle=new,parent=parent,native=native,files=len(index),bank=bank_sha,
 device=s.st_dev,inode=s.st_ino,bytes=s.st_size,stock=result,probe=dict(ritsu=rit),at=time.time())))
"""
    admission=read(t/'arrow-release/tpu-admission.json')
    proof=json.loads(arrow.prev.m.remote(arrow.prev.m.name,arrow.prev.m.code(guest,parent=base['bundle'],new=candidate['bundle'],
        native=candidate['native'],ritsu=admission['native_mappings']['ritsu'],bank_sha=candidate['bank'],cfg_name=candidate['config_member'],
        expected={k:hashlib.sha256(v).hexdigest() for k,v in bodies.items()}),arrow.prev.overlay(bodies),timeout=160))
    record('tpu-preflight',proof);return proof
def check_prior():
    index=read(Path(base['directory'])/'file-hashes.json')
    old_proof=read(t/'arrow-release/tpu-preflight.json')
    programme=(t/'glade-lesson/stage_guest.py').read_text().split('def main(plan):')[0]+"""
tree=Path('/content/sv_rl/tpu-v6e1')/('standby-'+target[:12])
with tarfile.open(fileobj=sys.stdin.buffer,mode='r|gz') as tar:
 member=next(iter(tar));assert member.name=='index.json';index=json.loads(tar.extractfile(member).read())
verify_tree(tree,index)
assert len(index)==count and digest(tree/'forestcraft-lesson-config.json')==cfg
assert read(tree/'forestcraft-lesson-config.json')['solver_share']==0
print(json.dumps(dict(boot=expected_boot,files=len(index),bundle=target,native=native,probe=dict(ritsu=ritsu),at=time.time())))
"""
    body=arrow.prev.m.code(programme,target=base['bundle'],count=base['files'],cfg=base['config_sha'],
        native=old_proof['native'],ritsu=old_proof['probe']['ritsu'])
    return json.loads(arrow.prev.m.remote(arrow.prev.m.name,body,arrow.prev.overlay({'index.json':json.dumps(index).encode()}),timeout=130))
def cleanup():
    # This call is used only over the desktop's original Colab-managed connection, after the trial leaves service.
    programme="""
p=Path('/content/sv_rl/runs/collector/solver');labels=p/'labeled.jsonl';mark=p/('.forestcraft-pair-trial-'+bank[:12]+'.jsonl')
same=labels.is_file() and mark.is_file() and labels.samefile(mark)
restored=False;changed=False
if same:
 if sha(labels)==bank:labels.unlink();mark.unlink();restored=True
 else:changed=True
elif not labels.exists():
 if mark.is_file() and sha(mark)==bank:mark.unlink()
 restored=not mark.exists()
print(json.dumps(dict(boot=expected_boot,same=same,restored_absent=restored,external_changes_preserved=changed or labels.exists(),at=time.time())))
"""
    proof=json.loads(arrow.prev.m.remote(arrow.prev.m.name,arrow.prev.m.code(programme,bank=candidate['bank']),timeout=25))
    record('label-restoration',proof);return proof
