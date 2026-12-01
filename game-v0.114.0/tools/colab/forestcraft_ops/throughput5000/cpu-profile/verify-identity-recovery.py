import hashlib,json,os,subprocess,sys,tempfile,time
from pathlib import Path

TRAINING_PYTHON = os.path.expanduser(os.environ.get("FORESTCRAFT_PYTHON") or sys.executable)

d=Path(__file__).resolve().parent;w=d.parent;c=w.parent;r=c/'recover-primary'
sys.path.insert(0,str(c/'ritsu-06161'));from stage import root,remote,save
mirror=root/'python/runs/forestcraft_colab'
final_room=os.environ.get('FORESTCRAFT_ENGINE_RELEASE')=='final-room'
if final_room:d=w/'native-final-room'
out=mirror/'performance_5000'/('native-final-room' if final_room else 'native-identity')
def read(p):return json.loads(p.read_text())
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
release=read(d/('release' if final_room else 'release-identity')/'manifest.json');name='native-'+release['bundle'][:12];stage='throughput5000/'+name
while not (out/'switch.json').exists():
 if 'Traceback' in (d/('primary.log' if final_room else 'identity-primary.log')).read_text():raise RuntimeError('Inspect canonical handoff')
 time.sleep(15)
sw=read(out/'switch.json')
while read(c/'remote_status.json').get('version',0)<sw['version']+5:time.sleep(12)
localpy=TRAINING_PYTHON
environment=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
for _ in range(3):
 subprocess.run(['python3',str(root/'tools/colab/sync_forestcraft.py'),'--control-socket',str(c/'sv-elf.sock'),'--force-checkpoint'],env=environment,check=True)
 p=mirror/'native_updates'/name
 assert read(p/'switch.json')==sw and sw['release']==read(p/'manifest.json')['bundle']
 subprocess.run([localpy,str(c/'freeze-recovery.py')],env=environment,check=True)
 identity=read(mirror.parent/'.forestcraft_recovery/current/recovery.json')
 if identity['runtime_release']==release['bundle'] and identity['version']>=sw['version']+5:break
 time.sleep(20)
else:raise RuntimeError('Verified post-switch checkpoint not yet mirrored')
subprocess.run(['python3',str(r/'prepare.py')],env=environment,check=True)
idx=read(r/'index.json');assert idx['runtime_stage']==stage and idx['archive_sha256']==release['bundle']
archive=c/stage/idx['runtime_archive'];profile=read(r/('profile-'+name+'.json'))
probe=r"""
import json,os,sys
from pathlib import Path
b=Path('/content/sv_rl');pid=int((b/'forestcraft-job.pid').read_text());p=Path('/proc')/str(pid)
argv=[os.fsdecode(a) for a in (p/'cmdline').read_bytes().split(bytes(1)) if a];argv[0]=os.readlink(p/'exe')
env=dict(os.fsdecode(v).split('=',1) for v in (p/'environ').read_bytes().split(bytes(1)) if b'=' in v)
print(json.dumps(dict(argv=argv,env={k:env.get(k) for k in keys},pid=pid)))
"""
actual=json.loads(remote('sv-elf','keys='+repr(list(profile['env']))+'\n'+probe,timeout=32))
assert actual['argv']==profile['argv'] and actual['env']==profile['env'] and actual['pid']==sw['new_pid']
with tempfile.TemporaryDirectory(prefix='identity-cold-',dir=d) as tmp:
 target=Path(tmp)/'campaign';subprocess.run(['python3',str(r/'restore_tree.py'),str(r/'index.json'),str(archive),str(r/'state.tar'),str(target)],env=environment,check=True)
 active=target/stage;restore=read(target/'recovery/restored.json')
 assert digest(active/'ppo-audit.py')==digest(w/'per-rank-audit.py')
 entry=next(a for a in profile['argv'] if a.endswith('/train_defect.py'))
 def local(path):return target/Path(path).relative_to('/content/sv_rl')
 e=dict(environment,STS2_DOTNET=str(local(profile['env']['STS2_DOTNET'])),STS2_GAME_DIR=str(local(profile['env']['STS2_GAME_DIR'])),STS2_VOCAB=str(local(profile['env']['STS2_VOCAB'])),STS2_NO_DOWNSIDE_RELICS=str(local(profile['env']['STS2_NO_DOWNSIDE_RELICS'])))
 code=r"""
import json,sys,torch
from pathlib import Path
p,run,cfg=map(Path,sys.argv[1:]);sys.path.insert(0,str(p))
from sts2rl.config import TrainConfig
from sts2rl.model import PolicyValueNet
from sts2env import Sts2Env
from sts2rl.archetypes import FORESTCRAFT_ID,FORESTCRAFT_INITIAL_4
ck=torch.load(run/'latest.pt',map_location='cpu',mmap=True,weights_only=False)
cfg=TrainConfig.from_args(['--config',str(cfg)]);net=PolicyValueNet(cfg.model);net.load_state_dict(ck['state'],strict=True)
assert ck['opt']['state'] and ck['muon']['buf'] and ck['ema'] and cfg.full_card_pool and cfg.nostalgic_cards and cfg.rolling_archetypes
course=json.loads((run/'archetypes_state.json').read_text())
with Sts2Env() as env:
 obs=env.reset_run(FORESTCRAFT_ID,10,'COLD-IDENTITY',archetypes=course['focus'],oracle=True)
 frames=0
 while frames<13 and not obs.stuck and not obs.done and obs.num_actions>0:
  assert obs.header[0]==30
  obs=env.step(0);frames+=1
 assert frames==13 and not obs.stuck
print(json.dumps(dict(version=ck['version'],steps=ck['total_steps'],model=len(ck['state']),adam=len(ck['opt']['state']),muon=len(ck['muon']['buf']),ema=len(ck['ema']),epoch=course['epoch'],v30_frames=frames)))
"""
 proc=subprocess.run([localpy,'-I','-c',code,str(local(entry).parent),str(target/'runs/forestcraft'),str(target/'memory-update/train-config.json')],env=e,capture_output=True,timeout=150)
 if proc.returncode:raise RuntimeError(proc.stderr.decode(errors='replace')[-900:])
 verified=json.loads(proc.stdout.decode().splitlines()[-1])
 assert verified['version']==idx['version'] and verified['steps']==idx['total_steps']
 verified.update(release=idx['archive_sha256'],checkpoint=idx['checkpoint_sha256'],verified_files=restore['runtime']['files'],profile_matches_running_learner=True)
 save(out/'cold-recovery.json',verified);print(verified,flush=True)
