"""Record the native requests of a frozen on-policy actor for reproducible CPU profiles."""
import collections
import gzip
import hashlib
import json
import os
import sys
import threading
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

work=Path(__file__).resolve().parent
campaign=PROJECT_ROOT / "python/runs/forestcraft_colab"
release=work.parent/'optimized-v2/extracted'
game=release/'game-v0.114.0'
dest=work/'actor-fixtures'
dest.mkdir(exist_ok=True)
assert not (dest/'manifest.json').exists()
ref=work.parent/'hardware/frozen-reference'
os.environ.update(STS2_DOTNET=str(release/'dotnet/dotnet'),STS2_GAME_DIR=str(game/'game/v0.114.0'),STS2_VOCAB=str(game/'engine/catalog/vocab.txt'),
                  STS2_NO_DOWNSIDE_RELICS=str(game/'engine/catalog/no_downside_relics.txt'),STS2_TIMING='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
sys.path.insert(0,str(game/'python'))
from sts2env.env import _Process
from sts2env.protocol import parse
from sts2rl.actor import run_actor
from sts2rl.config import TrainConfig
from sts2rl.archetypes import FORESTCRAFT_ID
import torch
torch.manual_seed(98971)
original_init,original_send,original_recv=_Process.__init__,_Process.send,_Process.recv
streams={};pending={};logs={};files={};modes={};steps=collections.Counter();resets=collections.Counter();episodes=collections.Counter()
stop=threading.Event()
def init(self,dll,log,engine='csharp'):
    slot=len(files);files[self]=slot
    logs[self]=(dest/f'slot-{slot}.stderr').open('wb')
    original_init(self,dll,logs[self],engine)
    streams[self]=gzip.open(dest/f'slot-{slot}.jsonl.gz','wt',encoding='utf8',compresslevel=2)
def send(self,req):
    if req.get('op')!='close':pending[self]=req
    return original_send(self,req)
def recv(self):
    raw=original_recv(self);req=pending.pop(self);slot=files[self]
    if req['op']=='reset':modes[self]=req['mode'];resets[(slot,req['mode'])]+=1
    if req['op'] in ('step','reset'):
        obs=parse(raw);assert int(obs.header[0])==30 and not obs.stuck,(slot,req['op'])
        if req['op']=='step':steps[(slot,modes[self])]+=1
        if obs.done:episodes[(slot,modes[self])]+=1
    streams[self].write(json.dumps([req,hashlib.sha256(raw).hexdigest(),len(raw)],separators=(',',':'))+'\n')
    return raw
_Process.__init__,_Process.send,_Process.recv=init,send,recv
counts=collections.Counter()
class Sink:
    def put(self,item,**_):
        kind,rank,data=item
        if kind=='error':raise RuntimeError(data)
        if kind=='traj':
            counts[data['mode']]+=int(data['len'])
            assert (data['ragged'].header[:,0]==30).all()
            if sum(counts.values())>=4500:stop.set()
    def cancel_join_thread(self):pass
cfg=TrainConfig.from_args(['--config',str(campaign/'config.json'),'--run-dir',str(dest)])
cfg.actors=1;cfg.envs_per_actor=6;cfg.actor_threads=2;cfg.actor_device='cpu';cfg.room_log=0
assert cfg.character==FORESTCRAFT_ID and cfg.run_fraction==.5 and cfg.full_card_pool and cfg.nostalgic_cards and cfg.rolling_archetypes
(dest/'archetypes_state.json').write_bytes((ref/'course.json').read_bytes())
try:
    run_actor(700,cfg,str(ref/'actor.pt'),Sink(),stop)
finally:
    for handle in [*streams.values(),*logs.values()]:handle.close()
def pack(c):return {str(k):v for k,v in c.items()}
assert len(files)==6 and set(modes.values())=={'run','combat'} and sum(counts.values())>=4500
v=dict(policy_version=1784,weights_sha256=hashlib.sha256((ref/'actor.pt').read_bytes()).hexdigest(),source_rows=pack(counts),
       req_steps=pack(steps),resets=pack(resets),completed=pack(episodes),slots=len(files))
(dest/'manifest.json').write_text(json.dumps(v,indent=2)+'\n');print(v,flush=True)
