"""Replay each logged native search fault from the recorded world and tape, with and without a snapshot."""
import collections
import hashlib
import json
import os
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
root = here.parent
release = json.loads((root/'macro-cuts/g4-release.json').read_text())
image = Path(release['directory'])/'extracted'
game = image/'game-v0.114.0'
dll = game/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'
os.environ.update(STS2_DOTNET=str(image/'dotnet/dotnet'), STS2_GAME_DIR=str(game/'game/v0.114.0'),
                  STS2_VOCAB=str(game/'engine/catalog/vocab.txt'), OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
sys.path.insert(0,str(game/'python'))
from sts2env.env import Sts2Env
from sts2env.protocol import TokenKind, parse
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def send(env,req):
    env._proc.send(req)
    return parse(env._proc.recv())
def brief(o):
    return dict(done=o.done,win=o.victory,stuck=o.stuck,hp=o.hp,step=o.steps,act=o.act,stage=int(o.header[23]),
                creatures=[dict(name=vocab[int(i[1])],features=f[:12].tolist()) for i,f in zip(o.tok_ints,o.tok_feats)
                           if int(i[0])==TokenKind.CREATURE])
def replay(env,rec,clone):
    reset = json.loads(rec['reset'])
    bias = list(reset['replay'])
    tape = list(rec['actions'])
    br = next(k for k,a in enumerate(tape) if isinstance(a,dict))
    root_tape = bias+tape[:br]
    req = dict(reset, labels=True,replay=root_tape,obs_format=30)
    req.pop('snapshot',None)
    if clone:req['snapshot']=0
    o=send(env,req)
    res=tape[br]; change=dict(reseed=res['reseed'],keep_top=bool(res.get('keep_top')))
    if clone:o=send(env,dict(op='restore',slot=0,**change))
    else:o=send(env,dict(op='reseed',seed=change['reseed'],keep_top=change['keep_top']))
    track=[]
    for a in tape[br+1:]:
        if o.done or o.stuck or not 0<=a<o.num_actions:break
        row=dict(action=a,label=o.labels[a],before=brief(o))
        o=env.step(a)
        row['after']=brief(o);track.append(row)
    return dict(root_steps=len(root_tape),seed=change['reseed'],steps=track,reproduced=bool(o.stuck),complete=len(track)==len(tape)-br-1)
if __name__=='__main__':
    assert sha(dll)==release['native']
    directory=here/'arrow-branches';directory.mkdir(exist_ok=True)
    source=here/'search/engine_s0.log'
    rows=[json.loads(l.split(' ',1)[1]) for l in source.open() if l.startswith('[stuck-detail]')]
    assert len(rows)==21 and all('EradicatingArrow.OnPlay' in r['context'] for r in rows)
    with (directory/'replay.log').open('w') as log:
        for clone in (False,True):
            mode='restored' if clone else 'fresh'
            with Sts2Env(dll,labels=True,log=log) as env:
                vocab=env.vocab()
                for i,r in enumerate(rows):
                    record=replay(env,r,clone)
                    (directory/f'{mode}-{i:02}.json').write_text(json.dumps(record,ensure_ascii=False,indent=1))
    output={}
    for mode in ('fresh','restored'):
        recs=[json.loads(p.read_text()) for p in sorted(directory.glob(mode+'-*.json'))]
        assert len(recs)==len(rows)
        output[mode]=dict(cases=len(recs),completed=sum(r['complete'] for r in recs),stuck=sum(r['reproduced'] for r in recs),
            final_actions=dict(collections.Counter(r['steps'][-1]['label'] for r in recs if r['steps'])))
    record=dict(source_sha=sha(source),native=sha(dll),results=output)
    (directory/'result.json').write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n')
    print(output)
