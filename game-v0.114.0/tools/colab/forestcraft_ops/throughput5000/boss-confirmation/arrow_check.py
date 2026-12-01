"""Compare true native actions and verify the queued second encounter to its own terminal result."""
import hashlib
import json
from pathlib import Path
import sys
import arrow_branches as b
d=b.here/'arrow-branches';candidate=d/'candidate/Sts2Headless.dll'
rows=[json.loads(l.split(' ',1)[1]) for l in (b.here/'search/engine_s0.log').open() if l.startswith('[stuck-detail]')]
def play(dll,record,restored,log,finish=False):
    from sts2env.protocol import ActionKind as A,TokenKind
    reset=json.loads(record['reset']);tape=list(reset['replay'])+record['actions'];spec=reset['spec']
    for k,a in enumerate(tape):
        if isinstance(a,dict):break
    before,reseed,branch=tape[:k],tape[k],tape[k+1:]
    track=hashlib.sha256();steps=0
    def read(env,req):
        nonlocal steps
        env._proc.send(req);raw=env._proc.recv();track.update(len(raw).to_bytes(4,'little'));track.update(raw);steps+=1
        return b.parse(raw)
    with b.Sts2Env(dll,labels=True,log=log) as env:
        vocab=env.vocab()
        req=dict(reset,replay=[],labels=True,obs_format=30);req.pop('snapshot')
        obs=read(env,req)
        for a in before:
            assert not obs.done and not obs.stuck and a<obs.num_actions
            obs=read(env,dict(op='step',action=a))
        if restored:
            env.snapshot(0)
            obs=read(env,dict(op='restore',slot=0,reseed=reseed['reseed'],keep_top=bool(reseed.get('keep_top'))))
        else:
            obs=read(env,dict(op='reseed',seed=reseed['reseed'],keep_top=bool(reseed.get('keep_top'))))
        for a in branch[:-1]:obs=read(env,dict(op='step',action=a))
        ending=branch[-1];assert 'ERADICATING_ARROW' in obs.labels[ending]
        state=dict(checksum=track.hexdigest(),frames=steps,bosses=list(map(int,obs.header[16:18])),wins=obs.combats_won,first_hp=obs.hp)
        obs=env.step(ending)
        state.update(stuck=obs.stuck,hp=obs.hp,stage=int(obs.header[23]),won=obs.combats_won,done=obs.done,
                     after_bosses=list(map(int,obs.header[16:18])),foes=[vocab[int(i[1])] for i,f in zip(obs.tok_ints,obs.tok_feats) if i[0]==TokenKind.CREATURE])
        if finish and not obs.stuck:
            for n in range(240):
                if obs.stuck or obs.done:break
                idx=next((i for i,c in enumerate(obs.cand_ints) if c[0] in (A.END_TURN,A.CONFIRM_SELECTION)),0)
                obs=env.step(idx)
            state['terminal']=dict(done=obs.done,stuck=obs.stuck,hp=obs.hp,win=obs.victory,stage=int(obs.header[23]),continuation_steps=n)
        return state
if __name__=='__main__':
    runs=d/'checked';runs.mkdir(exist_ok=True)
    with (runs/'stdout.log').open('a') as log:
        for i,record in enumerate(rows):
            for cloned in (False,True):
                dest=runs/f'{i:02}-{int(cloned)}.json'
                if dest.exists():continue
                a=play(b.dll,record,cloned,log);c=play(candidate,record,cloned,log,finish=True)
                dest.write_text(json.dumps(dict(original=a,candidate=c),indent=1))
                assert c['checksum']==a['checksum'] and a['stuck'] and not c['stuck'] and not c['done'] and c['stage']==1
                assert c['bosses']==c['after_bosses'] and c['won']==a['won']==c['wins']+1
                assert c['terminal']['done'] and c['terminal']['stage']==1 and not c['terminal']['stuck']
                if i==0 and not cloned:print(c,flush=True)
    all_cases=[json.loads(f.read_text()) for f in sorted(runs.glob('*.json'))]
    assert len(all_cases)==42
    proof=dict(native=b.sha(b.dll),candidate=b.sha(candidate),cases=len(rows),same_prefix_frames=sum(r['candidate']['frames'] for r in all_cases),
               renewed=sum(r['candidate']['stage']==1 for r in all_cases),terminal_wins=sum(r['candidate']['terminal']['win'] for r in all_cases),
               terminal_losses=sum(not r['candidate']['terminal']['win'] for r in all_cases),source=b.sha(b.here/'search/engine_s0.log'))
    (d/'candidate-verified.json').write_text(json.dumps(proof,indent=2)+'\n');print(proof)
