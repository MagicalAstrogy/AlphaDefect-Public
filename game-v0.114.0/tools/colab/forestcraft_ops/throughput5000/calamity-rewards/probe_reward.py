"""Follow the native reward and next map choice after Calamity finishes a defeated monster."""
import hashlib,json,os,sys
from pathlib import Path
project=Path(sys.argv[1]);dll=Path(sys.argv[2]);os.environ.update(STS2_DLL=str(dll),STS2_VOCAB=str(project/'engine/catalog/vocab.txt'),
    STS2_NO_DOWNSIDE_RELICS=str(project/'engine/catalog/no_downside_relics.txt'))
sys.path.insert(0,str(project/'python'))
from sts2env import Sts2Env,ActionKind as A,DecisionKind as D
case=json.load(sys.stdin);options={k:v for k,v in case['reset'].items() if k not in ('op','mode')}
with Sts2Env(dll,labels=True) as env:
    obs=env.reset_run(**options,replay=case['actions'][:-1]);win=obs.combats_won;last=case['actions'][-1]
    assert obs.hp==9 and obs.floor==15 and obs.cand_ints[last,0]==A.PLAY_CARD
    obs=env.step(last);first=obs.decision.name;assert first=='REWARDS' and obs.combats_won==win+1 and obs.hp==8 and not obs.done and not obs.stuck
    trail=[]
    for kind,label in ((A.TAKE_REWARD,'卡牌奖励'),(A.PICK_CARD_REWARD,'BATTLEDORE_WOODSMAIDEN'),(A.LEAVE,''),(A.MAP_MOVE,'RestSite')):
        index=next(i for i,row in enumerate(obs.cand_ints) if row[0]==kind and label in obs.labels[i])
        obs=env.step(index);assert not obs.done and not obs.stuck;trail.append(obs.decision.name)
    print(json.dumps(dict(seed=options['seed'],actions=len(case['actions']),native=hashlib.sha256(dll.read_bytes()).hexdigest(),
        first=first,follow=trail,final_floor=obs.floor,final_hp=obs.hp,combat_wins_delta=obs.combats_won-win)))
