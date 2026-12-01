"""Check the native reward screen and card/map continuation after an identical 172-action prefix."""
import hashlib,json,os,sys
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[6]
).expanduser().resolve()

here=Path(__file__).resolve().parent;t=here.parents[1];spec=json.loads((t/'checkpoint-io/g4-release.json').read_text());image=Path(spec['directory'])/'extracted';game=image/'game-v0.114.0'
root=PROJECT_ROOT;case=json.loads((root/'python/tests/fixtures/forestcraft_calamity_rewards.json').read_text())
os.environ.update(STS2_DOTNET=str(image/'dotnet/dotnet'),STS2_GAME_DIR=str(game/'game/v0.114.0'),STS2_VOCAB=str(game/'engine/catalog/vocab.txt'),
                  STS2_NO_DOWNSIDE_RELICS=str(game/'engine/catalog/no_downside_relics.txt'),DOTNET_EnableWriteXorExecute='0',DOTNET_TieredPGO='1')
sys.path.insert(0,str(game/'python'))
from sts2env import Sts2Env
from sts2env.protocol import parse,ActionKind as A,DecisionKind as D
def trial(dll,arm):
    trace=hashlib.sha256()
    with (here/(arm+'.log')).open('wb') as log,Sts2Env(dll,labels=True,log=log) as e:
        p=e._proc;p.send(dict(case['reset'],labels=True));o=parse(p.recv())
        for n,a in enumerate(case['actions']):
            assert not o.stuck and not o.done and 0<=a<o.num_actions
            for k in ('header','tok_ints','tok_feats','tok_priv','cand_ints','cand_feats'):trace.update(getattr(o,k).tobytes())
            trace.update(json.dumps(o.labels,ensure_ascii=False).encode())
            if n+1==len(case['actions']):
                assert o.floor==15 and o.hp==9 and o.decision==D.COMBAT and o.cand_ints[a,0]==A.PLAY_CARD
                prior=o.combats_won
            o=e.step(a)
        after=dict(decision=o.decision.name,combats_won=o.combats_won,hp=o.hp,gold=o.gold if hasattr(o,'gold') else int(o.header[10]),floor=o.floor,
                   won_this_action=o.combats_won-prior,done=bool(o.done),stuck=bool(o.stuck),labels=o.labels)
        trail=[]
        if arm=='candidate':
            assert not o.stuck and not o.done and o.combats_won==prior+1 and o.decision==D.REWARDS and o.hp==8
            for wanted,text in [(A.TAKE_REWARD,'卡牌奖励'),(A.PICK_CARD_REWARD,''),(A.LEAVE,''),(A.MAP_MOVE,'')]:
                if wanted==A.LEAVE and o.decision==D.MAP:continue
                matches=[j for j,row in enumerate(o.cand_ints) if row[0]==wanted and text in o.labels[j]]
                assert matches,(wanted,o.decision,o.labels)
                a=matches[0];label=o.labels[a];o=e.step(a)
                trail.append(dict(action=A(wanted).name,label=label,decision=o.decision.name,hp=o.hp,floor=o.floor,stuck=bool(o.stuck),done=bool(o.done),labels=o.labels))
            assert not o.done and not o.stuck and o.floor>after['floor']
        else:assert o.stuck and not o.done and o.combats_won==prior+1
    return dict(dll=hashlib.sha256(dll.read_bytes()).hexdigest(),prefix=trace.hexdigest(),actions=len(case['actions']),after=after,trail=trail)
old=trial(game/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll','incumbent')
new=trial(here/'published/Sts2Headless.dll','candidate')
assert old['prefix']==new['prefix'] and old['dll']==spec['native']
out=dict(seed=case['reset']['seed'],incumbent=old,candidate=new);(here/'matched.json').write_text(json.dumps(out,indent=2,ensure_ascii=False))
print(json.dumps(out,ensure_ascii=False))
