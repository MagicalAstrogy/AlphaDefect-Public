"""Check every pre-fault frame and follow the real first-boss reward flow into the next act."""
import contextlib,hashlib,json,os,sys,time
from pathlib import Path
w=Path(__file__).resolve().parent;u=w.parent/"tpu-v6e1";pkg=u/"pipeline-release/verified/9f93ac9291e6";g=pkg/"game-v0.114.0"
os.environ.update(STS2_DOTNET=str(pkg/"dotnet/dotnet"),STS2_GAME_DIR=str(g/"game/v0.114.0"),STS2_VOCAB=str(g/"engine/catalog/vocab.txt"),STS2_NO_DOWNSIDE_RELICS=str(g/"engine/catalog/no_downside_relics.txt"))
sys.path.insert(0,str(g/"python"))
from sts2env import Sts2Env
from sts2env.protocol import parse,ActionKind as A,DecisionKind as D
def summary(o):return dict(kind=o.decision.name,floor=o.floor,act=o.act,hp=o.hp,gold=o.gold,won=o.combats_won,terminal=o.done,victory=o.victory,stuck=o.stuck,labels=o.labels[:12])
def main():
 case=json.loads((w/"incident.json").read_text());old=g/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll";new=w/"published/Sts2Headless.dll";report=dict(seed=case["req"]["seed"],version=8078,prefix=0,baseline=hashlib.sha256(old.read_bytes()).hexdigest(),candidate=hashlib.sha256(new.read_bytes()).hexdigest(),follow=[])
 with contextlib.ExitStack() as stack:
  envs=[stack.enter_context(Sts2Env(dll,labels=True,log=stack.enter_context((w/f"{who}.log").open("wb")))) for dll,who in [(old,"baseline"),(new,"candidate")]]
  start=dict(case["req"],labels=True)
  for e in envs:e._proc.send(start)
  raw=[e._proc.recv() for e in envs]
  for n,a in enumerate(case["actions"]):
   assert raw[0]==raw[1],n
   before=parse(raw[0]);assert not before.stuck and 0<=a<before.num_actions
   report["prefix"]+=1
   for e in envs:e._proc.send(dict(op="step",action=a))
   raw=[e._proc.recv() for e in envs]
  a,b=map(parse,raw);report.update(before=summary(before),original=summary(a),repaired=summary(b))
  print("Final action",report["prefix"],"old",a.decision.name,"candidate",b.decision.name,"won",before.combats_won,b.combats_won,flush=True)
  def save():
   report["at"]=time.time();p=w/"case-result.json";tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(report,indent=2,ensure_ascii=False));tmp.replace(p)
  save()
  assert a.stuck and not a.in_combat and a.combats_won==before.combats_won+1 and b.combats_won==a.combats_won
  assert not b.done and not b.stuck and b.decision==D.REWARDS
  for _ in range(18):
   if b.act>0:break
   if b.decision==D.REWARDS:
    card=next((i for i in range(b.num_actions) if b.cand_ints[i,0]==A.TAKE_REWARD and "卡牌奖励" in b.labels[i]),None)
    act=card if card is not None else next(i for i in range(b.num_actions) if b.cand_ints[i,0]==A.LEAVE)
   elif b.decision==D.CARD_REWARD:act=next(i for i in range(b.num_actions) if b.cand_ints[i,0]==A.PICK_CARD_REWARD)
   else:act=0
   b=envs[1].step(act);report["follow"].append(summary(b));assert not b.stuck and not b.done
  save();assert b.act==1
 print("Act 2 reached",b.floor,b.decision.name,flush=True)
if __name__=="__main__":main()
