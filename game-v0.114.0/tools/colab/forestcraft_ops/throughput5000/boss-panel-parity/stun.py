"""Find real fully stunned and Aura-only boss hands by playing the game's Whistle card."""
import sys
from pathlib import Path
import numpy as np
from mysterian import A,K,Z,FORESTCRAFT_ID,FORESTCRAFT_INITIAL_4,Sts2Env,here,package,read,save,work

def hand(obs,vocab):
    ti,tf=obs.tok_ints,obs.tok_feats
    enemy=ti[:,2]==Z.ENEMY
    held=np.flatnonzero(enemy&(ti[:,0]==K.CARD))
    assert len(held)
    owner=int(ti[held[0],3])
    first=next(int(i) for i in np.flatnonzero(enemy&(ti[:,0]==K.OPTION)&(ti[:,3]==owner)) if tf[i,0]>=0)
    assert all(ti[i,3]==owner for i in held)
    return dict(summary=tf[first,:13].tolist(),owner=owner,hand=[
        dict(id=vocab[ti[i,1]],cost=int(tf[i,0]),scheduled=bool(tf[i,4]),number=int(tf[i,5]),damage=float(tf[i,8]),
             hits=float(tf[i,7]),is_stunned=bool(tf[i,14]),aura=bool(tf[i,15]),slot=int(tf[i,16])) for i in held])

def main():
    native=Path(sys.argv[1]);found={}
    builds=read(here/"exercise.json")["rows"]
    with (work/"stun.log").open("w") as log, Sts2Env(dll=native,log=log) as env:
        vocab=env.vocab()
        for n in range(3):
            for build in builds:
                setup=dict(character=FORESTCRAFT_ID,ascension=10,act=build["act"],seed="BOSS-STUN-"+str(n),
                      encounter=build["name"],shadowverse_bosses=True,archetypes=FORESTCRAFT_INITIAL_4,
                      max_hp=1500,hp=1500,deck=[dict(id="WHISTLE",upgrades=1)]*20)
                obs=env.reset_combat(setup)
                k=None;prefix=[]
                for _ in range(50):
                    if obs.done or obs.stuck or not obs.num_actions:break
                    initial=hand(obs,vocab)
                    seek_aura="fully_stunned" in found
                    if not seek_aura or (any(c["aura"] and c["scheduled"] for c in initial["hand"])
                                        and any(not c["aura"] for c in initial["hand"])):
                        k=next((idx for idx,(kind,src,dst,*_) in enumerate(obs.cand_ints) if kind==A.PLAY_CARD
                                and vocab[obs.tok_ints[src,1]]=="CARD.WHISTLE" and dst==initial["owner"]),None)
                        if k is not None:break
                    ends=np.flatnonzero(obs.cand_ints[:,0]==A.END_TURN)
                    choice=int(ends[0]) if len(ends) else 0
                    prefix.append(choice);obs=env.step(choice)
                if k is None:continue
                after=env.step(k)
                if after.done or after.stuck:continue
                changed=hand(after,vocab);stats=changed["summary"]
                if stats[10]!=1:continue
                cards=changed["hand"];normal=[c for c in cards if not c["aura"]]
                assert all(c["is_stunned"] and not c["scheduled"] and not c["damage"] and not c["hits"] for c in normal)
                assert [c["number"] for c in cards]==list(range(1,len(cards)+1))
                if not normal:continue
                if not stats[11]:
                    assert not stats[12] and normal==cards
                    case="fully_stunned"
                else:
                    active=[c for c in cards if c["aura"] and c["scheduled"] and not c["is_stunned"]]
                    if not active:continue
                    case="aura_only"
                if case not in found:
                    found[case]=dict(encounter=build["name"],seed=setup["seed"],act=setup["act"],prefix=prefix,action=k,
                                     initial=initial,after=changed)
                if len(found)==2:break
            if len(found)==2:break
    save(work/"stun.json",dict(cases=found,native=package.sha(native)))
    print({k:(v["encounter"],v["seed"],len(v["after"]["hand"])) for k,v in found.items()})
    assert len(found)==2

if __name__=="__main__":main()
