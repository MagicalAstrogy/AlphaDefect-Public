"""Exercise Mysterian hand ownership and actual stunned/Aura-only card intentions."""
import hashlib
import json
import os
from pathlib import Path
import sys

PREFIX = "SHADOWVERSEBYDMOD_ENCOUNTER_DOWNFALL_"

def setup(encounter, act, seed, card, count):
    from sts2rl.archetypes import FORESTCRAFT_ID, FORESTCRAFT_INITIAL_4
    return dict(character=FORESTCRAFT_ID,archetypes=FORESTCRAFT_INITIAL_4,ascension=10,act=act,
                encounter=PREFIX+encounter+"_ENCOUNTER",seed=seed,shadowverse_bosses=True,hp=1500,max_hp=1500,
                deck=[dict(id=card,upgrades=1)]*count)

def panel(obs):
    import numpy as np
    from sts2env.protocol import TokenKind as K, Zone as Z
    ti,tf=obs.tok_ints,obs.tok_feats
    enemy=ti[:,2]==Z.ENEMY
    held=np.flatnonzero(enemy&(ti[:,0]==K.CARD))
    assert len(held)>0
    owner=int(ti[held[0],3])
    assert ti[owner,0]==K.CREATURE and tf[owner,3]>0 and np.all(ti[held,3]==owner)
    summaries=np.flatnonzero(enemy&(ti[:,0]==K.OPTION)&(ti[:,3]==owner)&(tf[:,0]>=0))
    assert len(summaries)==1
    assert tf[held,5].astype(int).tolist()==list(range(1,len(held)+1))
    assert all(a<b for a,b in zip(tf[held,16],tf[held[1:],16]))
    return held,owner,tf[summaries[0]]

def mysterian(env, vocab):
    import numpy as np
    from sts2env.protocol import TokenKind as K, Zone as Z, ActionKind as A
    data=[]
    for preferred in ("RUNE_MYSTERIAN","MYSTERIAN_GREA"):
        obs=env.reset_combat(setup("RUNE_MYSTERIAN",2,"MYSTERIAN-BODY-PAIR","PERFECTED_STRIKE",80))
        survivors=[];fusion=False;frames=[]
        for step in range(40):
            if obs.done:break
            assert not obs.stuck and obs.num_actions
            ti,tf,ci=obs.tok_ints,obs.tok_feats,obs.cand_ints
            cr=np.flatnonzero((ti[:,0]==K.CREATURE)&(ti[:,2]==Z.ENEMY))
            ids={int(i):vocab[ti[i,1]].split("DOWNFALL_")[-1] for i in cr}
            held,owner,summary=panel(obs)
            alive=[ids[int(i)] for i in cr if tf[i,3]>0]
            if len(cr)==2 and len(alive)==1:
                assert alive[0]!=preferred and ids[owner]==alive[0]
                survivors.append(len(held))
            fusion |= alive==["RUNE_MYSTERIAN_FUSION"]
            frames.append([alive,ids[owner],ti[held,1].tolist(),tf[held,5].tolist(),float(summary[12])])
            attacks=[int(i) for i in np.flatnonzero(ci[:,0]==A.PLAY_CARD) if int(ci[i,2]) in ids]
            assert all(tf[ci[i,2],4]>0 for i in attacks)
            pick=next((i for i in attacks if ids[int(ci[i,2])]==preferred),None)
            ends=np.flatnonzero(ci[:,0]==A.END_TURN)
            if pick is not None:
                action=pick
            elif len(alive)==1 and attacks:
                action=attacks[0]
            else:
                action=int(ends[0]) if len(ends) else 0
            obs=env.step(action)
        assert survivors and fusion and obs.done and not obs.stuck, (preferred,survivors,fusion,obs.decision.name,obs.hp)
        data.append(dict(first=preferred,survivor_decisions=len(survivors),visible_cards=survivors,frames=frames,
                         victory=bool(obs.victory),final_hp=int(obs.hp)))
    return data

def stun_cases(env, vocab):
    import numpy as np
    from sts2env.protocol import ActionKind as A
    result=[]
    for name,act in (("DRAGON_NINE",0),("DRAGON_RAMP",2)):
        obs=env.reset_combat(setup(name,act,"BOSS-STUN-0","WHISTLE",20))
        # The 1.6.8 action indices differ from the older scripted opening.
        # Wait for the visible aura, then play the same stun against the owner.
        for _ in range(30):
            assert not obs.done and not obs.stuck
            held,owner,_=panel(obs)
            index=next((i for i,(kind,src,dst,*_) in enumerate(obs.cand_ints) if kind==A.PLAY_CARD
                        and dst==owner and vocab[obs.tok_ints[src,1]]=="CARD.WHISTLE"),None)
            if index is not None and (name=="DRAGON_NINE" or np.any(obs.tok_feats[held,15]>0)):
                break
            end=next((i for i,kind in enumerate(obs.cand_ints[:,0]) if kind==A.END_TURN),None)
            if end is None:
                kind,src=obs.cand_ints[0,:2]
                assert kind==A.SELECT_CARD and vocab[obs.tok_ints[src,1]]=="CARD.WHISTLE"
            obs=env.step(end if end is not None else 0)
        else:
            raise AssertionError(f"No playable Whistle for {name}")
        obs=env.step(index);held,_,stats=panel(obs);tf=obs.tok_feats[held]
        assert stats[10]==1
        aura=tf[:,15]>0;frozen=tf[~aura]
        assert len(frozen)>0 and np.all(frozen[:,14]==1) and np.all(frozen[:,4]==0) and np.all(frozen[:,7:14]==0)
        if name=="DRAGON_NINE":
            assert not aura.any() and stats[11]==0 and stats[12]==0
        else:
            assert stats[11]==1 and stats[12]==12
            assert np.any((tf[:,4]>0)&aura) and np.all(tf[aura,14]==0) and tf[aura,8].sum()==12
        result.append(dict(encounter=name,cards=obs.tok_ints[held,1].tolist(),cost=tf[:,0].tolist(),
                           order=tf[:,5].tolist(),aura=aura.tolist(),stunned=tf[:,14].tolist(),damage=float(stats[12])))
    return result

if __name__=="__main__":
    sys.path.insert(0,str(Path(sys.argv[1])/"python"))
    from sts2env import Sts2Env
    with Sts2Env() as env:
        vocab=env.vocab()
        pair=mysterian(env,vocab)
        stun=stun_cases(env,vocab)
    buf=json.dumps([pair,stun],sort_keys=True,separators=(",",":")).encode()
    with Path(os.environ["STS2_DLL"]).open("rb") as f:native=hashlib.file_digest(f,"sha256").hexdigest()
    print(json.dumps(dict(native=native,visible_sha=hashlib.sha256(buf).hexdigest(),
        survivor_decisions=[case["survivor_decisions"] for case in pair],
        stun_damage=[case["damage"] for case in stun])))
