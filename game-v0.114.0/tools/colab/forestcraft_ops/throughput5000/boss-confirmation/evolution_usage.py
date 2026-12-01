"""Measure legal and exercised manual evolution points in the frozen policy's native boss fights."""
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
t=here.parent
sys.path.insert(0,str(t/"pair-practice"))
from prepare import root,run,read,save,sha,tree


def main():
    reports=run/"performance_5000/learning-diagnostics/boss-potions"
    original=read(reports/"design.json")
    traces=reports/"pairs.jsonl"
    assert sha(traces)==read(reports/"result.json")["evidence"]
    rows=[json.loads(l) for l in traces.open()]
    split=read(reports.parent/"solver-practice-chains/split.json")
    tickets=run/"solver/act3-chain-training-tickets.json.gz"
    assert sha(tickets)==split["source"] and {r["id"] for r in rows}==set(split["training"])
    bank={r["id"]:r["spec"] for r in json.loads(gzip.decompress(tickets.read_bytes()))}
    release=read(t/"arrow-release/g4-release.json")
    img=tree("g4",release);game=img/"game-v0.114.0"
    dll=game/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    assert sha(dll)==original["native"]
    os.environ.update(STS2_GAME_DIR=str(game/"game/v0.114.0"),STS2_DOTNET=str(img/"dotnet/dotnet"),
                      STS2_VOCAB=str(game/"engine/catalog/vocab.txt"),STS2_NO_DOWNSIDE_RELICS=str(game/"engine/catalog/no_downside_relics.txt"),
                      DOTNET_EnableWriteXorExecute="0",DOTNET_TieredPGO="1",OPENBLAS_NUM_THREADS="1")
    sys.path.insert(0,str(game/"python"))
    import numpy as np
    from sts2env import ActionKind as A, Sts2Env,TokenKind,DecisionKind as D
    from sts2env.protocol import parse
    vocab=Path(os.environ["STS2_VOCAB"]).read_text().splitlines()
    events=[];counts=Counter();picked=Counter()
    with Sts2Env(dll) as env:
        for row in rows:
            spec=dict(bank[row["id"]],seed=row["seed"]);control=row["greedy"]
            env._proc.send(dict(op="reset",mode="combat",spec=spec,obs_format=30,privileged=False,loop_cut=True,stall_turns=25))
            o=parse(env._proc.recv());records=[]
            for number,chosen in enumerate(control["actions"]):
                assert not o.done and not o.stuck and 0<=chosen<o.num_actions
                stage=int(bool(o.header[23]))
                if stage==len(records):
                    records.append(dict(stage=stage,first=None,last=None,manual=[],offered_frames=0,
                                        prior_available_names=set(),first_available=None))
                r=records[stage]
                if o.in_combat:
                    mask=(o.tok_ints[:,0]==TokenKind.COMBAT_STAT)&(o.tok_feats[:,0]==5)
                    assert np.sum(mask)==1
                    vals=o.tok_feats[mask][0]
                    points=list(map(int,vals[1:4]))
                    if r["first"] is None:r["first"]=points
                    r["last"]=points
                    available=np.flatnonzero(np.isin(o.cand_ints[:,0],[A.EVOLVE_CARD,A.SUPER_EVOLVE_CARD]))
                    if len(available):
                        r["offered_frames"]+=1
                        if r["first_available"] is None:r["first_available"]=number
                        for ix in available:
                            src=o.cand_ints[ix,1]
                            r["prior_available_names"].add(vocab[o.tok_ints[src,1]])
                    if chosen in available:
                        name=vocab[o.tok_ints[o.cand_ints[chosen,1],1]]
                        r["manual"].append(dict(step=number,name=name,kind=A(o.cand_ints[chosen,0]).name,before=points))
                        picked[name]+=1
                o=env.step(chosen)
            assert (bool(o.done and not o.stuck),o.stuck,o.hp)==(control["finished"],control["stuck"],control["final_hp"])
            for i,r in enumerate(records):
                r["prior_available_names"]=sorted(r["prior_available_names"])
                r["boss"]=spec["encounter"] if i==0 else spec["next_encounter"].removeprefix("ENCOUNTER.")
                r["won"]=(i+1<len(records)) or control["win"];r["stuck"]=o.stuck and i+1==len(records)
                unused=sum(r["last"][:2])>0
                counts["fights"]+=1
                if r["stuck"]:counts["stuck"]+=1
                else:
                    k="won" if r["won"] else "lost";counts[k]+=1
                    counts[k+"_unspent"]+=unused
                    counts[k+"_unspent_and_previously_offered"]+=bool(unused and r["offered_frames"])
                    counts[k+"_never_acted_and_previously_offered"]+=bool(not r["manual"] and r["offered_frames"])
            events.append(dict(id=row["id"],seed=row["seed"],fights=records))
    data=reports/"evolution-fights.json.gz"
    data.write_bytes(gzip.compress(json.dumps(events,separators=(",",":")).encode(),mtime=0))
    save(reports/"evolution-usage.json",dict(native=original["native"],policy=original["policy"],episodes=len(rows),actions=sum(len(r["greedy"]["actions"]) for r in rows),
         source=sha(traces),events=sha(data),counts=counts,manual_targets=dict(picked.most_common())))


if __name__=="__main__":main()
