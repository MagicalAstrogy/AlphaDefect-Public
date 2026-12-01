"""Play actual single-target cards against both Mysterian bodies and read the displayed hand after each hit."""
import json
import os
from pathlib import Path
import sys

work=Path(__file__).resolve().parent
sys.path.insert(0,str(work.parent/"shadowverse-bosses"))
from package_course import package,here,read,save,run
spec=read(here/"g4-release.json")
image=package.tree("g4",spec)
p=image/"game-v0.114.0"
os.environ.update(STS2_DOTNET=str(image/"dotnet/dotnet"),STS2_GAME_DIR=str(p/"game/v0.114.0"),
                  STS2_VOCAB=str(p/"engine/catalog/vocab.txt"),DOTNET_EnableWriteXorExecute="0",DOTNET_TieredPGO="1")
sys.path.insert(0,str(p/"python"))
import numpy as np
from sts2env import Sts2Env
from sts2env.protocol import TokenKind as K,Zone as Z,ActionKind as A
from sts2rl.archetypes import FORESTCRAFT_ID,FORESTCRAFT_INITIAL_4

def main():
    native = Path(sys.argv[1]) if len(sys.argv)>1 else p/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    report=sys.argv[2] if len(sys.argv)>2 else "before"
    results=[]
    with (work/(report+".log")).open("w") as log, Sts2Env(dll=native,log=log) as env:
        vocab=env.vocab()
        for first in ("ANNE","GREA"):
            obs=env.reset_combat(dict(character=FORESTCRAFT_ID,ascension=10,act=2,seed="MYSTERIAN-BODY-PAIR",
                     encounter="SHADOWVERSEBYDMOD_ENCOUNTER_DOWNFALL_RUNE_MYSTERIAN_ENCOUNTER",shadowverse_bosses=True,
                     archetypes=FORESTCRAFT_INITIAL_4,max_hp=1500,hp=1500,deck=[dict(id="PERFECTED_STRIKE",upgrades=1)]*80))
            tape=[];positions=[]
            for step in range(80):
                ti,tf,ci=obs.tok_ints,obs.tok_feats,obs.cand_ints
                enemy=ti[:,2]==Z.ENEMY
                creatures=np.flatnonzero(enemy&(ti[:,0]==K.CREATURE))
                mask=enemy&(ti[:,0]==K.CARD)
                names={int(i):vocab[ti[i,1]].split("DOWNFALL_")[-1] for i in creatures}
                lengths={name:[int(tf[i,0]),int(tf[i,1]),int(tf[i,3])] for i,name in names.items()}
                positions.append(dict(step=step,enemies=lengths,hand=int(mask.sum()),
                    hand_owners=sorted({names.get(int(j),'unbound') for j in ti[mask,3]}),done=obs.done,stuck=obs.stuck))
                if obs.done or obs.stuck or not obs.num_actions:break
                preferred="RUNE_MYSTERIAN" if first=="ANNE" else "MYSTERIAN_GREA"
                attacks=np.flatnonzero(ci[:,0]==A.PLAY_CARD)
                targeted=[int(i) for i in attacks if int(ci[i,2]) in names]
                best=next((i for i in targeted if names[int(ci[i,2])]==preferred),None)
                if best is None:
                    ends=np.flatnonzero(ci[:,0]==A.END_TURN)
                    best=targeted[0] if targeted else int(ends[0]) if len(ends) else 0
                tape.append(best);obs=env.step(best)
            results.append(dict(first=first,actions=tape,positions=positions))
    save(work/(report+".json"),dict(native=package.sha(native),battles=results))
    for r in results:
        distinctive=[]
        for row in r["positions"]:
            key=(tuple((n,v[2]) for n,v in row["enemies"].items()),row["hand"]>0,row["stuck"])
            if not distinctive or distinctive[-1][0]!=key:distinctive.append((key,row["step"]))
        print(r["first"],distinctive,flush=True)

if __name__=="__main__":main()
