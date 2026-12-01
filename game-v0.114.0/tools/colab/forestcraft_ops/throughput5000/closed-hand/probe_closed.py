"""Check the real rewards and second boss after the first fight has closed."""
import hashlib
import json
import os
from pathlib import Path
import sys

project,dll=map(Path,sys.argv[1:3])
os.environ.update(STS2_VOCAB=str(project/"engine/catalog/vocab.txt"),
                  STS2_NO_DOWNSIDE_RELICS=str(project/"engine/catalog/no_downside_relics.txt"))
sys.path.insert(0,str(project/"python"))
from sts2env import Sts2Env,ActionKind as A,DecisionKind as D

cases=json.load(sys.stdin)
with Sts2Env(dll) as env:
    chain=cases["chain"]
    o=env.reset_combat(chain["spec"])
    wins=o.combats_won;bosses=tuple(o.header[16:18])
    for a in chain["actions"]:o=env.step(a)
    assert o.decision==D.COMBAT and o.hp==73 and o.combats_won==wins+1 and tuple(o.header[16:18])==bosses and o.header[23]==1
    pair=[env.vocab()[i] for i in bosses]
    for _ in range(5):
        assert not o.done and not o.stuck
        o=env.step(next((i for i,row in enumerate(o.cand_ints) if row[0] in (A.END_TURN,A.CONFIRM_SELECTION)),0))
    assert o.done and o.hp==0 and not o.stuck and not o.victory
    full=cases["run"]
    o=env.reset_run(**full["reset"],replay=full["actions"][:-1])
    wins=o.combats_won;o=env.step(full["actions"][-1])
    assert o.decision==D.REWARDS and o.combats_won==wins+1 and o.hp==15
    o=env.step(next(i for i,row in enumerate(o.cand_ints) if row[0]==A.LEAVE))
    assert o.decision==D.MAP
    o=env.step(next(i for i,row in enumerate(o.cand_ints) if row[0]==A.MAP_MOVE))
    assert o.decision==D.SHOP and o.floor==14
print(json.dumps(dict(native=hashlib.file_digest(dll.open("rb"),"sha256").hexdigest(),bosses=pair,second_entry_hp=73,
                      second_final_hp=0,full_reward_hp=15,next_room="Shop",floor=o.floor)))
