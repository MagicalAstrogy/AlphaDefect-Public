"""Replay the actual final combo and verify both native boss outcomes using the staged engine."""
import hashlib
import json
import os
from pathlib import Path
import sys
project,dll=map(Path,sys.argv[1:3]);spec=json.load(sys.stdin);arrow=spec.pop('arrow')
os.environ.update(STS2_VOCAB=str(project/'engine/catalog/vocab.txt'),STS2_NO_DOWNSIDE_RELICS=str(project/'engine/catalog/no_downside_relics.txt'))
sys.path.insert(0,str(project/'python'))
from sts2env import Sts2Env
from sts2env.protocol import ActionKind as A,parse
with Sts2Env(dll,labels=True) as env:
    env._proc.send(dict(op='reset',mode='combat',labels=True,keep_top=True,**spec));o=parse(env._proc.recv())
    assert o.hp==88 and 'ERADICATING_ARROW' in o.labels[arrow]
    wins=o.combats_won;pair=list(map(int,o.header[16:18]));o=env.step(arrow)
    assert o.combats_won==wins+1 and o.in_combat and int(o.header[23])==1 and not o.stuck and not o.done and o.hp==33
    assert list(map(int,o.header[16:18]))==pair
    hp=o.hp;vocab=env.vocab();assert [vocab[k] for k in pair]==['ENCOUNTER.AEONGLASS_BOSS','ENCOUNTER.TEST_SUBJECT_BOSS']
    for n in range(10):
        if o.stuck or o.done:break
        a=next((i for i,x in enumerate(o.cand_ints) if x[0] in (A.END_TURN,A.CONFIRM_SELECTION)),0)
        o=env.step(a)
    assert o.done and not o.stuck and not o.victory and o.hp==0 and o.header[23]==1
    print(json.dumps(dict(native=hashlib.file_digest(dll.open('rb'),'sha256').hexdigest(),first=pair[0],next=pair[1],
                          entry_hp=hp,second_final_hp=o.hp,second_won=o.victory,decisions_after_entry=n)))
