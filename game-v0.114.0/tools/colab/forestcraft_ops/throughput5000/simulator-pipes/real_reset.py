"""Restore native act-start snapshots on a cold engine while another native game keeps playing."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

image=Path(sys.argv[1]);project=image/"game-v0.114.0"
os.environ.update(STS2_DOTNET=str(image/"dotnet/dotnet"),STS2_GAME_DIR=str(project/"game/v0.114.0"),
                  STS2_DLL=str(project/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"),DOTNET_EnableWriteXorExecute="0",
                  DOTNET_TieredPGO="1",STS2_VOCAB=str(project/"engine/catalog/vocab.txt"),
                  STS2_NO_DOWNSIDE_RELICS=str(project/"engine/catalog/no_downside_relics.txt"))
sys.path.insert(0,str(project/"python"))
from sts2env import VecEnv, Obs
from sts2rl.archetypes import FORESTCRAFT_INITIAL_4,FORESTCRAFT_ID


def digest(obs):
    h=hashlib.sha256()
    for a in (obs.header,obs.tok_ints,obs.tok_feats,obs.tok_priv,obs.cand_ints,obs.cand_feats):
        h.update(a.tobytes())
    return h.hexdigest()


def main():
    snapshots=json.load(sys.stdin);results=[]
    small=dict(op="reset",mode="run",character=FORESTCRAFT_ID,seed="PIPE-WARM",ascension=10,archetypes=list(FORESTCRAFT_INITIAL_4))
    with VecEnv(2) as env:
        for tag,snapshot in enumerate(snapshots):
            env.send(0,small);env.send(1,small)
            while env.pending:
                for _,obs in env.recv_ready(20):assert isinstance(obs,Obs) and not obs.stuck
            old=env.envs[0]._proc.p.pid
            req=dict(small,seed="PIPE-NATIVE-"+str(tag),act_start=snapshot,snapshots=True,route_summary=True)
            expected=json.loads(snapshot["Player"])["archetype_run_data"]
            env._recycle_anon_kib=1
            begin=time.monotonic();env.send(0,req);sent=time.monotonic()-begin;env._recycle_anon_kib=0
            assert env.envs[0]._proc.p.pid!=old
            env.send_step(1,0);warm_steps=0;cold=None
            while env.pending:
                assert time.monotonic()-begin<110
                for i,o in env.recv_ready(10):
                    assert isinstance(o,Obs) and not o.stuck
                    if i==0:cold=o
                    elif cold is None and warm_steps<32:
                        warm_steps+=1
                        if not o.done and o.num_actions:env.send_step(1,0)
            assert cold is not None and cold.act==snapshot["Act"] and not cold.done
            restored=json.loads(env.envs[0].player()["snapshot"])["archetype_run_data"]
            assert restored==expected
            frames=[digest(cold)]
            for _ in range(6):
                if cold.done:break
                env.send_step(0,0);(i,cold),=env.recv_ready(20)
                assert i==0 and isinstance(cold,Obs) and not cold.stuck
                frames.append(digest(cold))
            results.append(dict(act=snapshot["Act"],bytes=len(json.dumps(req,ensure_ascii=False).encode())+1,
                                send_seconds=sent,other_game_steps=warm_steps,frames=frames,pool_restored=True))
    print("FORESTCRAFT_RESET "+json.dumps(results,separators=(",",":")))


if __name__=="__main__":main()
