"""Compare complete native observation frames and policy decisions across the engine release."""
import json
import random
import os
from pathlib import Path

from sts2env import Sts2Env
from sts2env.protocol import parse
from sts2rl.archetypes import FORESTCRAFT_ALL_10, FORESTCRAFT_INITIAL_4, FORESTCRAFT_ID

d = Path(__file__).resolve().parent
engine = Path("extracted/game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll")
old = d.parent / "reward-fix" / engine
new = d / engine
rows = []
def create(path,log):
    game=path.parents[5]/'game/v0.114.0'
    os.environ['STS2_GAME_DIR']=str(game)
    env=Sts2Env(path,log=log)
    actual=(Path('/proc')/str(env._proc.p.pid)/'environ').read_bytes().split(bytes(1))
    assert os.fsencode('STS2_GAME_DIR='+str(game)) in actual
    return env
with (d / "parity.log").open("wb") as log, create(old,log) as first, create(new,log) as second:
    for i, seed in enumerate(("R2RCHK", "FOCUS2", "FOREST0", "OLD4", "HANDCAP13", "HANDCAP15",
                              "MIXBW", "MIXHW", "CROSS3", "CROSS4", "MACHINA29", "EVOPLUS", "DEF0", "DEF1")):
        rng = random.Random(seed)
        forest = i < 12
        request = dict(op="reset", mode="run", character=FORESTCRAFT_ID if forest else "DEFECT", ascension=10,
                       seed=seed, labels=True, privileged=True, route_summary=True)
        if forest:
            request["archetypes"] = rng.sample(FORESTCRAFT_ALL_10, 4) if i % 2 else FORESTCRAFT_INITIAL_4
        n = 0
        while True:
            for env in (first, second):
                env._proc.send(request)
            left, right = first._proc.recv(), second._proc.recv()
            assert left == right, (seed, n)
            n += 1
            o = parse(left)
            assert not o.stuck
            if o.done:
                rows.append(dict(seed=seed, frames=n, floor=int(o.floor), character="Forestcraft" if forest else "Defect"))
                break
            request = dict(op="step", action=rng.randrange(o.num_actions))
(d / "parity.json").write_text(json.dumps(rows, indent=2) + "\n")
print(len(rows), "complete runs,", sum(r["frames"] for r in rows), "identical frames")
