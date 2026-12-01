"""Check the ordinary map and exposed boss hands against the packaged native reference."""
import hashlib
import json
import os
from pathlib import Path
import sys

project = Path(sys.argv[1])
sys.path.insert(0, str(project / "python"))
import numpy as np
from sts2env import Sts2Env
from sts2env.protocol import TokenKind, Zone, ActionKind
from sts2rl.archetypes import FORESTCRAFT_ID, FORESTCRAFT_INITIAL_4, verified_boss_route


def main():
    checksum = hashlib.sha256()
    observed = 0
    with Sts2Env() as env:
        vocab = env.vocab()
        seed = "FORESTCRAFT-BOSS-DEPLOYMENT"
        plain = env.reset_run(FORESTCRAFT_ID, 10, seed, snapshots=True)
        changed = env.reset_run(FORESTCRAFT_ID, 10, seed, snapshots=True, shadowverse_bosses=True)
        route = changed.extra["shadowverse_boss_route"]
        assert verified_boss_route(route)
        again = env.reset_run(FORESTCRAFT_ID, 10, seed, snapshots=True)
        for attr in ("header","tok_ints","tok_feats","tok_priv","cand_ints","cand_feats"):
            np.testing.assert_array_equal(getattr(plain,attr),getattr(again,attr))
        builds = [v for v in vocab if v.startswith("ENCOUNTER.SHADOWVERSEBYDMOD_ENCOUNTER_DOWNFALL_")]
        for name in builds:
            obs = env.reset_combat(dict(character=FORESTCRAFT_ID, ascension=10, act=0,
                seed=seed, archetypes=FORESTCRAFT_INITIAL_4, encounter=name, shadowverse_bosses=True))
            for i in range(2):
                assert not obs.stuck
                select = (obs.tok_ints[:,0]==TokenKind.CARD) & (obs.tok_ints[:,2]==Zone.ENEMY)
                if obs.done:break
                assert select.any() and np.all(obs.tok_ints[select,1]>1),name
                checksum.update(obs.tok_ints[select].tobytes())
                checksum.update(obs.tok_feats[select].tobytes())
                observed += int(select.sum())
                if i == 0:
                    ids = np.flatnonzero(obs.cand_ints[:,0]==ActionKind.END_TURN)
                    assert obs.num_actions
                    obs = env.step(int(ids[0]) if len(ids) else 0)
    assert len(builds)==20
    with Path(os.environ["STS2_DLL"]).open("rb") as f:native=hashlib.file_digest(f,"sha256").hexdigest()
    print(json.dumps(dict(route=route,builds=len(builds),hand_records=observed,visible_sha=checksum.hexdigest(),
                          standard_boss=vocab[plain.header[16]],native=native)))
if __name__=="__main__":main()
