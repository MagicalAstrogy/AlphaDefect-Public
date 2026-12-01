"""Replay the same conditional Forestcraft cards and read native candidates before each actual play."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ap=argparse.ArgumentParser()
ap.add_argument('label');ap.add_argument('--dll',type=Path);ap.add_argument('--project',type=Path)
ap.add_argument('--format',type=int)
a=ap.parse_args()
here=Path(__file__).resolve().parent
if a.project:
    game=a.project
    assert a.dll and os.environ.get('STS2_GAME_DIR') and os.environ.get('STS2_DOTNET')
else:
    sys.path.insert(0,str(here.parent/'glade-lesson'))
    from build_roles import read,save,sha,run
    root=Path(read(here.parent/'glade-lesson/g4-release.json')['directory'])/'extracted'
    game=root/'game-v0.114.0'
    os.environ.update(STS2_DOTNET=str(root/'dotnet/dotnet'),STS2_GAME_DIR=str(game/'game/v0.114.0'))
os.environ.update(STS2_VOCAB=str(game/'engine/catalog/vocab.txt'),DOTNET_EnableWriteXorExecute='0',
                  DOTNET_TieredPGO='1',STS2_NO_DOWNSIDE_RELICS=str(game/'engine/catalog/no_downside_relics.txt'))
sys.path.insert(0,str(game/'python'))
import numpy as np
from sts2env import Sts2Env
from sts2env.protocol import ActionKind as A, Zone, TokenKind as T, parse
from sts2rl.archetypes import FORESTCRAFT_ID, FORESTCRAFT_INITIAL_4


def reset(env, cards):
    spec = dict(character=FORESTCRAFT_ID, archetypes=list(FORESTCRAFT_INITIAL_4), seed='CHECK2', ascension=0, act=0,
                encounter='CEREMONIAL_BEAST_BOSS', deck=[dict(id='SHADOWVERSEBYDMOD_CARD_'+name) for name in cards])
    if requested_format is None:
        return env.reset_combat(spec)
    env._proc.send(dict(op="reset", mode="combat", spec=spec, obs_format=requested_format, labels=True))
    return parse(env._proc.recv())


def frame_sha(o):
    result = hashlib.sha256()
    for arr in (o.header, o.tok_ints, o.tok_feats, o.tok_priv, o.cand_ints, o.cand_feats):
        result.update(arr.tobytes())
    result.update(json.dumps(o.labels).encode())
    return result.hexdigest()


def stats(o):
    ti, tf = o.tok_ints, o.tok_feats
    foe = (ti[:,0]==T.CREATURE)&(ti[:,2]==Zone.ENEMY)
    me = (ti[:,0]==T.CREATURE)&(ti[:,2]==Zone.ALLY)
    draws = sum((ti[:,0]==T.CARD)&(ti[:,2]==Zone.DRAW))
    return dict(foe_hp=int(tf[foe,0].sum()), foe_block=int(tf[foe,2].sum()), block=int(tf[me,2].sum()),
                orbs=[dict(kind=vocab[ti[k,1]], source=vocab[ti[k,4]], fields=tf[k,1:6].tolist()) for k in np.flatnonzero(ti[:,0]==T.ORB)],
                hand=int(sum((ti[:,0]==T.CARD)&(ti[:,2]==Zone.HAND))), draw_pile=int(draws))


def choose(env,o,kind,name,rows):
    j=next((i for i,label in enumerate(o.labels) if o.cand_ints[i,0]==kind and name in label),None)
    assert j is not None,(kind,name,o.labels)
    before = stats(o); card = o.cand_ints[j,1]; observed = {}
    if card>=0:
        attached = np.flatnonzero((o.tok_ints[:,0]==T.POWER)&(o.tok_ints[:,3]==card))
        observed = {vocab[o.tok_ints[k,1]]:o.tok_feats[k,:7].tolist() for k in attached}
    after=env.step(j)
    assert not after.stuck and not after.done
    record = dict(action=o.labels[j], decision=int(o.decision), format=int(o.header[0]),
                  frame=frame_sha(o), next_frame=frame_sha(after), before=before,after=stats(after),
                  card_source=int(card), modifiers=observed, preview=o.cand_feats[j].tolist(), after_decision=int(after.decision),
                  next_choices=after.labels)
    rows.append(record)
    print(o.labels[j],record['preview'][4:9],record['preview'][12:14],before,record['after'],file=sys.stderr,flush=True)
    return after


vocab=(game/'engine/catalog/vocab.txt').read_text().splitlines()
requested_format=a.format
if __name__=='__main__':
    dll=a.dll or game/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'
    rows={}
    with Sts2Env(dll,labels=True) as env:
        o=reset(env,['DARKHAVEN_GRACE','FOREST_ATTACK','FOREST_DEFENSE']); rows['amulet']=[]
        for kind,name in ((A.PLAY_CARD,'DARKHAVEN_GRACE'),(A.CLICK_AMULET,''),(A.SELECT_CARD,'')):
            o=choose(env,o,kind,name,rows['amulet'])
        o=reset(env,['FAIRY_WISP']*5);rows['wisp']=[]
        for _ in range(3):o=choose(env,o,A.PLAY_CARD,'FAIRY_WISP',rows['wisp'])
        o=reset(env,['SPRINGBLOOM_FAIRY']*7);rows['springbloom']=[]
        o=choose(env,o,A.PLAY_CARD,'SPRINGBLOOM',rows['springbloom'])
        o=reset(env,['VERDANT_PRAYER','FOREST_DEFENSE','OBERON']);rows['oberon']=[]
        for kind,name in ((A.PLAY_CARD,'VERDANT_PRAYER'),(A.EVOLVE_CARD,'FOREST_DEFENSE'),(A.END_TURN,''),(A.SUPER_EVOLVE_CARD,'OBERON'),(A.PLAY_CARD,'OBERON'),(A.PLAY_CARD,'OBERON')):
            o=choose(env,o,kind,name,rows['oberon'])
    with dll.open('rb') as stream: digest=hashlib.file_digest(stream,'sha256').hexdigest()
    if a.project:
        frames=[(r['frame'],r['next_frame']) for case in rows.values() for r in case]
        print(json.dumps(dict(native=digest,actions=len(frames),trajectory_sha=hashlib.sha256(json.dumps(frames).encode()).hexdigest())))
    else:
        save(run/'performance_5000/learning-diagnostics'/('conditional-previews-'+a.label+'.json'),dict(native=digest,cases=rows))
