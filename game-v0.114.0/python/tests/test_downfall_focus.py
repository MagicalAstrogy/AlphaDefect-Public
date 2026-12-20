from collections import Counter
from dataclasses import replace
import numpy as np
import pytest

from sts2rl import downfall as d
from sts2rl.bridge import trajectory_revision
from sts2rl.config import TrainConfig

def roots(monkeypatch):
    monkeypatch.setattr(d,"training_roots",lambda _: tuple([dict(act=i, player_snapshot=f"root{i}")] for i in range(3)))

def simulate(p, hardest=None, count=100):
    for i in range(count):
        fights=[d.BOSSES_BY_ACT[0][i%7],d.BOSSES_BY_ACT[1][(i+1)%7],d.BOSSES_BY_ACT[2][(i+5)%14],d.BOSSES_BY_ACT[2][(i+9)%14]]
        results={}
        for k,b in enumerate(fights):
            results[str(min(k,2))+":"+b]=b!=hardest
            if b==hardest:break
        p.observe(fights[:len(results)],results)

def test_frozen_and_incomplete():
    p=d.RunLossSampler(.5)
    one,two=d.BOSSES_BY_ACT[2][:2]
    p.observe([one,two],{})
    assert not p.history
    p.observe([one,two],{"2:"+one:True,"2:"+two:False})
    assert p.history[(0,one)]==(0.,1)
    assert p.history[(1,two)]==(1.,1)
    assert p.probabilities([one,two],2)==[.5,.5]
    for m in [-1.,1.01,float("inf"),float("nan")]:
        with pytest.raises(ValueError):d.RunLossSampler(m)

def test_real_slots_decay_and_new_results_replace_old():
    p=d.RunLossSampler(.5)
    hard=d.BOSSES_BY_ACT[2][0]
    pool=d.BOSSES_BY_ACT[2]
    simulate(p,hard,2400)
    assert p.probabilities(pool,2)[0]>.7
    assert p.probabilities(pool,3)[0]>.7
    assert p.history[(3,hard)]!=p.history[(2,hard)]
    simulate(p,None,12000)
    assert 0<p.probabilities(pool,3)[0]<.1

def test_no_mix_replays_exact_schedule(monkeypatch):
    roots(monkeypatch)
    a=d.DownfallPractice("x",np.random.default_rng(83),3,.25,.12)
    b=d.DownfallPractice("x",np.random.default_rng(83),3,.25,.12,0.)
    simulate(a.loss_sampler, d.BOSSES_BY_ACT[0][0])
    assert not a.loss_sampler.history
    assert [a.sample()for _ in range(300)]==[b.sample()for _ in range(300)]

def test_priority_selects_more_failed_practice_preserving_act_and_chain_budget(monkeypatch):
    roots(monkeypatch)
    p=d.DownfallPractice("x",np.random.default_rng(411),2,.25,.12,.5)
    hard=d.BOSSES_BY_ACT[2][0]
    simulate(p.loss_sampler,hard,2400)
    stats=Counter()
    cases=[]
    for k,b in enumerate(d.BOSSES_BY_ACT[2]):
        first=d.BOSSES_BY_ACT[2][(k+2)%14]
        if d.profession(b)==d.profession(first):first=d.BOSSES_BY_ACT[2][(k+4)%14]
        cases.append(dict(act=2,encounter=b,prev=first,second=True,snap="actual-"+b))
    for _ in range(5000):
        s=p.sample(second_pool=cases)
        boss=s["encounter"]
        if s.get("second"):
            assert d.profession(boss)!=d.profession(s["prev_encounter"])
            assert s["player_snapshot"]=="actual-"+boss
            stats["second"]+=1
            stats["hardsecond"]+=int(boss==hard)
        elif s.get("next_encounter"):
            assert d.profession(boss)!=d.profession(s["next_encounter"])
            stats["chain"]+=1
        else:
            stats[s["act"]]+=1
    assert .22<stats["chain"]/5000<.28
    assert .1<stats["second"]/5000<.14
    assert abs(stats[1]-stats[0])<=7
    assert stats["hardsecond"]/stats["second"]>.3

def test_mixed_recipe_revision(monkeypatch,tmp_path):
    exe=tmp_path/"engine"
    exe.write_bytes(b"native")
    monkeypatch.setattr("sts2env.env.DEFAULT_DLL",exe)
    monkeypatch.setenv("STS2_GAME_DIR",str(tmp_path))
    baseline=TrainConfig()
    assert baseline.downfall_failure_mix==0.
    assert trajectory_revision(replace(baseline,downfall_failure_mix=.5))!=trajectory_revision(baseline)
