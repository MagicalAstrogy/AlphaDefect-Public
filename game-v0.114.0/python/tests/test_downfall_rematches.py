"""Tests for defeat-conditioned sampling within a fixed Downfall practice quota."""
import copy
from types import SimpleNamespace
import pytest
from sts2rl.actor import DownfallRematches, MODE_COMBAT, MODE_RUN, Trajectory
from sts2rl.downfall import (BOSSES_BY_ACT, RUN_TRAIN_SEED_PREFIX, RUN_EXAM_SEED_PREFIX,
                             whole_run_request, combat_spec, native_run_result, practice_kind)

B1,B2,B3=BOSSES_BY_ACT
ROUTE=[[B1[0]],[B2[1]],[B3[4],B3[6]]]
ENEMIES=[k for stage in ROUTE for k in stage]
LOSS=SimpleNamespace(done=True,victory=False,stuck=False)

def old_run(last,seed=RUN_TRAIN_SEED_PREFIX+'test'):
    t=Trajectory(MODE_RUN,40,dict(seed=seed))
    t.req=whole_run_request(seed)
    t.boss_route=copy.deepcopy(ROUTE)
    for i,e in enumerate(ENEMIES[:last+1]):
        act=min(i,2)
        t.fought_bosses.append(e)
        DownfallRematches.remember(t,dict(room="Boss",act=act,snap="native"+str(i),encounter=e,
                                          second=i==3,prev=ENEMIES[2] if i==3 else None))
        t.bosses.append([f"{act}:{e}",i<last])
    assert native_run_result(t.boss_route,t.fought_bosses,False)
    return t

def task(slot,nonce,chain=False):
    act=min(slot,2)
    seed='DWF-TRAIN-12-'+str(nonce)
    spec=combat_spec(dict(act=act,player_snapshot='default'),BOSSES_BY_ACT[act][-1],seed,B3[3] if chain else None)
    if slot==3:spec.update(second=True,prev_encounter=B3[2])
    return spec

def label(d):return practice_kind(d['act'],d.get('next_encounter'),d.get('second'))

@pytest.mark.parametrize('last',[0,1,2,3])
def test_genuine_defeat_and_independent_deals(last):
    sampler=DownfallRematches(1.,20)
    old=old_run(last)
    recorded=sampler.record(old,LOSS)
    target=label(task(last,0))
    assert recorded==((target,'chain') if last>=2 else (target,))
    assert old.rematch_snapshots[last]=='native'+str(last)
    before=copy.deepcopy(old.req)
    seeds=set()
    for i in range(3):
        default=task(last,i)
        retry,attempt=sampler.sample(default,50)
        assert retry['player_snapshot']=='native'+str(last)
        assert retry['encounter']==ENEMIES[last] and retry['act']==min(last,2)
        assert retry.get('prev_encounter')==(ENEMIES[2] if last==3 else None)
        assert label(retry)==label(default) and attempt==i+1
        assert retry['seed'] not in seeds|{old.req['seed'],default['seed']}
        assert not retry.get('fixed_boss_hands') and retry['shadowverse_bosses'] and retry['ascension']==10
        assert retry['archetypes']==old.req['archetypes'] and default['player_snapshot']=='default'
        seeds.add(retry['seed'])
    assert old.req==before
    new=task(last,5)
    assert sampler.sample(new,53)==(new,0)
    if last>=2:
        default=task(2,6,chain=True)
        retry,attempt=sampler.sample(default,55)
        assert attempt==1 and label(retry)==label(default)=='chain'
        assert retry['player_snapshot']=='native2'
        assert [retry['encounter'],retry['next_encounter']]==ROUTE[2]
        assert not retry.get('second')

@pytest.mark.parametrize('edit',[
    lambda t:t.req.update(seed=RUN_EXAM_SEED_PREFIX+'not-training'),
    lambda t:t.req.update(seed='FC-WR-DEV01-not-training'),
    lambda t:t.req.update(downfall_run=False),lambda t:t.req.update(bonus_hp=3),
    lambda t:t.req.update(ascension=3),lambda t:t.req.update(shadowverse_bosses=False),
    lambda t:t.req.update(fixed_boss_hands=True),lambda t:t.req.update(archetypes=[]),
    lambda t:t.req.update(character="OTHER"),lambda t:t.spec.update(start_act=1),
    lambda t:setattr(t,'mode',MODE_COMBAT),lambda t:t.bosses.pop(),
    lambda t:t.bosses[-1].__setitem__(1,True),lambda t:t.bosses[0].__setitem__(1,False),
    lambda t:t.boss_route[2].reverse(),lambda t:t.fought_bosses.reverse(),
    lambda t:setattr(t,'rematch_snapshots',None)])
def test_sealed_stale_and_mismatched_samples_are_rejected(edit):
    s=DownfallRematches(.5,9)
    old=old_run(3)
    edit(old)
    assert s.record(old,LOSS)==()
    assert not s.groups

@pytest.mark.parametrize('changes',[dict(victory=True),dict(stuck=True),dict(done=False)])
def test_require_final_loss(changes):
    s=DownfallRematches(1.,8)
    assert s.record(old_run(1),SimpleNamespace(**(vars(LOSS)|changes)))==()
    assert not s.groups

def test_capacity_quota_and_missing_snapshot():
    s=DownfallRematches(1,15,capacity=2)
    t=old_run(3)
    t.rematch_snapshots.pop(3)
    for _ in range(8):assert s.record(t,LOSS)==('chain',)
    assert len(s.groups['chain'])==2
    default=task(3,1)
    assert s.sample(default,4)==(default,0)
    fallback=task(2,2,True)|{'second_fallback':True}
    assert s.sample(fallback,4)==(fallback,0)
    assert s.sample(task(1,8),4)==(task(1,8),0)

def test_no_capture_from_unmatched_snapshot():
    s=DownfallRematches(1.,90)
    old=old_run(3)
    old.rematch_snapshots=None
    for entry in (dict(room='Elite'),dict(encounter=ENEMIES[2]),dict(prev=ENEMIES[1]),dict(snap=None),dict(second=False),dict(act=1)):
        s.remember(old,dict(room='Boss',act=2,second=True,prev=ENEMIES[2],encounter=ENEMIES[3],snap='s')|entry)
        assert not old.rematch_snapshots
    assert s.record(old,LOSS)==()

def test_off_and_sampling_frequency():
    t=old_run(0)
    s=DownfallRematches(0,8)
    before=copy.deepcopy(s.rng.bit_generator.state)
    assert s.record(t,LOSS)==()
    assert s.sample(task(0,10),70)==(task(0,10),0)
    assert s.rng.bit_generator.state==before
    s=DownfallRematches(.42,8,uses=10000)
    s.record(t,LOSS)
    assert 4000<sum(s.sample(task(0,i),70)[1]>0 for i in range(10000))<4400
    for v in (-1,1.01,float('nan')):
        with pytest.raises(ValueError):DownfallRematches(v,7)
