from itertools import product
import json
import numpy as np
import pytest
from sts2rl.actor import RunPolicyScore, RunPolicyReporter
from sts2rl.config import TrainConfig
from sts2env.protocol import ActionKind as A,DecisionKind as D,TokenKind as T,Obs

def _make(decision, kinds, names):
    h=np.zeros(26,np.int32)
    h[[1,2,3,6,8,9]]=[decision,len(kinds),len(kinds),2,70,75]
    ti=np.zeros((len(kinds),5),np.int32)
    tf=np.zeros((len(kinds),30),np.float32)
    ci=np.zeros((len(kinds),5),np.int32)
    ti[:,1]=np.arange(1,len(kinds)+1)
    ci[:,0]=kinds
    ci[:,1]=ci[:,2]=np.arange(len(kinds))
    return Obs(h,ti,tf,np.zeros((len(kinds),2)),ci,np.zeros((len(kinds),22))),['']+names

def test_score_matches_two_step_branch_derivatives():
    def dist(pair,t):
        base,feature=pair
        p=base*np.exp(t*feature)
        return p/p.sum()
    choices=[(np.array([.65,.35]),np.array([0.,1.])),(np.array([.2,.8]),np.array([1.,-1.])),(np.array([.9,.1]),np.array([2.,0.]))]
    def prob(i,j,t):
        return dist(choices[0],t)[i]*dist(choices[1+i],t)[j]
    def value(t):
        return sum(prob(i,j,t)*(i==j) for i,j in product(range(2),repeat=2))
    total=np.zeros(7)
    for i,j in product(range(2),repeat=2):
        score=RunPolicyScore()
        for a,(p,f) in [(i,choices[0]),(j,choices[i+1])]:
            score.measure("x",p,a,f)
        a=dict(data={},runs=0,wins=0)
        score.record(a,i==j)
        total+=prob(i,j,0)*np.asarray(a['data']['x'])
    h=.0001
    assert total[2]==pytest.approx(0.,abs=1.e-12)
    assert total[3]==pytest.approx(total[4])
    assert total[5]==pytest.approx((value(h)-value(-h))/(2*h))
    assert total[6]==pytest.approx((value(h)-2*value(0)+value(-h))/(h*h),abs=1.e-7)

def test_legal_elite_and_buy_logit_scores():
    obj=RunPolicyScore()
    m,v=_make(D.MAP,[A.MAP_MOVE]*2,['MAPNODE:Elite','MAPNODE:Unknown'])
    m.tok_ints[:,0]=T.ROUTE_SUMMARY
    m.tok_feats[:,3]=[3,1]
    m.tok_feats[:,18]=[1,0]
    p=np.array([.7,.3])
    obj.actions(m,0,p,v)
    assert obj.rows['map/3/elites']==pytest.approx([.6,.84,1])
    assert obj.rows['room/3/Elite']==pytest.approx([.3,.21,1])
    s,v=_make(D.SHOP,[A.BUY,A.BUY,A.LEAVE],['RELIC.X','RELIC.Y',''])
    obj.actions(s,2,np.array([.25,.5,.25]),v)
    assert obj.rows['shop/3/RELIC']==pytest.approx([-.75,.1875,1])
    assert obj.rows['route_prior']==pytest.approx([.3*5.1-.75*2,.21*5.1**2+.1875*4,2])
    np.testing.assert_array_equal(p,[.7,.3])

def test_repeated_cards_count_total_probability_once():
    o,v=_make(D.CARD_REWARD,[A.PICK_CARD_REWARD,A.PICK_CARD_REWARD,A.CARD_REWARD_ALT],
             ['CARD.SHADOWVERSEBYDMOD_CARD_Y']*2+['ALT:SKIP'])
    o.tok_ints[:2,0]=T.CARD
    o.tok_feats[:2,0]=[3,2]
    o.tok_feats[:2,5]=[4,3]
    p=np.array([.3,.3,.4])
    obj=RunPolicyScore()
    obj.actions(o,1,p,v)
    assert obj.rows['card/Y']==pytest.approx([.4,.24,1])
    assert obj.rows['draft/3/has_attack']==pytest.approx([.4,.24,1])
    assert obj.rows['reward_skip/3']==pytest.approx([-.4,.24,1])
    assert obj.rows['draft/3/cost'][0]==pytest.approx(.5)

def test_boss_scope_and_unavailable_actions():
    o,v=_make(D.COMBAT,[A.USE_POTION,A.PLAY_CARD,A.PLAY_CARD],['','',''])
    o.header[24]=1
    obj=RunPolicyScore()
    obj.actions(o,2,np.array([.1,.2,.7]),v,'Boss')
    assert obj.rows['combat/boss4/3']==pytest.approx([-.1,.09,1])
    assert obj.rows['combat/boss4/2']==pytest.approx([.1,.09,1])
    obj.actions(o,2,np.array([0.,0.,1.]),v,'Boss')
    assert obj.rows['combat/boss4/3']==pytest.approx([-.1,.09,1])
    obj.actions(o,2,np.array([.1,.1,.2]),v,'Boss')
    assert not obj.valid

def test_reporter_records_all_valid_games_within_block(tmp_path):
    w=RunPolicyReporter(tmp_path,3,4)
    for j in range(4):
        item=RunPolicyScore()
        item.indicator('a',j==1,.25)
        item.valid=j!=3
        w.finish(item,50-j,j==1)
    r=json.loads((tmp_path/'policy-response-rank-3.jsonl').read_bytes())
    assert (r['runs'],r['wins'],r['skipped'],r['first'],r['last'])==(3,1,1,47,50)
    assert r['data']['a'][:2]==[3,3]
    assert r['data']['a'][5]==pytest.approx(.625)
    assert len(r['data'])==1

def test_default_off():
    assert TrainConfig().downfall_response_block==0
