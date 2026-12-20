"""Turn trace carries are defined on transitions, not on card types or actor time."""
from types import SimpleNamespace
from dataclasses import replace

import numpy as np
import pytest

from sts2env.protocol import TokenKind, HEADER_INTS
from sts2rl.train import combat_trace, downfall_trace_params, gae, gae_macro
from sts2rl.config import TrainConfig

def sample(turns, lives=None):
    n = len(turns)
    h = np.zeros((n, HEADER_INTS), np.int32)
    h[:,11] = 1 if lives is None else lives
    ints = np.zeros((3*n, 5), np.int32)
    feats = np.full((3*n, 30), -1., np.float32)
    off = np.arange(n+1) * 3
    ints[off[:-1],0] = TokenKind.GLOBAL
    feats[off[:-1],9] = turns
    return SimpleNamespace(header=h, tok_ints=ints, tok_feats=feats, tok_off=off)

def test_optional_full_run_only():
    c = TrainConfig()
    assert downfall_trace_params(c) is None
    assert downfall_trace_params(replace(c, downfall_full_run=True)) is None
    d = TrainConfig.from_args(["--downfall-turn-trace","[0.99,0.78]"])
    assert downfall_trace_params(d) is None
    assert downfall_trace_params(replace(d, downfall_full_run=True)) == (.99,.78)
    assert combat_trace(None, .95, None) == .95

@pytest.mark.parametrize("incorrect", [[.4], [1.,1.,1.], [1.,2.], [float("nan"),0.], [float("inf"),.8],
                                       [-.2,.8], [.8,".99"], [.99,True], 0., True, "turn"])
def test_invalid(incorrect):
    with pytest.raises(ValueError,match="trace"):
        downfall_trace_params(TrainConfig(downfall_full_run=True, downfall_turn_trace=incorrect))

def test_existing_geometric_center_assumption():
    with pytest.raises(ValueError, match="combat_fight_center"):
        downfall_trace_params(TrainConfig(downfall_full_run=True,downfall_turn_trace=[.99,.78],
            combat_fight_boot=True,combat_fight_boot_map=True,combat_fight_center=True))

@pytest.mark.parametrize("field", [6,7,23,24])
def test_first_and_second_boss_and_floor_changes(field):
    f=sample([1,1,2,2,2,3])
    f.header[3:,field] = 1
    np.testing.assert_array_equal(combat_trace(f,.95,(.99,.78)), [.99,.78,.95,.99,.78,.95])

def test_carry_to_next_decision_even_during_queued_plays():
    f=sample([0,5,5,5,6,6,0,0,1,1,0],[0,1,1,1,1,1,0,0,1,1,0])
    lam=combat_trace(f,.95,(.99,.78))
    np.testing.assert_array_equal(lam,[.95,.99,.99,.78,.99,.95,.95,.95,.99,.95,.95])
    # A reward issued after the next turn has begun is propagated at the
    # boundary rate exactly once, with no changes to delta or gamma.
    n=len(lam)
    x=np.zeros(n,np.float32)
    y=x.copy()
    y[4]=2.
    a,r=gae(x,y,1.,lam)
    np.testing.assert_allclose(a[1:5],[2*.99**2*.78,2*.99*.78,2*.78,2.])
    np.testing.assert_array_equal(a,r)
    assert np.all(a[5:]==0.)

def test_reject_missing_global_token():
    f=sample([1,1,2])
    f.tok_ints[3,0]=TokenKind.CARD
    with pytest.raises(ValueError,match="global"):combat_trace(f,.95,(.99,.78))

@pytest.mark.parametrize("n", [0,1,13,64,160,800])
def test_scalar_parity_and_unknown_tail(n):
    f=sample(np.arange(n)//10)
    params=(.95,.95)
    rng=np.random.default_rng(1982)
    values,rewards=rng.normal(size=(2,n)).astype(np.float32)
    cuts=rng.random(n)<.15
    nv=np.where(rng.random(n)<.1, rng.normal(size=n), np.nan)
    args=(cuts,1.3,nv)
    a,r=gae(values,rewards,.97,.95,*args)
    c,d=gae(values,rewards,.97,combat_trace(f,.95,params),*args)
    np.testing.assert_array_equal(a,c)
    np.testing.assert_array_equal(r,d)

def test_vs_independent_forward_sum_and_macro_labels():
    n=90
    rng=np.random.default_rng(60)
    f=sample(np.arange(n)//12)
    lam=combat_trace(f,.95,(.99,.78))
    gamma=.993
    v,r=rng.normal(size=(2,n)).astype(np.float32)
    c=(np.arange(n)%27==0)
    a,ret=gae(v,r,gamma,lam,c,.57)
    b,rb=gae(v,r,gamma,.95,c,.57)
    delta=r+gamma*np.append(v[1:],.57)-v
    expected=[]
    for i in range(n):
        factor=1.
        value=0.
        for j in range(i,n):
            if j>i and c[j]:break
            value+=delta[j]*factor
            factor*=gamma*lam[j]
        expected.append(value)
    np.testing.assert_allclose(a,expected,rtol=1e-6,atol=1e-6)
    assert not np.array_equal(a,b)
    m=np.arange(n)%11==0
    for aa,rr in [(a,ret),(b,rb)]:gae_macro(v,r,m,.985,aa,rr,c,.57)
    np.testing.assert_array_equal(a[m],b[m])
    np.testing.assert_array_equal(ret[m],rb[m])

def test_wrong_count():
    with pytest.raises(ValueError,match="one GAE"):
        gae(np.ones(5),np.ones(5),1.,np.array([.9,.8]))
