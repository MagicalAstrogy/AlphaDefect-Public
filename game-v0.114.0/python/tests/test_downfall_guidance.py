import torch
import pytest
import numpy as np
from sts2rl.config import TrainConfig
from sts2rl.train import guide_weight,guide_objective,policy_js4,make_ema_guide,route_advice
from sts2rl.features import Ragged
from sts2env.protocol import ActionKind as A,DecisionKind as D,TokenKind as T,Obs

def test_no_teacher_by_default_and_requires_ema():
    cfg=TrainConfig()
    assert make_ema_guide(cfg,None,None,None) is None
    cfg.downfall_full_run=True
    cfg.downfall_ema_js=.1
    with pytest.raises(ValueError,match='standard EMA'):make_ema_guide(cfg,None,None,None)
    cfg.downfall_ema_js=float('nan')
    with pytest.raises(ValueError,match='Invalid'):make_ema_guide(cfg,None,{},None)

def test_advice_fade_uses_absolute_learner_version():
    assert guide_weight(1.5,10000,9900)==1.5
    assert guide_weight(1.5,10000,9950)==.75
    assert guide_weight(1.5,10000,10000)==guide_weight(1.5,10000,12000)==0.
    assert guide_weight(1.5,0,50000)==1.5

@pytest.mark.parametrize('scale',[.5,4.,100.,3000.])
def test_support_and_gradient_for_masked_choices(scale):
    torch.manual_seed(4913)
    n,m=21,14
    valid=torch.arange(m)<torch.randint(1,m+1,(n,1))
    prior=(torch.randn(n,m)*scale).masked_fill(~valid,-torch.inf).softmax(-1)
    theta=(torch.randn(n,m)*scale).requires_grad_(True)
    out=policy_js4(theta.masked_fill(~valid,-torch.inf),prior)
    assert torch.all((out>=-1e-6)&(out<2.773)) and torch.isfinite(out).all()
    out.sum().backward()
    assert torch.isfinite(theta.grad).all() and not torch.count_nonzero(theta.grad[~valid])
    for j in range(n):
        x=theta[j,valid[j]].detach().double().requires_grad_(True)
        p=prior[j,valid[j]].double()
        q=x.softmax(-1)
        h=lambda r:-(r*r.clamp_min(1.e-220).log()).sum()
        ref=4*(h(.5*(p+q))-.5*h(p)-.5*h(q))
        assert out[j].item()==pytest.approx(ref.item(),abs=1.e-5)
        ref.backward()
        torch.testing.assert_close(x.grad,theta.grad[j,valid[j]].double(),atol=1.e-5,rtol=1.e-5)

def test_advice_only_applies_to_targeted_rows_no_teacher_grads():
    p=torch.zeros(3,2,requires_grad=True)
    t=torch.zeros(3,2,requires_grad=True)
    # Extra columns are for actions outside this minibatch. Ignore their values.
    delta=torch.tensor([[2.,0.,0.],[0.,0.,5.],[0.,1.,0.]])
    loss,stats=guide_objective(p,t,delta,0.,1.)
    loss.backward()
    assert t.grad is None and torch.equal(p.detach(),torch.zeros_like(p))
    assert p.grad[0,0]<0 and p.grad[2,1]<0 and not torch.count_nonzero(p.grad[1])
    assert not stats.requires_grad and stats[3].item()==2
    same,_=guide_objective(p.detach(),t.detach(),None,.5,0.)
    assert not same.item()

def test_route_offsets_keep_labels_and_missing_summaries_out():
    vocab=['','RELIC.R','CARD.C','POTION.P']
    frames=[]
    for i in range(4):
        h=np.zeros(26,np.int32)
        d=D.MAP if i<2 else D.SHOP
        h[[1,2,3,6,8,9]]=[d,3,3,1,80,100]
        ti=np.zeros((3,5),np.int32)
        ti[:,0]=T.ROUTE_SUMMARY if i==0 else T.MAP_NODE if i==1 else T.CARD
        ti[:,1]=[1,2,3]
        tf=np.zeros((3,30),np.float32)
        tf[:,3]=[0,1,3]
        tf[:,18]=[0,0,1]
        ci=np.zeros((3,5),np.int32)
        ci[:,0]=[A.MAP_MOVE]*3 if d==D.MAP else [A.BUY,A.BUY,A.LEAVE]
        ci[:,1]=ci[:,2]=np.arange(3)
        frames.append(Obs(h,ti,tf,np.zeros((3,2)),ci,np.zeros((3,22))))
    r=Ragged.from_obs(frames,np.ones(4,np.int64))
    inputs=[r.header,r.tok_ints,r.tok_feats,r.cand_ints,r.cand_feats]
    snapshots=[v.copy() for v in inputs]
    out=route_advice(r,np.array([True,True,True,False]),vocab)
    np.testing.assert_allclose(out,[[-7.65,-5.1,0],[0,0,0],[2,0,0],[0,0,0]],atol=1e-5)
    for before,after in zip(snapshots,inputs):
        np.testing.assert_array_equal(before,after)
    # Supplied privileged information must never affect the training advice.
    r.tok_priv.fill(6)
    np.testing.assert_array_equal(out,route_advice(r,np.array([True,True,True,False]),vocab))
