"""Class-level policy sharpening never alters the summed greedy choice."""
import numpy as np
from dataclasses import replace
import pytest
import torch
from sts2env.protocol import Obs,TokenKind,ActionKind,HEADER_INTS,Zone
from sts2rl.config import TrainConfig
from sts2rl.features import Ragged
from sts2rl.greedy import equivalence_classes
from sts2rl.train import mentor_action_classes,sharpen_mentor,mentor_strength,mentor_loss

def sample(changed="",dst=2):
    header=np.zeros(HEADER_INTS,np.int32)
    header[1:4]=1,7,4
    header[11]=1
    ti=np.zeros((7,5),np.int32)
    ti[:,3]=-1
    ti[0,0]=TokenKind.GLOBAL
    ti[1]=ti[3]=[TokenKind.CARD,103,Zone.HAND,-1,0]
    ti[2]=[TokenKind.CREATURE,110,Zone.ENEMY,-1,0]
    ti[4]=ti[5]=[TokenKind.POWER,310,0,1,0]
    ti[5,3]=3
    ti[6]=[TokenKind.CREATURE,110,Zone.ENEMY,-1,0]
    feats=np.zeros((7,30),np.float32)
    ca=np.zeros((4,5),np.int32)
    ca[0]=[ActionKind.PLAY_CARD,1,2,0,0]
    ca[1]=[ActionKind.PLAY_CARD,3,dst,0,0]
    ca[2]=[ActionKind.END_TURN,-1,-1,0,0]
    ca[3]=[ActionKind.PLAY_CARD,3,6,0,0]
    f=np.zeros((4,20),np.float32)
    if changed=="attach":ti[5,1]+=1
    elif changed=="card":ti[3,1]+=1
    elif changed=="ability":feats[1,-1]=1.
    elif changed=="cost":f[0,-1]=1.
    elif changed=="own":
        ca[0,0]=ca[1,0]=ActionKind.RIGHT_CLICK_POWER
    elif changed=="key":ca[0,3]=4
    return Obs(header,ti,feats,np.zeros((7,2),np.float32),ca,f)

def test_class_alignment():
    frames=[sample(k) for k in ("","attach","card","ability","cost","own","key")]
    frames+=[sample(dst=6),sample()]
    r=Ragged.from_obs(frames)
    classes=mentor_action_classes(r,np.ones(len(r),bool))
    assert classes.tolist()==[equivalence_classes(o)for o in frames]
    assert list(classes[0])==[0,0,2,3]
    assert list(classes[-2])==[0,1,2,1]
    expected=np.tile(np.arange(4),(len(r),1))
    np.testing.assert_array_equal(mentor_action_classes(r,np.zeros(len(r),bool)),expected)

@pytest.mark.parametrize("temperature",[.30,.65,.85,1.0])
def test_actual_group_distribution(temperature):
    # Two indistinguishable legal plays have more mass together than END_TURN.
    # With ordinary per-candidate sharpening, this choice flips.
    prob=torch.tensor([[.29,.28,.40,.03,0.],[.0,.18,.82,0.,0.]])
    classes=torch.tensor([[0,0,2,3,4,5],[0,1,2,3,4,5]],dtype=torch.int32)
    raw=prob.log()
    adjusted=sharpen_mentor(raw,classes,temperature)
    assert torch.equal(torch.isfinite(raw),torch.isfinite(adjusted))
    if temperature==1.:assert adjusted is raw
    q=adjusted.softmax(-1)
    group=lambda v:torch.zeros_like(v).scatter_add_(1,classes[:,:5].long(),v)
    expected=group(prob)**(1./temperature)
    expected/=expected.sum(-1,keepdim=True)
    torch.testing.assert_close(group(q),expected,rtol=2e-6,atol=2e-6)
    assert group(q).argmax(-1).tolist()==[0,2]
    assert q[0,0]/q[0,1]==pytest.approx(.29/.28)
    if temperature==.3:assert group((raw/temperature).softmax(-1)).argmax(-1)[0]==2

def test_preserves_padding_gradients_and_detaches():
    logits=torch.tensor([[20.,-90.,-100.,-torch.inf],[100.,-3400.,-torch.inf,-torch.inf]],requires_grad=True)
    prior=torch.tensor([[-200.,-1.,-3.,-torch.inf],[-450.,45.,-torch.inf,-torch.inf]],requires_grad=True)
    classes=torch.tensor([[0,0,2,3],[0,1,2,3]])
    target=sharpen_mentor(prior,classes,.6)
    cost,stat=mentor_loss(logits,target,torch.tensor([True,False]),1.,2.)
    cost.backward()
    assert torch.isfinite(cost) and torch.isfinite(stat).all() and torch.isfinite(logits.grad).all()
    assert not logits.grad[~torch.isfinite(logits)].any()
    assert prior.grad is None

@pytest.mark.parametrize("t",[0.,-1.,2.,float("inf"),float("nan")])
def test_temperature_bounds(t):
    assert TrainConfig().downfall_mentor_temperature==1.
    with pytest.raises(ValueError,match="temperature"):
        mentor_strength(replace(TrainConfig(),downfall_mentor_temperature=t),100)
    with pytest.raises(ValueError,match="temperature"):
        sharpen_mentor(None,None,t)
