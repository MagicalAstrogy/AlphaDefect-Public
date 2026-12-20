"""The optional policy anchor must leave behavior sampling, scoring and resume state alone."""
import hashlib
from dataclasses import replace
import torch
import pytest
from sts2rl.config import TrainConfig
from sts2rl.model import ModelConfig,PolicyValueNet
from sts2rl.train import load_mentor, mentor_loss, mentor_summary, mentor_strength

def test_anchor_schedule():
    cfg=TrainConfig(downfall_full_run=True,downfall_mentor_combat=.75,downfall_mentor_macro=2,downfall_mentor_until=900)
    assert mentor_strength(cfg,599)==mentor_strength(cfg,600)==(.75,2.)
    assert mentor_strength(cfg,750)==(.375,1.)
    assert mentor_strength(cfg,900)==(0.,0.)
    assert mentor_strength(replace(cfg,downfall_mentor_until=0),90000)==(.75,2.)
    assert load_mentor(replace(cfg,downfall_full_run=False),None,"cpu",2) is None
    assert load_mentor(cfg,None,"cpu",909) is None
    with pytest.raises(ValueError,match="SHA-256"):
        load_mentor(cfg,None,"cpu",300)
    for key,x in (('downfall_mentor_macro',-1),('downfall_mentor_combat',float("nan")),('downfall_mentor_fade',0)):
        with pytest.raises(ValueError):mentor_strength(replace(cfg,**{key:x}),500)

def test_teacher_identity_and_ownership(tmp_path):
    model=ModelConfig(d=32,heads=4,layers=1,ff_mult=2,vocab_size=8192)
    cfg=TrainConfig(model=model,downfall_full_run=True,downfall_mentor_combat=1.)
    src=PolicyValueNet(model)
    learner=PolicyValueNet(model)
    weights={name:p.clone()for name,p in learner.state_dict().items()}
    file=tmp_path/'policy.pt'
    torch.save(src.state_dict(),file)
    cfg.downfall_mentor=str(file)
    cfg.downfall_mentor_sha256='0'*64
    with pytest.raises(ValueError,match="SHA-256"):load_mentor(cfg,learner,"cpu",80)
    cfg.downfall_mentor_sha256=hashlib.sha256(file.read_bytes()).hexdigest()
    rng=torch.random.get_rng_state()
    teacher=load_mentor(cfg,learner,"cpu",80)
    assert torch.equal(rng,torch.random.get_rng_state())
    assert not teacher.training and not any(p.requires_grad for p in teacher.parameters())
    assert all(torch.equal(v,weights[k]) for k,v in learner.state_dict().items())
    assert all(torch.equal(v,src.state_dict()[k]) for k,v in teacher.state_dict().items())
    assert not any(s.data_ptr()==t.data_ptr() for s,t in zip(learner.parameters(),teacher.parameters()))
    # Don't accept a weight archive with a valid digest and nonfinite values.
    old=src.state_dict()
    old['id_emb.weight'].fill_(torch.nan)
    file2=tmp_path/'bad.pt'
    torch.save(old,file2)
    cfg.downfall_mentor=str(file2)
    cfg.downfall_mentor_sha256=hashlib.sha256(file2.read_bytes()).hexdigest()
    with pytest.raises(ValueError,match="weights"):load_mentor(cfg,learner,"cpu",80)

@pytest.mark.parametrize('unit',('macro','combat','both'))
def test_reference_gradient_and_masks(unit):
    student=torch.tensor([[1000.,-1000.,-torch.inf],[.2,.7,.3],[.7,.6,-torch.inf],[.4,-torch.inf,-torch.inf]],requires_grad=True)
    teacher=torch.tensor([[-1000.,1000.,-torch.inf],[.54,.08,.1],[.5,1.2,-torch.inf],[.8,-torch.inf,-torch.inf]],requires_grad=True)
    mask=torch.tensor([False,True,False,True])
    scales=(0. if unit=='macro' else 1.25,0. if unit=='combat' else 2.5)
    before=student.detach().clone()
    loss,stats=mentor_loss(student,teacher,mask,*scales)
    loss.backward()
    assert torch.equal(student,before)
    assert not stats.requires_grad and torch.isfinite(stats).all() and teacher.grad is None
    assert torch.isfinite(student.grad).all() and not student.grad[~torch.isfinite(student)].count_nonzero()
    for i in range(len(student)):
        assert bool(student.grad[i].abs().sum()>0)==bool(i!=3 and scales[int(mask[i])])
    if scales[0]:assert student.grad[0,0]>0 and student.grad[0,1]<0
    record=mentor_summary(stats,scales,'abc')
    assert record['macro']['multi']==1 and record['combat']['multi']==2
    assert record["sha256"]=='abc' and record['loss']==float(loss.detach())
    identical,_=mentor_loss(student,student,mask,*scales)
    assert abs(float(identical.detach()))<1e-6
