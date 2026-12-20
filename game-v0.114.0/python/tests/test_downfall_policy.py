from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sts2rl.actor import downfall_temperatures, tempered_run_logits
from sts2rl.bridge import trajectory_revision
from sts2rl.config import TrainConfig

def config():
    return TrainConfig(downfall_full_run=True, downfall_tempered_mix=.75,
                       downfall_macro_temperature=.45, downfall_combat_temperature=.67)


def test_default_policy_and_unit_temperatures_are_exact_identity():
    x=torch.tensor([[4.,0.,-torch.inf]])
    for cfg in (TrainConfig(),SimpleNamespace(),replace(config(),downfall_macro_temperature=1.,downfall_combat_temperature=1.)):
        assert downfall_temperatures(cfg) is None
        assert tempered_run_logits(x,None,None,downfall_temperatures(cfg)) is x
    assert downfall_temperatures(config())==(.75,.45,.67)
    parsed=TrainConfig.from_args(["--downfall-tempered-mix","0.75","--downfall-macro-temperature","0.45",
                                  "--downfall-combat-temperature","0.67"])
    assert downfall_temperatures(parsed)==downfall_temperatures(config())


@pytest.mark.parametrize("key,invalid",[
    ("downfall_tempered_mix",-1.),("downfall_tempered_mix",1.01),
    ("downfall_tempered_mix",np.nan),("downfall_macro_temperature",0.),
    ("downfall_combat_temperature",np.inf),("downfall_combat_temperature",-0.5)])
def test_invalid_policy_rejected(key,invalid):
    with pytest.raises(ValueError):
        downfall_temperatures(replace(config(),**{key:invalid}))


def test_opening_experiment_remains_independent():
    cfg=config()
    cfg.downfall_opening_temperature=.7
    with pytest.raises(ValueError):downfall_temperatures(cfg)
    cfg.downfall_tempered_mix=0
    assert downfall_temperatures(cfg) is None


def independent(row,t,mix):
    pi=row.double().softmax(-1)
    cold=(row.double()/t).softmax(-1)
    return pi*(1-mix)+cold*mix


@pytest.mark.parametrize("mix",[.01,.75,1.])
def test_real_categorical_likelihood_and_masked_derivatives(mix):
    gen=torch.Generator().manual_seed(5153)
    run=torch.tensor([False,True,True,True,True,False,True,True])
    macro=torch.tensor([False,True,False,True,False,False,True,False])
    n=torch.tensor([5,1,3,4,5,2,4,3])
    pad=torch.arange(5)[None,:]>=n[:,None]
    x=(torch.randn(8,5,generator=gen)*2.5).masked_fill(pad,-torch.inf).requires_grad_()
    settings=(mix,.45,.67)
    out=tempered_run_logits(x,run.numpy(),macro.numpy(),settings)
    assert torch.equal(out[~run],x[~run])
    assert torch.equal(torch.isneginf(out),pad)
    pi=torch.distributions.Categorical(logits=out)
    acts=torch.tensor([2,0,1,1,2,0,3,2])
    orig=pi.log_prob(acts)
    perm=torch.randperm(len(n),generator=gen)
    new=x.detach().clone()+torch.randn(8,5,generator=gen)*.035
    current=tempered_run_logits(new[perm],run[perm],macro[perm],settings)
    updated=torch.distributions.Categorical(logits=current)
    ratio=torch.exp(updated.log_prob(acts[perm])-orig[perm])
    for j,i in enumerate(perm):
        t=.45 if macro[i] else .67
        alpha=mix if run[i] else 0.
        p=independent(x[i],t,alpha)
        q=independent(new[i],t,alpha)
        torch.testing.assert_close(pi.probs[i].double(),p,rtol=2e-5,atol=1e-7)
        torch.testing.assert_close(ratio[j].double(),q[acts[i]]/p[acts[i]],rtol=2e-5,atol=1e-7)
        assert pi.entropy()[i].item()==pytest.approx(float(-(p[p>0]*p[p>0].log()).sum().detach()),abs=4e-6)
    assert torch.equal(pi.probs[pad],torch.zeros_like(pi.probs[pad]))
    loss=orig.sum()+.02*pi.entropy().sum()
    loss.backward()
    assert torch.isfinite(x.grad).all() and x.grad[pad].count_nonzero()==0
    assert x.grad[1].count_nonzero()==0 and x.grad[3].norm()>0


def test_actors_cannot_send_mismatched_probabilities(monkeypatch,tmp_path):
    path=tmp_path/"game.dll"
    path.write_bytes(b"native")
    monkeypatch.setattr('sts2env.env.DEFAULT_DLL',path)
    monkeypatch.setenv('STS2_GAME_DIR',str(tmp_path))
    cfg=config()
    default=TrainConfig(downfall_full_run=True)
    base=trajectory_revision(default)
    assert trajectory_revision(replace(cfg,downfall_tempered_mix=0))==base
    revisions={trajectory_revision(c) for c in (default,cfg,replace(cfg,downfall_macro_temperature=.50),
        replace(cfg,downfall_combat_temperature=.70),replace(cfg,downfall_tempered_mix=.80))}
    assert len(revisions)==5
    assert cfg.cut_flags(evaluating=True)==default.cut_flags(evaluating=True)
