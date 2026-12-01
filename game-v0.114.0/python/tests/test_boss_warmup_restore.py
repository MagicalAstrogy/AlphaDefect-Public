from types import SimpleNamespace

from sts2rl.config import TrainConfig
from sts2rl.train import restore_boss_warmup


def test_restore_boss_warmup_preserves_completed_rates_and_respects_new_schedule():
    cfg = TrainConfig.for_character("FORESTCRAFT")
    cfg.opt_warmup = 10
    saved_rate = cfg.lr * .37
    checkpoint = {
        "boss_warmup_left": 7,
        "config": cfg.to_dict(),
        "opt": {"param_groups": [{"lr": saved_rate}]},
        "muon": {"lr": saved_rate * 2},
    }
    adam = SimpleNamespace(param_groups=[{"lr": cfg.lr}])
    muon = SimpleNamespace(lr=cfg.lr)
    assert restore_boss_warmup(cfg, checkpoint, adam, muon) == 7
    assert adam.param_groups[0]["lr"] == saved_rate and muon.lr == saved_rate * 2

    cfg.opt_warmup = 5
    cfg.lr *= 2
    adam.param_groups[0]["lr"] = muon.lr = cfg.lr
    assert restore_boss_warmup(cfg, checkpoint, adam, muon) == 2
    assert adam.param_groups[0]["lr"] == muon.lr == cfg.lr
    cfg.opt_warmup = 0
    assert restore_boss_warmup(cfg, checkpoint, adam, muon) == 0
