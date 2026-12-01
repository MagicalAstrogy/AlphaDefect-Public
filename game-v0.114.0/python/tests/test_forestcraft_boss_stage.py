import hashlib
import json
from pathlib import Path
import sys
import threading

import pytest
import torch

from sts2rl.archetypes import (MIXED_PHASES, PHASE_SHADOWVERSE_BOSSES, ensure_archetype_state,
                               evaluation_seeds, load_archetype_state, sample_eval_archetypes)
from sts2rl.config import TrainConfig
from sts2rl.evaluator import _finish_round
from sts2rl.train import begin_boss_stage


@pytest.mark.parametrize("resume_standard", [False, True])
def test_two_consecutive_mastery_stages_with_distinct_evaluated_weights(tmp_path, resume_standard):
    from sts2rl.archetypes import FORESTCRAFT_ALL_10
    cfg = TrainConfig.for_character("FORESTCRAFT")
    cfg.shadowverse_boss_curriculum = not resume_standard
    cfg.eval_runs = 40
    (tmp_path / "config.json").write_text(json.dumps(cfg.to_dict()))
    ensure_archetype_state(tmp_path, cfg)
    path = tmp_path / "evaluated.pt"
    stop, logged = threading.Event(), set()
    route = [["SHADOWVERSEBYDMOD_ENCOUNTER_DOWNFALL_" + tag + "_ENCOUNTER" for tag in act] for act in
             (("DRAGON_NINE",), ("RUNE_EARTH",), ("ROYAL_ENHANCE", "NIGHTMARE_MIDRANGE"))]
    policy = torch.nn.Linear(2, 3)
    def submit(v, *, break_route=False):
        state, _ = load_archetype_state(tmp_path)
        seeds = evaluation_seeds(cfg, state)
        groups, phase = sample_eval_archetypes(state, len(seeds), v)
        rows = [dict(seed=seed, tag=i, archetypes=g, finished=True, win=i < int(len(seeds)*.7 + 1e-5))
                for i, (seed, g) in enumerate(zip(seeds, groups))]
        row = dict(version=v,time=v,runs=len(rows),expected_runs=len(rows),archetypes=state["focus"],
                   archetype_epoch=state["epoch"],archetype_phase=phase,eval_cursor=state.get("eval_cursor",0),
                   archetype_results=rows,win_rate=sum(r["win"] for r in rows)/len(rows))
        if phase in MIXED_PHASES:
            with torch.no_grad():
                policy.weight.fill_(v)
            torch.save(policy.state_dict(), path)
            row["snapshot_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        if phase == PHASE_SHADOWVERSE_BOSSES:
            row["boss_source_sha256"] = state["standard_snapshot_sha256"]
            for game in rows:
                game.update(shadowverse_boss_route=route, fought_bosses=sum(route, []) if game["win"] else [])
            if break_route:
                rows[0]["fought_bosses"] = []
        _finish_round(cfg,tmp_path,row,path,logged,stop)
        _finish_round(cfg,tmp_path,row,path,logged,stop)
        return load_archetype_state(tmp_path)[0]

    for v in range(10):
        state = submit(v)
        assert stop.is_set() == (resume_standard and v == 9)
    if resume_standard:
        stop.clear()
        cfg.shadowverse_boss_curriculum = True
        (tmp_path / "config.json").write_text(json.dumps(cfg.to_dict()))
        prior = json.loads((tmp_path/"eval.jsonl").read_text().splitlines()[-1])
        path.unlink()
        _finish_round(cfg,tmp_path,prior,path,logged,stop)
        state = load_archetype_state(tmp_path)[0]
        path.write_bytes((tmp_path/"standard_mastered.pt").read_bytes())
        assert not stop.is_set()
    assert state["phase"] == PHASE_SHADOWVERSE_BOSSES and state["mastery_streak"] == state["eval_cursor"] == 0
    assert set(state["active"]) == set(FORESTCRAFT_ALL_10)
    assert not (tmp_path / "mastered.pt").exists()
    source = (tmp_path / "standard_mastered.pt").read_bytes()
    assert source == path.read_bytes()
    target = torch.nn.Linear(2,3)
    opt = torch.optim.AdamW(target.parameters())
    target(torch.ones(1,2)).sum().backward()
    opt.step()
    ema = {n: torch.zeros_like(p) for n,p in target.state_dict().items()}
    marker = begin_boss_stage(tmp_path,state,10,target,ema,opt,None)
    assert not opt.state
    for name, param in target.state_dict().items():
        torch.testing.assert_close(param,policy.state_dict()[name],rtol=0,atol=0)
        torch.testing.assert_close(ema[name],param,rtol=0,atol=0)
    (tmp_path / "boss_stage_start.json").write_text(json.dumps(marker))
    assert submit(11)["mastery_streak"] == 1
    assert submit(12,break_route=True)["mastery_streak"] == 0
    for v in (13,14,15):
        state = submit(v)
    assert stop.is_set() and state["mastered"]
    assert (tmp_path/"mastered.pt").read_bytes() == path.read_bytes() != source
    assert (tmp_path/"standard_mastered.pt").read_bytes() == source
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools/colab"))
    from verify_forestcraft_mastery import verify
    proof = verify(tmp_path)
    assert proof["version"] == 15 and proof["standard"]["version"] == 9 and proof["combinations"] == 210
