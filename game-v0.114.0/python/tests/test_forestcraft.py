"""Run against the built v0.114.0 engine with PYTHONPATH=python."""
import itertools
import json
import os
import threading
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sts2env import Sts2Env
from sts2env.protocol import ActionKind as A, DecisionKind, TokenKind, Zone
from sts2rl.archetypes import (FORESTCRAFT_ALL_10 as ALL, FORESTCRAFT_ID, FORESTCRAFT_INITIAL_4 as FOCUS,
                               ensure_archetype_state, load_archetype_state, matching_snapshots, maybe_rotate_archetypes,
                               sample_eval_archetypes, sample_train_archetypes)
from sts2rl.catalog import Catalog
from sts2rl.config import TrainConfig
from sts2rl.curriculum import CombatCurriculum, CurriculumConfig, SnapshotPools
from sts2rl.evaluator import _eval_journal, _finish_round, _weight_hash
from sts2rl.features import Ragged, collate_ragged
from sts2rl.greedy import equivalence_classes
from sts2rl.solver_pool import SolverPool


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    with (tmp_path_factory.mktemp("engine") / "stderr.log").open("w") as log, Sts2Env(labels=True, log=log) as env:
        yield env


def fixture_spec(cards=(), seed="CHECK1", **extra):
    deck = [dict(id="SHADOWVERSEBYDMOD_CARD_" + c) if isinstance(c, str) else c for c in cards]
    return dict(character=FORESTCRAFT_ID, seed=seed, ascension=0, act=0, encounter="weak",
                archetypes=FOCUS, deck=deck) | extra


def indices(obs, kind, label=""):
    return [i for i, text in enumerate(obs.labels) if obs.cand_ints[i, 0] == kind and label in text]


def choose(engine, obs, kind, label=""):
    options = indices(obs, kind, label)
    assert options, (kind, label, obs.labels)
    return engine.step(options[0])


def hand_size(o):
    return np.count_nonzero((o.tok_ints[:, 0] == TokenKind.CARD) & (o.tok_ints[:, 2] == Zone.HAND))


def test_actor_engine_memory_actions_only_on_new_episode(monkeypatch):
    from sts2env import VecEnv
    from sts2env.protocol import Obs

    if not Path("/proc/self/status").is_file():
        pytest.skip("Linux process memory accounting")
    limited, reference = VecEnv(1, recycle_anon_mib=1), VecEnv(1)
    trimmed = VecEnv(1, recycle_anon_mib=4096, trim_anon_mib=1)
    envs = (limited, reference, trimmed)
    reset_requests = []
    command = trimmed.envs[0]._proc.command

    def record_command(req):
        if req.get("op") == "reset":
            reset_requests.append(dict(req))
        return command(req)

    monkeypatch.setattr(trimmed.envs[0]._proc, "command", record_command)

    def receive():
        observations = []
        for env in envs:
            [(index, obs)] = env.recv_ready(timeout=30)
            assert index == 0 and isinstance(obs, Obs)
            observations.append(obs)
        for field in ("header", "tok_ints", "tok_feats", "tok_priv", "cand_ints", "cand_feats"):
            for obs in (observations[0], observations[2]):
                np.testing.assert_array_equal(getattr(obs, field), getattr(observations[1], field))
        return observations[0]

    try:
        original = [env.envs[0]._proc.p.pid for env in envs]
        for n, seed in enumerate(("RECYCLE-FIRST", "RECYCLE-NEXT")):
            spec = fixture_spec(["FOREST_DEFENSE"] * 8, seed=seed)
            for env in envs:
                env.send(0, {"op": "reset", "mode": "combat", "spec": spec, "privileged": True})
            obs = receive()
            pids = [env.envs[0]._proc.p.pid for env in envs]
            assert (pids[0] != original[0]) == bool(n) and pids[1:] == original[1:]
            assert bool(reset_requests[-1].get("trim_managed_heap")) == bool(n)
            for _ in range(4):
                if obs.done or not obs.num_actions:
                    break
                for env in envs:
                    env.send_step(0, 0)
                obs = receive()
                assert [env.envs[0]._proc.p.pid for env in envs] == pids
    finally:
        for env in envs:
            env.close()


@pytest.mark.parametrize("action", ["reuse", "pressure", "worker_exit"])
def test_episode_gc_preserves_one_reset_and_the_next_action(monkeypatch, action):
    from sts2env.protocol import Obs
    from sts2env import env as module
    from sts2env.env import VecEnv

    # Cross the real policy thresholds without depending on the host's CLR footprint.
    with VecEnv(1, engine="csharp", trim_anon_mib=512, recycle_anon_mib=560,
                adaptive_reset_gc=True) as candidate, VecEnv(1, engine="csharp") as reference:
        def receive(world):
            [(slot, obs)] = world.recv_ready(timeout=60)
            assert slot == 0 and isinstance(obs, Obs)
            return obs

        def compare(first, second):
            for key in ("tok_ints", "tok_feats", "tok_priv", "cand_ints", "cand_feats"):
                np.testing.assert_array_equal(getattr(first, key), getattr(second, key))

        openings = []
        command = module._Process.command
        def track(req):
            if req["op"] == "reset":
                openings.append(req["spec"]["seed"])
            return command(req)
        monkeypatch.setattr(module._Process, "command", staticmethod(track))
        spec = lambda seed: dict(op="reset", mode="combat", spec=fixture_spec(["FOREST_DEFENSE"] * 8, seed=seed))
        for world in (candidate, reference):
            world.send(0, spec("RESET-INITIAL"))
        compare(receive(candidate), receive(reference))
        old = candidate.envs[0]._proc.p
        monkeypatch.setattr(module, "_anon_kib", lambda pid: 561 * 1024)
        pressure = iter((False, action == "pressure"))
        monkeypatch.setattr(candidate._group_memory, "pressured", lambda: next(pressure))
        candidate.send(0, spec("RESET-NEXT"))
        assert candidate.pending == {0} and openings.count("RESET-NEXT") == 0
        if action == "worker_exit":
            old.kill()
            old.wait()
        with pytest.raises(RuntimeError):
            candidate.send_step(0, 0)
        reference.send(0, spec("RESET-NEXT"))
        compare(receive(candidate), receive(reference))
        assert openings.count("RESET-NEXT") == 2 and not candidate.pending
        assert (candidate.envs[0]._proc.p.pid == old.pid) == (action == "reuse")
        for world in (candidate, reference):
            world.send_step(0, 0)
        compare(receive(candidate), receive(reference))


def test_episode_gc_cooldown_and_ineffective_recovery(monkeypatch):
    from sts2env import env as module
    from types import SimpleNamespace

    world = object.__new__(module.VecEnv)
    world.envs = [SimpleNamespace(_proc=SimpleNamespace(p=SimpleNamespace(pid=23)))]
    world._group_memory = SimpleNamespace(pressured=lambda: False)
    world._trim_anon_kib, world._recycle_anon_kib = 512 * 1024, 560 * 1024
    world._trim_after, world._trim_misses, world._reset_after_gc = [0.], [0], {}
    monkeypatch.setattr(module, "_anon_kib", lambda pid: 561 * 1024)
    req = {"op": "reset", "seed": "cooldown"}
    dispatch, replaced = [], []
    monkeypatch.setattr(world, "_send_reset", lambda i, r: dispatch.append(r))
    monkeypatch.setattr(world, "_replace_at_reset", lambda i, used, why: replaced.append(why))
    receipt = b'{"op":"episode_reset_ready","committed_before":1,"committed_after":1,"pause_ms":1,"gc_ms":1}'
    assert world._prepare_actor_reset(0, req)
    world._finish_actor_reset(0, receipt)
    assert dispatch == [req] and not replaced
    assert not world._prepare_actor_reset(0, req) and not replaced
    world._trim_after[0] = 0.
    assert world._prepare_actor_reset(0, req)
    world._finish_actor_reset(0, receipt)
    assert dispatch == [req, req] and replaced == ["post_gc"]


def test_episode_gc_distinguishes_file_cache_from_group_pressure(tmp_path, monkeypatch):
    from io import StringIO
    from sts2env import env as module

    gib = 2**30
    monitor = module._GroupMemory()
    monitor.groups = [tmp_path]
    clock = [100.]
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(module, "open", lambda path: StringIO("MemAvailable: 83886080 kB\n"), raising=False)
    def put(name, value):
        (tmp_path / name).write_text(str(value))
    put("memory.max", 174 * gib)
    put("memory.high", "max")
    put("memory.current", 171 * gib)
    put("memory.stat", f"inactive_file {23 * gib}")
    put("memory.events", "high 0\nmax 0\noom 0\noom_kill 0")
    put("memory.pressure", "full avg10=0.00 avg60=0.00 avg300=0.00 total=0")
    assert not monitor.pressured()
    clock[0] += 2
    put("memory.events", "high 0\nmax 1\noom 0\noom_kill 0")
    assert monitor.pressured()
    clock[0] += 12
    assert not monitor.pressured()
    clock[0] += 2
    put("memory.stat", "inactive_file 0")
    assert monitor.pressured()
    clock[0] += 2
    put("memory.stat", f"inactive_file {23 * gib}")
    put("memory.pressure", "full avg10=2.00 avg60=0.00 avg300=0.00 total=10000")
    assert monitor.pressured()


@pytest.mark.parametrize("trim,recycle,engine", [(-1, 560, "csharp"), (512, 0, "csharp"),
                                              (560, 560, "csharp"), (512, 560, "rust")])
def test_actor_rejects_invalid_trim_threshold(trim, recycle, engine):
    from sts2env import VecEnv
    with pytest.raises(ValueError):
        VecEnv(0, engine=engine, recycle_anon_mib=recycle, trim_anon_mib=trim)


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX simulator pipes and signals")
def test_asynchronous_reset_keeps_other_simulators_running():
    import signal
    from sts2env import EngineError, VecEnv

    spec = fixture_spec(["FOREST_DEFENSE"] * 8, seed="FOREST-PIPE")
    request = {"op": "reset", "mode": "combat", "spec": spec}
    # Padding precedes the real JSON, so parsing a matching native frame also verifies complete delivery.
    large = {"padding": "妖" * 400_000, **request}
    with VecEnv(2, labels=True) as env:
        slow = env.envs[0]._proc.p
        expired = threading.Event()

        def release_slow():
            expired.set()
            if slow.poll() is None:
                os.kill(slow.pid, signal.SIGCONT)

        watchdog = threading.Timer(20, release_slow)
        watchdog.start()
        try:
            os.kill(slow.pid, signal.SIGSTOP)
            env.send(0, large)
            env.send(1, request)
            fast, = env.recv_ready(timeout=15)
            assert fast[0] == 1 and not expired.is_set() and env.pending == {0}
            os.kill(slow.pid, signal.SIGCONT)
            resumed, = env.recv_ready(timeout=15)
            assert resumed[0] == 0 and not env.pending and resumed[1].labels == fast[1].labels
            for field in ("header", "tok_ints", "tok_feats", "tok_priv", "cand_ints", "cand_feats"):
                np.testing.assert_array_equal(getattr(resumed[1], field), getattr(fast[1], field))

            os.kill(slow.pid, signal.SIGSTOP)
            env.send(0, large)
            slow.kill()
            failed, = env.recv_ready(timeout=5)
            assert failed[0] == 0 and isinstance(failed[1], EngineError) and not env.pending
            assert slow.wait(timeout=2) is not None and env.envs[0]._proc.p.pid != slow.pid
            env.send(0, request)
            replaced, = env.recv_ready(timeout=15)
            assert replaced[0] == 0 and replaced[1].labels == fast[1].labels
        finally:
            watchdog.cancel()
            if slow.poll() is None:
                os.kill(slow.pid, signal.SIGCONT)


def test_padded_actor_preserves_legal_actions_values_and_shaping(engine, monkeypatch):
    import torch
    from sts2rl.model import ModelConfig, PolicyValueNet
    from sts2rl import features
    from sts2rl.features import deck_view
    from sts2rl.tpu_actor import padded_batch

    combat = engine.reset_combat(fixture_spec(["FOREST_DEFENSE"] * 8))
    event = engine.reset_run(FORESTCRAFT_ID, 0, "TPU-PAD", archetypes=FOCUS)
    monkeypatch.setattr(features, "ATTEND", True)
    net = PolicyValueNet(ModelConfig(d=32, heads=4, layers=1, n_zones=19, macro_attend=True,
                                     oracle=True, future_content=True, value_hl=True, recycle=True)).eval()
    with torch.no_grad():
        for observations, modes in (([event], [1]), ([combat, event, deck_view(event)], [0, 1, 1])):
            b = collate_ragged(Ragged.from_obs(observations, np.array(modes)), attend=True)
            raw = net.forward_phi(b.to("cpu"))
            torch.testing.assert_close(net.policy_logits(b.to("cpu")), raw[0], rtol=0, atol=0)
            padded = padded_batch(b, 4).to("cpu")
            output = net.forward_phi(padded | {"padded_actor": True})
            count = len(observations)
            torch.testing.assert_close(output[0][:count, :b.width], raw[0], atol=1e-5, rtol=1e-5)
            assert output[0][:count, b.width:].isneginf().all()
            for actual, expected in zip(output[1:], raw[1:]):
                torch.testing.assert_close(actual[:count], expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("selected", [False, True])
def test_sent_frames_keep_terminal_health_and_probe_history(engine, selected):
    from dataclasses import replace
    from queue import Queue
    from sts2rl import actor

    combat = engine.reset_combat(fixture_spec(["FOREST_DEFENSE"] * 8))
    after = replace(combat, header=combat.header.copy())
    after.header[8] = 0
    final = replace(after, header=after.header.copy())
    final.header[4:6] = 1
    trajectory = actor.Trajectory(actor.MODE_RUN, 3, {"seed": "sent-history"})
    trajectory.hp_start, trajectory.max_hp = combat.hp, combat.max_hp
    trajectory.probe = dict(selected=selected, episode_id="test", root_id="test", split="train",
                            segments=[], reward_events=[])

    def record(frame):
        trajectory.obs.append(frame)
        for name in ("actions", "logp", "logp_mu", "values", "rewards", "vers", "phi", "sig", "det", "anc", "forced"):
            getattr(trajectory, name).append(0)
        trajectory.nv.append(float("nan"))

    record(combat)
    queue = Queue()
    actor.send_segment(trajectory, 0.25, queue, 0, after)
    segment = queue.get_nowait()[2]
    assert trajectory.seg0 == segment["len"] == 1
    assert trajectory.obs[0].decision == combat.decision
    assert trajectory.obs[0].hp == combat.hp
    assert (trajectory.obs[0] is combat) == selected
    np.testing.assert_array_equal(segment["ragged"].header[0], combat.header)
    record(after)
    cfg = TrainConfig(victory_hp_bonus=0.5, victory_hp_margin=0)
    assert actor._finish(cfg, trajectory, final, queue, 0)
    terminal = queue.get_nowait()[2]
    assert terminal["len"] == 1 and terminal["run_len"] == 2
    assert terminal["choices"]["VICTORY_HP:sum"] == combat.hp
    assert terminal["probe_terminated"]


def test_cuda_actor_indices_preserve_policy_outputs(engine):
    import torch
    from sts2rl.cuda_actor import indexed_inputs
    from sts2rl.model import ModelConfig, PolicyValueNet

    combat = engine.reset_combat(fixture_spec(["FOREST_DEFENSE"] * 8))
    event = engine.reset_run(FORESTCRAFT_ID, 0, "CUDA-INDICES", archetypes=FOCUS)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(30)
        net = PolicyValueNet(ModelConfig(d=64, heads=4, layers=2, n_zones=19, value_hl=True)).eval()
        for frames in ([combat], [event], [event, combat, event]):
            batch = collate_ragged(Ragged.from_obs(frames, np.ones(len(frames), np.int64)))
            raw = batch.to("cpu")
            expected = net.forward_phi(raw)
            indices = indexed_inputs(batch)
            raw.update({k: torch.from_numpy(v) for k, v in indices.items() if k.endswith("_rows")})
            raw["actor_core_positions"] = [
                (torch.from_numpy(indices[f"dest_{i}"]), torch.from_numpy(indices[f"src_{i}"]))
                for i in range(len(batch.groups))]
            for actual, ref in zip(net.forward_phi(raw), expected):
                torch.testing.assert_close(actual, ref, rtol=0, atol=0)


def test_cuda_actor_graph_refresh_and_prefetch(engine):
    import torch
    from sts2rl.cuda_actor import CudaActorInference
    from sts2rl.model import ModelConfig, PolicyValueNet

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA graph capture")
    device = torch.device("cuda")
    combat = engine.reset_combat(fixture_spec(["FOREST_DEFENSE"] * 8))
    event = engine.reset_run(FORESTCRAFT_ID, 0, "CUDA-PREFETCH", archetypes=FOCUS)
    batches = [Ragged.from_obs(frames, np.ones(2, np.int64)) for frames in ([combat, event], [event, combat])]
    with torch.no_grad():
        net = PolicyValueNet(ModelConfig(d=64, heads=4, layers=2, n_zones=19, value_hl=True)).to(device).eval()
        sampler = CudaActorInference(net, device, graphs=True)
        slot = sampler.prepare(batches[0])
        for i in range(8):
            if i == 6:
                assert sampler.encoder.graphs
                net.norm.bias.add_(0.25)
                sampler.encoder.weights_loaded()
            logits, values, score = sampler.forward(slot)
            acts = logits.argmax(dim=1)
            log_probs = logits.log_softmax(dim=1)
            logp = log_probs.gather(1, acts[:, None]).squeeze(1)
            output = sampler.readback(acts, logp, values, logits, return_distribution=True)
            slot = sampler.prepare(batches[(i + 1) % 2])
            cpu_acts, cpu_logp, cpu_values, cpu_probs = sampler.results(output)
            ref, ref_values, ref_score = net.forward_phi(collate_ragged(batches[i % 2]).to(device))
            torch.testing.assert_close(logits, ref, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(score, ref_score, atol=1e-4, rtol=1e-4)
            np.testing.assert_array_equal(cpu_acts, acts.cpu().numpy())
            np.testing.assert_allclose(cpu_logp, logp.cpu().numpy(), rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(cpu_values, ref_values.cpu().numpy(), rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(cpu_probs, ref.log_softmax(dim=1).cpu().numpy(), rtol=1e-4, atol=1e-4)


def test_cuda_policy_graph_handles_prefetch_and_weight_reload(engine):
    import torch
    from sts2rl.cuda_actor import CudaActorInference, PolicyGraph
    from sts2rl.model import ModelConfig, PolicyValueNet

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA graph capture")
    combat = engine.reset_combat(fixture_spec(["FOREST_DEFENSE"] * 8))
    event = engine.reset_run(FORESTCRAFT_ID, 0, "FULL-GRAPH", archetypes=FOCUS)
    batches = [Ragged.from_obs(frames, np.ones(2, np.int64))
               for frames in ([event, combat], [combat, event])]
    device = torch.device("cuda")
    with torch.no_grad():
        net = PolicyValueNet(ModelConfig(d=64, heads=4, layers=2, n_zones=19, value_hl=True)).to(device).eval()
        indexed = CudaActorInference(net, device)
        sampler = CudaActorInference(net, device, full_graphs=True)
        for _ in range(4):
            sampler.forward(sampler.prepare(batches[0]))
        first, second = (sampler.prepare(r) for r in batches)
        assert isinstance(first[0], PolicyGraph) and first[0] is second[0]
        for prepared, r in zip((first, second), batches):
            actual = sampler.forward(prepared)
            expected = indexed.forward(indexed.prepare(r))
            for output, reference in zip(actual, expected):
                torch.testing.assert_close(output, reference, rtol=1e-4, atol=1e-4)
        net.content_proj.weight.add_(0.05)
        net.norm.bias.add_(0.125)
        sampler.weights_loaded()
        prepared = sampler.prepare(batches[1])
        assert prepared[0] is second[0]
        for output, reference in zip(sampler.forward(prepared), indexed.forward(indexed.prepare(batches[1]))):
            torch.testing.assert_close(output, reference, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(os.environ.get("STS2_TEST_TPU") != "1", reason="requires a physical PJRT TPU")
def test_tpu_encounter_pool_accumulation(engine, tmp_path):
    import copy
    import torch
    from sts2rl.model import ModelConfig, PolicyValueNet
    from sts2rl.tpu_actor import open_tpu, TpuActorInference

    device = open_tpu(tmp_path)
    obs = engine.reset_run(FORESTCRAFT_ID, 10, "TPU-ENC-REGRESSION", archetypes=FOCUS, oracle=True)
    states = Ragged.from_obs([obs, obs], np.ones(2, dtype=np.int64))
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(30)
        cpu = PolicyValueNet(ModelConfig(d=64, heads=4, layers=2, n_zones=19, oracle=True)).eval()
        for emb in (cpu.enc_next, cpu.enc_bag, cpu.enc_seen):
            emb.weight.normal_(std=0.2)
        raw = collate_ragged(states)
        assert np.count_nonzero(raw.enc_dst == raw.glob_tok[0]) > 1
        expected = cpu.forward_phi(raw.to("cpu"))
        actor = TpuActorInference(copy.deepcopy(cpu).to(device), device)
        actor.weights_loaded()
        actual = actor.forward(states)
        assert torch.equal(torch.isfinite(actual[0]), torch.isfinite(expected[0]))
        for reference, output in zip(expected, actual):
            torch.testing.assert_close(output, reference, atol=2e-4, rtol=2e-4)


def test_remote_tpu_uses_learner_game_count_by_default(tmp_path, monkeypatch):
    import importlib.util
    import sys

    script = Path(__file__).resolve().parents[2] / "tools/remote/remote_actors.py"
    spec = importlib.util.spec_from_file_location("forestcraft_remote_actors", script)
    remote = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(remote)
    config = tmp_path / "learner.json"
    config.write_text(json.dumps({"actors": 8, "envs_per_actor": 30, "cuda_collector_actors": 4,
                                  "cuda_collector_envs": 24}))
    load_config = TrainConfig.from_args
    loaded = []

    def capture_config(argv):
        loaded.append(load_config(argv))
        return loaded[-1]

    class ShapeConfigured(Exception):
        pass

    def before_connect(_):
        raise ShapeConfigured

    find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: True if name == "torch_xla" else find_spec(name))
    monkeypatch.setattr(TrainConfig, "from_args", staticmethod(capture_config))
    monkeypatch.setattr(remote, "load_token", before_connect)
    monkeypatch.setenv("PJRT_DEVICE", "TPU")
    for device, override, expected in (("tpu", [], (1, 240)), ("tpu", ["--envs", "200"], (1, 200)),
                                       ("cpu", [], (10, 20)), ("cuda", [], (4, 24)),
                                       ("cuda", ["--actors", "6", "--envs", "30"], (6, 30))):
        monkeypatch.setattr(sys, "argv", [str(script), "--config", str(config), "--run-dir", str(tmp_path),
                                        "--host", "127.0.0.1", "--port", "1", "--token-file", "unused",
                                        "--device", device, *override])
        with pytest.raises(ShapeConfigured):
            remote.main()
        assert (loaded[-1].actors, loaded[-1].envs_per_actor) == expected


def test_ppo_head_routes_and_empty_vectors(engine):
    import torch
    from sts2rl.model import ModelConfig, PolicyValueNet
    from sts2rl.train import minibatches

    combat = engine.reset_combat(fixture_spec(["FOREST_DEFENSE"] * 8))
    event = engine.reset_run(FORESTCRAFT_ID, 0, "HEAD-ROUTES", archetypes=FOCUS)
    data = Ragged.from_obs([combat, event, combat], mode=np.array([0, 1, 0]))
    net = PolicyValueNet(ModelConfig(d=32, layers=1, heads=4, n_zones=19, value_hl=True, hl_detach=True))
    for indices in (np.array([2, 1, 0]), np.array([0, 2]), np.array([1])):
        _, b = next(minibatches(data, indices, len(indices), torch.device("cpu"), packed=True))
        assert b["macro"].tolist() == [i == 1 for i in indices]
        for group, mask in (("step", b["macro"]), ("cand", b["macro"][b["cand_step"]])):
            assert torch.equal(b[group + "_combat_rows"], (~mask).nonzero().flatten())
            assert torch.equal(b[group + "_macro_rows"], mask.nonzero().flatten())
        assert b["orc_step"].numel() == 0 and b["orc_step"].stride() == (1,)
        fallback = {k: v for k, v in b.items() if not k.endswith(("_combat_rows", "_macro_rows"))}
        def evaluate(batch):
            net.zero_grad(set_to_none=True)
            logits, value, _, extra = net.forward_all(batch)
            loss = logits[torch.isfinite(logits)].sum() + value.sum() + extra["hl_logits"].square().mean()
            loss.backward()
            grads = {k: p.grad.clone() for k, p in net.named_parameters() if p.grad is not None}
            return logits.detach(), value.detach(), grads
        logits, value, grads = evaluate(fallback)
        actual_logits, actual_value, actual_grads = evaluate(b)
        assert torch.equal(logits, actual_logits) and torch.equal(value, actual_value)
        assert grads.keys() == actual_grads.keys() and all(torch.equal(g, actual_grads[k]) for k, g in grads.items())
    for detach in (True, False):
        net.cfg.hl_detach = detach
        net.zero_grad(set_to_none=True)
        net.forward_all(b)[3]["hl_logits"][:, 0].sum().backward()
        assert (net.id_emb.weight.grad is None) == detach
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.value_hl_m.parameters())


def test_practice_result_uses_native_combat_victory(engine):
    from sts2env.protocol import parse

    path = Path(__file__).parent / "fixtures/forestcraft_terminal.json"
    for case in json.loads(path.read_text()):
        engine._proc.send(case["reset"])
        obs = parse(engine._proc.recv())
        won_before = obs.header[12]
        for action in case["actions"]:
            assert not obs.done and not obs.stuck and 0 <= action < obs.num_actions
            obs = engine.step(action)
        if case["case"] == "moelle_after_victory":
            assert obs.header[12] == won_before + 1 and not obs.in_combat
            assert obs.done and obs.victory and not obs.stuck
        else:
            from fixtures.forestcraft_alberta_action import follow_homecoming_selection, homecoming_has_legacy_monster_error
            assert obs.header[12] == won_before and obs.in_combat
            if homecoming_has_legacy_monster_error():
                assert obs.stuck and not obs.done and not obs.victory
            else:
                assert (obs.hp, obs.floor) == (43, 1)
                follow_homecoming_selection(engine, obs, [(43, 5), (43, 4), (43, 3), (43, 2), (43, 13),
                                                         (28, 9), (10, 7), (4, 11), (0, 0)])


@pytest.mark.parametrize("case", json.loads((Path(__file__).parent / "fixtures/forestcraft_rewards.json").read_text()),
                         ids=lambda case: case["case"])
def test_full_run_can_collect_rewards_and_continue(engine, case):
    obs = engine.reset_run(FORESTCRAFT_ID, 10, case["seed"], snapshots=True, route_summary=True, privileged=True,
                           loop_cut=True, stall_turns=12, future_content=True, oracle=True, archetypes=FOCUS)
    for action in case["actions"][:-1]:
        assert not obs.done and not obs.stuck and 0 <= action < obs.num_actions
        obs = engine.step(action)
    action = case["actions"][-1]
    victory_actions = {"countdown_victory": A.END_TURN, "distributed_attack_after_draw": A.PLAY_CARD}
    if case["case"] in victory_actions:
        assert obs.cand_ints[action, 0] == victory_actions[case["case"]]
        wins = obs.header[12]
        obs = engine.step(action)
        assert obs.header[12] == wins + 1 and obs.decision == DecisionKind.REWARDS
        obs = choose(engine, obs, A.TAKE_REWARD, "卡牌奖励")
    else:
        assert obs.labels[action] == "REROLL"
        previous = obs.labels
        obs = engine.step(action)
        assert obs.labels != previous and "REROLL" not in obs.labels
    assert obs.decision == DecisionKind.CARD_REWARD
    obs = choose(engine, obs, A.PICK_CARD_REWARD)
    assert obs.decision == DecisionKind.REWARDS
    assert choose(engine, obs, A.LEAVE).decision == DecisionKind.MAP


def test_glade_ward_finishes_the_queen_and_starts_aeonglass(engine):
    case = json.loads((Path(__file__).parent / "fixtures/forestcraft_glade_boss_pair.json").read_text())
    spec = case["spec"]
    obs = engine.reset_combat(spec)
    for action in case["actions"][:-1]:
        assert not obs.stuck and not obs.done and action < obs.num_actions
        obs = engine.step(action)
    action = case["actions"][-1]
    assert "GLADE_FRAGRANTWOOD_WARD" in obs.labels[action]
    won = obs.combats_won
    bosses = tuple(obs.header[16:18])
    obs = engine.step(action)
    assert obs.in_combat and not obs.stuck and not obs.done and obs.num_actions > 0
    assert obs.combats_won == won + 1 and obs.header[23] == 1 and tuple(obs.header[16:18]) == bosses

    def pass_turns(frame):
        for _ in range(100):
            if frame.done or frame.stuck:
                break
            action = next((i for i in range(frame.num_actions)
                           if frame.cand_ints[i, 0] in (A.END_TURN, A.CONFIRM_SELECTION)), 0)
            frame = engine.step(action)
        assert frame.done and not frame.stuck and not frame.victory
        return frame

    assert pass_turns(obs).header[23] == 1
    assert pass_turns(engine.reset_combat({**spec, "hp": 1})).header[23] == 0


def test_eradicating_arrow_finishes_aeonglass_and_starts_test_subject(engine):
    from sts2env.protocol import parse

    case = json.loads((Path(__file__).parent / "fixtures/forestcraft_arrow_boss_pair.json").read_text())
    arrow = case.pop("arrow")
    engine._proc.send(dict(op="reset", mode="combat", labels=True, keep_top=True, **case))
    obs = parse(engine._proc.recv())
    assert obs.hp == 88 and "ERADICATING_ARROW" in obs.labels[arrow]
    wins, bosses = obs.combats_won, tuple(obs.header[16:18])
    obs = engine.step(arrow)
    assert obs.in_combat and obs.hp == 33 and not obs.stuck and not obs.done
    assert obs.combats_won == wins + 1 and obs.header[23] == 1 and tuple(obs.header[16:18]) == bosses
    # The second boss can still defeat the player after the first boss's native reward resolves.
    for _ in range(10):
        if obs.done or obs.stuck:
            break
        action = next((i for i, row in enumerate(obs.cand_ints) if row[0] in (A.END_TURN, A.CONFIRM_SELECTION)), 0)
        obs = engine.step(action)
    assert obs.done and not obs.stuck and not obs.victory and obs.hp == 0 and obs.header[23] == 1


def test_lycoris_victory_releases_first_boss_rewards(engine):
    case = json.loads((Path(__file__).parent / "fixtures/forestcraft_lycoris_boss.json").read_text())
    obs = engine.reset_run(FORESTCRAFT_ID, 10, case["seed"], snapshots=True, route_summary=True,
                           loop_cut=True, stall_turns=25, archetypes=FOCUS, replay=case["actions"][:-1])
    action = case["actions"][-1]
    assert obs.act == 0 and obs.floor == 17 and obs.cand_ints[action, 0] == A.END_TURN
    wins = obs.combats_won
    obs = engine.step(action)
    assert obs.combats_won == wins + 1 and obs.decision == DecisionKind.REWARDS and not obs.done
    obs = choose(engine, obs, A.TAKE_REWARD, "卡牌奖励")
    assert obs.decision == DecisionKind.CARD_REWARD
    obs = choose(engine, obs, A.PICK_CARD_REWARD)
    assert obs.decision == DecisionKind.REWARDS
    obs = choose(engine, obs, A.LEAVE)
    assert obs.act == 1 and obs.decision == DecisionKind.MAP and not obs.done


def test_final_boss_rewards_and_ending_after_moelle(engine):
    case = json.loads((Path(__file__).parent / "fixtures/forestcraft_final_room.json").read_text())
    obs = engine.reset_run(FORESTCRAFT_ID, 10, case["seed"], snapshots=True, route_summary=True,
                           loop_cut=True, stall_turns=25, archetypes=FOCUS, replay=case["actions"][:-1])
    assert obs.floor == 49 and obs.decision == DecisionKind.CARD_SELECT
    wins = obs.header[12]
    action = case["actions"][-1]
    assert obs.cand_ints[action, 0] == A.SELECT_CARD
    obs = engine.step(action)
    assert obs.header[12] == wins + 1 and obs.decision == DecisionKind.REWARDS and obs.hp == 41
    obs = choose(engine, obs, A.LEAVE)
    for _ in range(3):
        assert obs.decision == DecisionKind.EVENT and obs.num_actions == 1 and not obs.done
        obs = engine.step(0)
    assert obs.done and obs.victory and not obs.stuck


def test_amulet_reservation_and_clone(engine):
    obs = engine.reset_combat(fixture_spec(["DARKHAVEN_GRACE", "FOREST_ATTACK", "FOREST_DEFENSE"]))
    obs = choose(engine, obs, A.PLAY_CARD, "DARKHAVEN")
    assert engine.snapshot(0)["objects"] > 0
    def click(o):
        selected = choose(engine, o, A.CLICK_AMULET)
        after = choose(engine, selected, A.SELECT_CARD)
        assert not indices(after, A.CLICK_AMULET)
        assert len(indices(choose(engine, after, A.END_TURN), A.CLICK_AMULET)) == 1
        return after
    first = click(obs)
    second = click(engine.restore(0))
    np.testing.assert_array_equal(first.tok_feats, second.tok_feats)
    engine.drop(0)


@pytest.mark.parametrize("limit,relics", [(13, []), (15, ["SHADOWVERSEBYDMOD_RELIC_CHARGED_FORESTCRAFT_STARTING_RELIC"])])
def test_draw_preview_and_actual_cap(engine, limit, relics):
    obs = engine.reset_combat(fixture_spec(["FOREST_DEFENSE"] * 35, relics=["BAG_OF_PREPARATION"] * 3 + relics,
                                          potions=["SWIFT_POTION", "SWIFT_POTION"]))
    assert obs.header[0] == 30 and hand_size(obs) >= 10
    for _ in range(2):
        old = hand_size(obs)
        assert obs.header[27] == limit - old
        idx = indices(obs, A.USE_POTION, "SWIFT")[0]
        assert obs.cand_feats[idx, 13] == min(3, limit - old)
        obs = engine.step(idx)
        assert hand_size(obs) == min(old + 3, limit)


def test_fusion_cancel_single_material_and_automatic_fusion(engine):
    obs = engine.reset_combat(fixture_spec(["TERRORFORMER", "FOREST_ATTACK"]))
    choice = choose(engine, obs, A.FUSE_CARD)
    assert len(indices(choice, A.SELECT_CARD)) == 1
    cancelled = choose(engine, choice, A.CONFIRM_SELECTION)
    assert hand_size(cancelled) == 2 and not indices(cancelled, A.FUSE_CARD)
    reopened = choose(engine, choose(engine, cancelled, A.END_TURN), A.FUSE_CARD)
    fused = choose(engine, reopened, A.SELECT_CARD)
    assert hand_size(fused) == 1 and not indices(fused, A.FUSE_CARD)
    obs = engine.reset_combat(fixture_spec(["LEGACY_GEM_LIGHT"] * 2 + ["FOREST_DEFENSE", "FOREST_ATTACK"],
                                          potions=["GAMBLERS_BREW"]))
    after = choose(engine, obs, A.FUSE_CARD, "LEGACY_GEM_LIGHT")
    assert after.decision == DecisionKind.COMBAT and not indices(after, A.FUSE_CARD, "LEGACY_GEM_LIGHT")
    selection = choose(engine, after, A.USE_POTION)
    assert choose(engine, selection, A.CONFIRM_SELECTION).decision == DecisionKind.COMBAT


def test_vessel_seal_exact_power_and_energy(engine):
    engine.reset_combat(fixture_spec(["PURGATION_BLESSING"] + ["FOREST_DEFENSE"] * 10,
                                    relics=["SHADOWVERSEBYDMOD_RELIC_VESSEL_RELIC"]))
    snap = json.loads(engine.player()["snapshot"])
    vessel = next(r for r in snap["relics"] if r["id"].endswith("VESSEL_RELIC"))
    next(p for p in vessel["props"]["ints"] if p["name"] == "PortalcraftCardsAdded")["value"] = 10
    spec = fixture_spec(player_snapshot=json.dumps(snap))
    full = engine.reset_combat(spec)
    idx = indices(full, A.RIGHT_CLICK_POWER, "VESSEL_SEAL")[0]
    actor, target, power = full.cand_ints[idx, 1:4]
    assert full.tok_ints[actor, 0] == TokenKind.CREATURE and target == -1 and power > 1
    used = engine.step(idx)
    assert not indices(used, A.RIGHT_CLICK_POWER, "VESSEL_SEAL")
    assert hand_size(used) == hand_size(full) + 1
    spent = choose(engine, engine.reset_combat(spec), A.PLAY_CARD, "FOREST_DEFENSE")
    assert not indices(spent, A.RIGHT_CLICK_POWER, "VESSEL_SEAL")


def test_minions_and_liam_group_target(engine):
    liam = dict(id="SHADOWVERSEBYDMOD_CARD_LIAM_CRAZED_CREATOR", upgrades=1)
    obs = engine.reset_combat(fixture_spec(["SYNCHRONOUS_HEARTS", liam], relics=["LANTERN"], potions=["ENERGY_POTION"]))
    summoned = choose(engine, obs, A.PLAY_CARD, "SYNCHRONOUS")
    acts = indices(summoned, A.RIGHT_CLICK_POWER, "MINION_ATTACK_ACTION")
    target = summoned.cand_ints[acts[0], 2]
    pair = [i for i in acts if summoned.cand_ints[i, 2] == target]
    assert len(pair) == 2 and len(set(summoned.cand_ints[pair, 1])) == 2
    assert all(summoned.tok_ints[p, 0] == TokenKind.CREATURE for p in summoned.cand_ints[pair, 1])
    assert np.all(summoned.cand_ints[pair, 3] > 1)
    batch = collate_ragged(Ragged.from_obs([summoned]))
    np.testing.assert_array_equal(batch.cand_a[pair], summoned.cand_ints[pair, 1])
    np.testing.assert_array_equal(batch.cand_b[pair], target)
    classes = equivalence_classes(summoned)
    assert classes[pair[0]] != classes[pair[1]]
    # Same contents and instance features still cannot merge two distinct actors.
    a, b = summoned.cand_ints[pair, 1]
    summoned.tok_ints = summoned.tok_ints.copy()
    summoned.tok_feats = summoned.tok_feats.copy()
    summoned.cand_feats = summoned.cand_feats.copy()
    summoned.tok_ints[b] = summoned.tok_ints[a]
    summoned.tok_feats[b] = summoned.tok_feats[a]
    summoned.cand_feats[pair[1]] = summoned.cand_feats[pair[0]]
    assert equivalence_classes(summoned)[pair[0]] != equivalence_classes(summoned)[pair[1]]
    charged = choose(engine, summoned, A.USE_POTION)
    puppets = choose(engine, charged, A.PLAY_CARD, "LIAM")
    choices = indices(puppets, A.PLAY_CARD, "ENHANCED_PUPPET")
    assert len(choices) == len(set(puppets.cand_ints[choices, 1])) == 3
    assert np.all(puppets.cand_ints[choices, 2] == -1)
    assert len(indices(engine.step(choices[0]), A.PLAY_CARD, "ENHANCED_PUPPET")) == 2


def test_all_210_pools_match_real_game(engine):
    catalog = Catalog()
    cur = CombatCurriculum(catalog, CurriculumConfig.for_character("FORESTCRAFT"))
    assert set(cur.potions) == set(catalog.potion_pool(["IRONCLAD_POTION_POOL", "SHARED_POTION_POOL"], ("Common", "Uncommon", "Rare")))
    for i, active in enumerate(itertools.combinations(ALL, 4)):
        seed = f"POOL-{i}"
        engine.reset_combat(fixture_spec(["FOREST_DEFENSE"], seed=seed, archetypes=list(active)))
        data = json.loads(engine.player()["snapshot"])["archetype_run_data"]
        py_pool = set(itertools.chain.from_iterable(cur.cards_for(active, seed=seed).values()))
        assert set(data["ResolvedActiveArchetypeIds"]) == set(active)
        assert data["FullCardPoolEnabled"] and data["NostalgicCardsEnabled"]
        assert py_pool == set(data["ResolvedAvailableCardIds"]), (active, seed)
        assert not any(catalog.entities["CARD." + cid]["multiplayer_constraint"] == "MultiplayerOnly" for cid in py_pool)
    for sample in [cur.sample(1, **kwargs) for kwargs in ({}, {"boss_fraction": 1}, {"mix_fraction": 1})]:
        pool = cur.cards_for(sample["archetypes"], seed=sample["seed"])
        ids = set(itertools.chain.from_iterable(pool.values()))
        assert all(card["id"] in ids or catalog.entities["CARD." + card["id"]]["rarity"] in {"Basic", "Curse"}
                   for card in sample["deck"])


def test_snapshot_replays_preserve_pool(engine, tmp_path):
    active = ["natura", "machina", "wood", "beast"]
    engine.reset_combat(fixture_spec(["FOREST_DEFENSE"], archetypes=active))
    snapshot = engine.player()["snapshot"]
    data = json.loads(snapshot)["archetype_run_data"]
    assert data["ResolvedRandomPoolCardIds"] and data["ResolvedPoolChecksum"]
    cfg = TrainConfig.for_character("FORESTCRAFT")
    cfg.run_dir = str(tmp_path)
    cfg.solver_export_every_s = [1, 1, 1]
    solver = SolverPool(cfg, 0)
    solver.maybe_export({"act": 0, "room": "Boss", "encounter": "weak"}, snapshot)
    entry = json.loads(next(solver.pending.glob("*.json")).read_text())
    assert entry["spec"]["archetypes"] == active
    engine.reset_combat(entry["spec"] | {"archetypes": FOCUS, "seed": "REPLAY"})
    assert json.loads(engine.player()["snapshot"])["archetype_run_data"] == data
    engine.reset_run(FORESTCRAFT_ID, 0, "ACT-REPLAY", archetypes=FOCUS,
                     act_start={"Act": 1, "Player": snapshot, "History": "[]", "Events": "[]"})
    assert json.loads(engine.player()["snapshot"])["archetype_run_data"] == data


def test_run_identity_lifetime_and_saved_slot():
    with Sts2Env() as env:
        first = env.reset_run(FORESTCRAFT_ID, 10, "FOREST-IDENTITIES", archetypes=FOCUS)
        original = env.snapshot(0)
        expected = env.step(0)
        for _ in range(12):
            env.reset_run(FORESTCRAFT_ID, 10, "FOREST-IDENTITIES", archetypes=FOCUS)
        # Clone counts the live gameplay graph, including RitsuLib's model identity tables.
        # A retained starting deck adds over 1,100 reachable objects per reset on v0.114.
        assert env.snapshot(1)["objects"] < original["objects"] * 1.1
        restored = env.restore(0)
        assert restored.decision == first.decision
        actual = env.step(0)
        for field in ("header", "tok_ints", "tok_feats", "cand_ints", "cand_feats"):
            np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))


def test_config_and_sampling(tmp_path):
    cfg = TrainConfig.from_args(["--character", "FORESTCRAFT"])
    assert cfg.run_dir == "runs/forestcraft" and cfg.rolling_archetypes
    assert cfg.model.n_zones == 19 and cfg.model.vocab_size == 8192
    assert cfg.full_card_pool and cfg.nostalgic_cards
    cfg.run_fraction = .01
    assert [cfg.run_env_count(i) for i in (0, 1, 2)] == [0, 1, 1]
    cfg.run_fraction = 0
    assert cfg.run_env_count(1) == 0
    st = ensure_archetype_state(tmp_path, cfg)
    assert st["focus"] == FOCUS
    cfg.archetype_rotate_winrate = .75
    assert ensure_archetype_state(tmp_path, cfg)["rotate_winrate"] == .75
    with pytest.raises(ValueError, match="FORES"):
        ensure_archetype_state(tmp_path, TrainConfig.for_character("DEFECT"))
    st.update(focus=ALL[1:5], retired=ALL[:1])
    rng = np.random.default_rng(31)
    samples = [sample_train_archetypes(st, rng) for _ in range(4000)]
    review = [a for a, k in samples if k == "review"]
    assert 700 < len(review) < 900
    assert all(len(set(a)) == 4 and ALL[0] in a for a in review)


def test_rotation_does_not_replace_scheduled_combinations_with_old_snapshots(engine):
    engine.reset_combat(fixture_spec(["FOREST_DEFENSE"]))
    saved = engine.player()["snapshot"]
    pool = SnapshotPools(8)
    for act in range(3):
        pool.add(dict(act=act, room="Boss", encounter="boss"), saved)
    focus = ALL[1:5]
    state = dict(phase="frontier", focus=focus, retired=ALL[:1], all_archetypes=ALL, review_prob=.2)
    cur = CombatCurriculum(Catalog(), CurriculumConfig.for_character(FORESTCRAFT_ID), seed=491)
    cur.set_archetypes(focus)
    schedule_rng = np.random.default_rng(932)
    scheduled = [sample_train_archetypes(state, schedule_rng)[0] for _ in range(1000)]
    assert 750 < sum(a == focus for a in scheduled) < 850
    for selected in itertools.chain(scheduled, itertools.combinations(ALL, 4)):
        spec = cur.sample(.5, boss_fraction=1, pools=pool, real_share=1, archetypes=selected)
        assert set(spec["archetypes"]) == set(selected)
        if set(selected) == set(FOCUS):
            assert spec["player_snapshot"] == saved
        else:
            assert "player_snapshot" not in spec and spec["deck"]
    assert all(len(bosses) == 1 and bosses[0]["snap"] == saved for bosses in pool.boss)


def test_specialist_replays_select_and_restore_the_matching_snapshot(engine, tmp_path):
    cur = CombatCurriculum(Catalog(), CurriculumConfig.for_character(FORESTCRAFT_ID), seed=24)
    cur.boss_act_probs = (0, 0, 1)
    pool = SnapshotPools(16)
    focus = ALL[1:5]
    starts, problems = [], []
    cfg = TrainConfig.for_character("FORESTCRAFT")
    cfg.run_dir = str(tmp_path)
    solver = SolverPool(cfg, 0)
    for i, active in enumerate((FOCUS, focus)):
        engine.reset_combat(fixture_spec(["FOREST_DEFENSE"], archetypes=active))
        snap = engine.player()["snapshot"]
        for room in ("Monster", "Elite", "Boss"):
            # The earlier label can disagree with the selection inside an imported snapshot.
            pool.add(dict(act=2, room=room, encounter="boss"), snap, archetypes=FOCUS,
                     second=(room == "Boss"), next_encounter="SECOND")
        pool.add_probe(2, snap, None)
        starts.append(dict(Act=2, Player=snap, History="[]", Events="[]", _archetypes=active))
        problems.append(dict(encounter="boss", next="SECOND", snap=snap, archetypes=active, id=str(i)))
        with solver.labeled.open("a") as f:
            f.write(json.dumps(dict(id=str(i), act=2, win=True,
                                    spec=dict(player_snapshot=snap, archetypes=FOCUS))) + "\n")
    solver.refresh()
    selected = list(reversed(focus))
    for opts, field in [({"second_share": 1}, "second"), ({"probe_share": 1}, "probe"),
                        ({"chain_share": 1}, "next_encounter"), ({"solver": solver, "solver_share": 1}, "cert")]:
        spec = cur.sample(.5, boss_fraction=1, pools=pool, real_share=1, archetypes=selected, **opts)
        assert spec[field] and spec["player_snapshot"] == snap and spec["archetypes"] == focus
    for elite in (0, 1):
        assert cur._fight(pool, 2, elite, selected)["player_snapshot"] == snap
    assert cur.chain_problem(problems, np.array([.99, .01]), selected)["player_snapshot"] == snap
    assert cur.chain_problem(problems, np.array([.99, .01]), ALL[-4:]) is None
    assert solver.sample(2, cur.rng, 1, ALL[-4:]) is None
    candidates = matching_snapshots(starts, selected, "_archetypes")
    assert candidates == [starts[1]] and not matching_snapshots(starts, ALL[-4:], "_archetypes")
    ast = {k: v for k, v in candidates[0].items() if k != "_archetypes"}
    engine.reset_run(FORESTCRAFT_ID, 0, "REPLAY-FOUR", archetypes=selected, act_start=ast)
    assert json.loads(engine.player()["snapshot"])["archetype_run_data"] == json.loads(snap)["archetype_run_data"]


def test_curriculum_recovery_and_exact_mastery(tmp_path):
    cfg = TrainConfig.for_character("FORESTCRAFT")
    cfg.eval_runs = 40
    ensure_archetype_state(tmp_path, cfg)
    def record(v, rate, n):
        st, _ = load_archetype_state(tmp_path)
        picks, phase = sample_eval_archetypes(st, n, v)
        wins = round(rate * n)
        rows = [dict(tag=i, seed=f"EVAL{i:03d}", archetypes=a, finished=True, win=i < wins) for i, a in enumerate(picks)]
        return dict(version=v, time=v, runs=n, expected_runs=n, win_rate=wins/n, archetypes=list(st["focus"]),
                    archetype_phase=phase, archetype_epoch=st["epoch"], eval_cursor=st.get("eval_cursor", 0),
                    archetype_results=rows)
    for v in range(7):
        row = record(v, .7, 40)
        ev = maybe_rotate_archetypes(tmp_path, cfg, row)
        assert ev == maybe_rotate_archetypes(tmp_path, cfg, row)
        assert ev["event"] == ("frontier_rotate" if v < 6 else "enter_all_unlocked")
    # An interrupted round and a misassigned seed cannot count or move the cursor.
    partial = record(7, .9, 40)
    partial["archetype_results"][0]["finished"] = False
    assert maybe_rotate_archetypes(tmp_path, cfg, partial) is None
    invalid = record(8, .9, 40)
    invalid["archetype_results"][0]["archetypes"] = invalid["archetype_results"][1]["archetypes"]
    maybe_rotate_archetypes(tmp_path, cfg, invalid)
    st, _ = load_archetype_state(tmp_path)
    assert st["eval_cursor"] == st["mastery_streak"] == 0
    # Test a cycle cut across evaluation boundaries and an evaluator restart.
    a, _ = sample_eval_archetypes(st, 40, 9)
    b, _ = sample_eval_archetypes(dict(st, eval_cursor=40), 170, 100)
    assert len({tuple(x) for x in a + b}) == 210
    snap = tmp_path / "eval.pt"
    log, _ = _eval_journal(tmp_path / "eval.jsonl")
    stop = threading.Event()
    for v in (9, 10, 11):
        snap.write_bytes(f"evaluated-v{v}".encode())
        row = record(v, .7, 210)
        row["snapshot_sha256"] = _weight_hash(snap)
        if v == 11:
            maybe_rotate_archetypes(tmp_path, cfg, row)  # crash between state and eval.jsonl
            with (tmp_path / "eval.jsonl").open("ab") as f:
                f.write(b'{"version":')
            log, tail = _eval_journal(tmp_path / "eval.jsonl")
            assert tail["version"] == 10
        _finish_round(cfg, tmp_path, row, snap, log, stop)
        _finish_round(cfg, tmp_path, row, snap, log, stop)
        assert stop.is_set() == (v == 11)
    assert (tmp_path / "mastered.pt").read_bytes() == b"evaluated-v11"
    st, _ = load_archetype_state(tmp_path)
    assert st["mastery_streak"] == 3 and st["eval_cursor"] == 630
    assert len((tmp_path / "archetype_rotations.jsonl").read_text().splitlines()) == 8
    assert len((tmp_path / "eval.jsonl").read_text().splitlines()) == 3


def test_calibrator_replaces_unplayable_observations(monkeypatch):
    import calibrate
    good = SimpleNamespace(done=False, stuck=False, num_actions=2)
    stuck = SimpleNamespace(done=False, stuck=True, num_actions=2)
    empty = SimpleNamespace(done=False, stuck=False, num_actions=0)
    done = SimpleNamespace(done=True, stuck=False, num_actions=0)
    class Batch:
        envs = [SimpleNamespace(reset_combat=lambda spec: good) for _ in range(4)]
        def reset(self, specs):
            return [stuck, empty, done, good]
        def step(self, actions):
            assert all(a is None or a in (0, 1) for a in actions)
            return [good if a is not None else None for a in actions]
    monkeypatch.setattr(calibrate, "VecEnv", lambda n: nullcontext(Batch()))
    assert calibrate.sample_obs(5, SimpleNamespace(sample=lambda p: {})) == [good] * 5


def test_forestcraft_mechanic_transitions(engine):
    vocab = engine.vocab()
    def mechanics(o):
        rows = np.flatnonzero((o.tok_ints[:, 0] == TokenKind.COMBAT_STAT) & (o.tok_feats[:, 0] == 5))
        assert len(rows) == 1
        return o.tok_feats[rows[0]]
    def power_keys(o):
        return {vocab[row[1]] for row in o.tok_ints if row[0] == TokenKind.POWER}
    o = engine.reset_combat(fixture_spec(["FOREST_DEFENSE", "FORBIDDEN_DARKMAGE", "PRUDENT_TANUKI",
                                          "MIRACLE_OF_LOVE", "RUFLET_PRIMEVAL_FAIRY"], seed="CHECK2"))
    assert "CARDMOD:ENHANCE_ACTIVE" in power_keys(o)
    o = choose(engine, o, A.PLAY_CARD, "RUFLET")
    assert mechanics(o)[8] == 1
    assert {"CARDMOD:CRYSTALLIZE_ACTIVE", "CARDMOD:ACCELERATE_ACTIVE"} <= power_keys(o)
    o = choose(engine, o, A.PLAY_CARD, "FORBIDDEN_DARKMAGE")
    assert mechanics(o)[7] == 1
    o = choose(engine, o, A.PLAY_CARD, "PRUDENT_TANUKI")
    assert mechanics(o)[4] >= 3
    mode = choose(engine, o, A.PLAY_CARD, "MIRACLE")
    assert len(indices(mode, A.SELECT_CARD)) == 2
    assert choose(engine, mode, A.SELECT_CARD).decision == DecisionKind.COMBAT

    o = engine.reset_combat(fixture_spec(["VERDANT_PRAYER", "FOREST_DEFENSE", "FOREST_ATTACK"], seed="CHECK2"))
    assert not indices(o, A.EVOLVE_CARD)
    o = choose(engine, o, A.PLAY_CARD, "VERDANT_PRAYER")
    o = choose(engine, o, A.EVOLVE_CARD, "FOREST_DEFENSE")
    assert not indices(o, A.SUPER_EVOLVE_CARD)
    o = choose(engine, o, A.END_TURN)
    engine.snapshot(0)
    upgraded = choose(engine, o, A.SUPER_EVOLVE_CARD, "FOREST_ATTACK")
    assert tuple(mechanics(upgraded)[1:4]) == (0, 0, 0)
    restored = engine.restore(0)
    assert tuple(mechanics(restored)[1:4]) == (0, 1, 1) and indices(restored, A.SUPER_EVOLVE_CARD)
    engine.drop(0)


def test_evaluator_commits_real_fixed_seed_results(tmp_path, monkeypatch):
    import multiprocessing as mp
    import time
    import torch
    from sts2rl.evaluator import run_evaluator
    from sts2rl.model import PolicyValueNet

    cfg = TrainConfig.for_character("FORESTCRAFT")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    cfg.run_dir = str(tmp_path)
    cfg.model.d, cfg.model.layers, cfg.model.heads = 48, 1, 4
    cfg.eval_runs, cfg.eval_combats = 2, 0
    cfg.eval_workers = cfg.eval_envs = 1
    cfg.eval_nice = 0
    cfg.loop_cut, cfg.stall_turns = True, 12
    ensure_archetype_state(tmp_path, cfg)
    weights = tmp_path / "weights.pt"
    torch.manual_seed(7)
    torch.save(dict(version=1, progress=0., state=PolicyValueNet(cfg.model).state_dict()), weights)
    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    worker = ctx.Process(target=run_evaluator, args=(cfg, str(weights), str(tmp_path), stop))
    worker.start()
    try:
        deadline = time.monotonic() + 100
        while worker.is_alive() and time.monotonic() < deadline and not (tmp_path / "eval.jsonl").exists():
            time.sleep(.2)
        error = tmp_path / "eval_error.txt"
        assert not error.exists(), error.read_text()
        _, row = _eval_journal(tmp_path / "eval.jsonl")
        assert row and row["runs"] == 2
        assert {(r["seed"], tuple(r["archetypes"]), r["finished"]) for r in row["archetype_results"]} == {
            (s, tuple(FOCUS), True) for s in ("EVAL000", "EVAL001")}
    finally:
        stop.set()
        worker.join(timeout=15)
        if worker.is_alive():
            worker.kill()
            worker.join()


def test_trajectory_compression_preserves_learner_frames(engine, tmp_path):
    import queue
    from sts2rl.bridge import BridgeServer, encode, traj_loop

    obs = engine.reset_combat(fixture_spec(["FOREST_DEFENSE"] * 8))
    item = ("traj", 600, {"len": 12, "ragged": Ragged.from_obs([obs] * 12), "values": np.arange(12, dtype=np.float32)})
    wire = encode(item)
    received = queue.Queue()
    token = bytes(range(32))
    bridge = BridgeServer("127.0.0.1", 0, token, received.put, tmp_path / "weights")
    try:
        for level in (1, 6):
            messages, stop, status = queue.Queue(), threading.Event(), {}
            messages.put(item)
            args = ("127.0.0.1", bridge.sock.getsockname()[1], token, messages, stop, status)
            worker = threading.Thread(target=traj_loop, args=args if level == 1 else (*args, level), daemon=True)
            worker.start()
            try:
                assert encode(received.get(timeout=8)) == wire
            finally:
                stop.set()
                worker.join(3)
            assert not worker.is_alive() and status["trajectory_compression_level"] == level
            size = len(encode(item, compression_level=level))
            assert status["sent"] == 1 and status["sent_mb"] * 2**20 == size
            if level == 6:
                assert size < len(wire)
    finally:
        bridge.sock.close()


def test_trajectory_revision_tracks_the_boss_mod_in_the_actor_game_directory(tmp_path, monkeypatch):
    from hashlib import sha256

    from sts2env import env
    from sts2rl.bridge import trajectory_revision

    engine = tmp_path / "Sts2Headless.dll"
    engine.write_bytes(b"engine")
    monkeypatch.setattr(env, "DEFAULT_DLL", engine)
    monkeypatch.setattr(env, "DEFAULT_GAME_DIR", tmp_path / "default-game")
    monkeypatch.delenv("STS2_GAME_DIR", raising=False)
    assert trajectory_revision() == sha256(b"engine").hexdigest()

    game = tmp_path / "collector-game"
    mod = game / "mods" / "shadowversebydmod" / "shadowversebydmod.dll"
    mod.parent.mkdir(parents=True)
    mod.write_bytes(b"original")
    monkeypatch.setenv("STS2_GAME_DIR", str(game))
    original = trajectory_revision()
    mod.write_bytes(b"fixed")
    fixed = trajectory_revision()
    assert fixed != original
    assert fixed == trajectory_revision()
    engine.write_bytes(b"new-engine")
    assert trajectory_revision() != fixed


@pytest.mark.parametrize(("sampler_revision", "learner_revision", "accepted"), [
    ("a" * 64, "a" * 64, True),
    ("a" * 64, "b" * 64, False),
    (None, "a" * 64, False),
    ("a" * 64, None, False),
])
def test_whole_run_trajectories_require_a_matching_native_revision(tmp_path, sampler_revision, learner_revision, accepted):
    import queue
    import time
    from sts2rl.bridge import BridgeServer, traj_loop

    msg = ("traj", 900, {"len": 1})
    received, outgoing = queue.Queue(), queue.Queue()
    outgoing.put(msg)
    stop, status = threading.Event(), {}
    token = bytes(range(32))
    bridge = BridgeServer("127.0.0.1", 0, token, received.put, tmp_path / "weights", native_revision=learner_revision)
    worker = threading.Thread(target=traj_loop,
                              args=("127.0.0.1", bridge.sock.getsockname()[1], token, outgoing, stop, status),
                              kwargs={"native_revision": sampler_revision}, daemon=True)
    worker.start()
    try:
        if accepted:
            assert received.get(timeout=5) == msg
        else:
            deadline = time.monotonic() + 5
            while bridge.stats()["remote_bad"] == 0 and time.monotonic() < deadline:
                time.sleep(.01)
            assert bridge.stats()["remote_bad"] == 1
            assert received.empty()
            if sampler_revision is not None:
                assert outgoing.get_nowait() == msg
    finally:
        stop.set()
        worker.join(2)
        bridge.sock.close()
    assert not worker.is_alive()


def test_collector_follows_the_learner_curriculum(tmp_path):
    import time
    from sts2rl.archetypes import state_path
    from sts2rl.bridge import BridgeServer, archetypes_loop

    cfg = TrainConfig.for_character("FORESTCRAFT")
    leader, collector = tmp_path / "learner", tmp_path / "sampler"
    ensure_archetype_state(leader, cfg)
    token = bytes(range(32))
    bridge = BridgeServer("127.0.0.1", 0, token, lambda _: None, tmp_path / "weights", state_path(leader))
    stop, status = threading.Event(), {}
    worker = threading.Thread(target=archetypes_loop,
                              args=("127.0.0.1", bridge.sock.getsockname()[1], token, collector, cfg.character, stop, status),
                              daemon=True)
    worker.start()
    try:
        for epoch in (0, 1):
            deadline = time.monotonic() + 8
            while status.get("archetype_epoch") != epoch and time.monotonic() < deadline:
                time.sleep(.05)
            received, _ = load_archetype_state(collector)
            assert received == load_archetype_state(leader)[0]
            if epoch == 0:
                row = dict(version=1, time=1, runs=48, win_rate=1., archetypes=FOCUS,
                           archetype_epoch=0, archetype_phase="frontier", res="1" * 48, stuck=0)
                assert maybe_rotate_archetypes(leader, cfg, row)["event"] == "frontier_rotate"
    finally:
        stop.set()
        worker.join(timeout=5)
        bridge.sock.close()


def test_mixed_device_assignment_only_changes_the_selected_local_actors():
    cfg = TrainConfig.for_character(FORESTCRAFT_ID)
    cfg.actors, cfg.actor_device = 8, "cuda"
    assert all(cfg.for_local_actor(r) is cfg for r in range(8))
    cfg.local_cpu_actors, cfg.local_cpu_actor_threads = 2, 2
    assert all(cfg.for_local_actor(r) is cfg for r in range(6))
    for r in (6, 7):
        assert (cfg.for_local_actor(r).actor_device, cfg.for_local_actor(r).actor_threads) == ("cpu", 2)
    assert cfg.actor_device == "cuda"
    cfg.local_cpu_actors = 9
    with pytest.raises(ValueError):
        cfg.for_local_actor(0)


def test_core_reservation_keeps_visible_siblings_together(tmp_path):
    from sts2rl.affinity import partition_cores

    for cpu, package, core in ((2, 0, 0), (7, 0, 0), (9, 1, 0), (13, 1, 0), (15, 1, 1)):
        directory = tmp_path / f"cpu{cpu}" / "topology"
        directory.mkdir(parents=True)
        (directory / "physical_package_id").write_text(str(package))
        (directory / "core_id").write_text(str(core))
    assert partition_cores(iter([2, 7, 9, 13, 15]), 2, tmp_path) == ([9, 13, 15], [2, 7])
    with pytest.raises(ValueError):
        partition_cores([2, 7], 1, tmp_path)


def test_numactl_learner_and_spawned_worker_have_disjoint_masks(tmp_path):
    import os
    import shutil
    import subprocess
    import sys
    from sts2rl import affinity

    if not shutil.which("numactl") or not hasattr(os, "sched_getaffinity"):
        pytest.skip("Linux numactl integration")
    cpus = os.sched_getaffinity(0)
    try:
        learner, samplers = affinity.partition_cores(cpus, 1)
    except ValueError:
        pytest.skip("This test requires two physical cores")
    probe = tmp_path / "worker.py"
    probe.write_text("""
import json, multiprocessing, os, subprocess, sys
from sts2rl.affinity import local_process

def report(connection):
    child = subprocess.check_output([sys.executable, "-c", "import json,os;print(json.dumps(sorted(os.sched_getaffinity(0))))"])
    connection.send([sorted(os.sched_getaffinity(0)), json.loads(child)])

if __name__ == "__main__":
    context = multiprocessing.get_context("spawn")
    incoming, outgoing = context.Pipe(duplex=False)
    worker = local_process(context, report, (outgoing,), daemon=False)
    worker.start()
    assert incoming.poll(15)
    result = incoming.recv()
    worker.join(15)
    assert worker.exitcode == 0
    print(json.dumps([sorted(os.sched_getaffinity(0)), *result]))
""")
    response = subprocess.check_output([sys.executable, affinity.__file__, "--reserve-cores", "1", "--", sys.executable, str(probe)],
                                       timeout=40)
    assert json.loads(response) == [learner, samplers, samplers]


def test_small_cpu_attention_groups_preserve_rows_and_mask_widths():
    from sts2rl.features import MIN_GROUPED, _groups

    widths = np.array([0, 56, 4, 1, 3, 40, 2, 1])
    groups = _groups(widths, 56, group_small_cpu_batches=True)
    assert [(indices.tolist(), width) for indices, width in groups] == [
        ([0, 2, 3, 4, 6, 7], 4), ([1, 5], 56),
    ]
    # The default layout and small batches with little padding each use one pass.
    assert len(_groups(widths, 56)) == 1
    assert len(_groups(np.array([49, 52, 48, 50]), 52, True)) == 1
    empty_rows = _groups(np.array([0, 0, 0, 64]), 64, True)
    assert [(ids.tolist(), width) for ids, width in empty_rows] == [([0, 1, 2], 1), ([3], 64)]
    long_batch = np.resize(widths, MIN_GROUPED)
    expected = _groups(long_batch, 56)
    actual = _groups(long_batch, 56, True)
    assert [(ids.tolist(), width) for ids, width in actual] == [(ids.tolist(), width) for ids, width in expected]


def test_remote_actor_weights_match_published_version(tmp_path):
    import io
    import struct
    import torch
    from sts2rl.bridge import BridgeServer, _connect, _recv_exact
    from sts2rl.train import publish

    net, token = torch.nn.Linear(3, 2), bytes(range(32))
    path = tmp_path / "learner.pt"
    bridge = BridgeServer("127.0.0.1", 0, token, lambda _: None, path)
    extra = {"ema_state": {"weight": torch.zeros_like(net.weight)}, "co_state": {"scale": torch.tensor(3)}}
    try:
        for version, compact in enumerate((False, True)):
            wire = publish(net, path, version, .4, .2, extra, actor_weights_only=compact)
            full = torch.load(path)
            bridge.set_version(version, wire)
            publish(net, path, version + 1, .5)
            with _connect("127.0.0.1", bridge.sock.getsockname()[1], token, b"W") as sock:
                sock.settimeout(5)
                sock.sendall(struct.pack("<q", -1))
                advertised, size = struct.unpack("<qQ", _recv_exact(sock, 16))
                received = torch.load(io.BytesIO(_recv_exact(sock, size)))
            assert advertised == received["version"] == version
            assert "ema_state" in full and ("ema_state" in received) == (not compact)
            assert received["progress"] == .4 and received["shaping"] == .2
            assert torch.equal(received["co_state"]["scale"], extra["co_state"]["scale"])
            for name, value in full["state"].items():
                assert torch.equal(received["state"][name], value)
    finally:
        bridge.sock.close()


@pytest.mark.parametrize("codec", ["zlib", "zstd"])
def test_relay_weight_delta_and_full_recovery(tmp_path, codec):
    import asyncio
    import hashlib
    import importlib.util
    import os
    from pathlib import Path
    from sts2rl.bridge import weights_loop
    from sts2rl.weight_delta import unpack_weights, zstd_module

    if codec == "zstd" and zstd_module() is None:
        pytest.skip("optional zstd support")

    script = Path(__file__).resolve().parents[2] / "tools/remote/collector_relay.py"
    spec = importlib.util.spec_from_file_location("collector_relay", script)
    relay_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(relay_module)

    async def check():
        token = bytes(range(32))
        relay = relay_module.CollectorRelay(0, token)
        data = bytearray(os.urandom(64000))
        status, stop = {}, threading.Event()
        path = tmp_path / "remote.pt"
        async with await asyncio.start_server(relay.serve, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            client = threading.Thread(target=weights_loop, args=("127.0.0.1", port, token, path, stop, status, True),
                                      kwargs={"codec": codec}, daemon=True)
            client.start()
            try:
                for version in range(4):
                    if version == 2:
                        path.write_bytes(b"damaged base")
                    if version == 3:
                        data.extend(b"changed length")
                    data[8] = version
                    raw = bytes(data)
                    digest = hashlib.sha256(raw).digest()
                    async with relay.updated:
                        relay.recent[version] = digest, raw
                        relay.latest = version, raw
                        relay.packed.clear()
                        relay.updated.notify_all()
                    while status.get("version") != version:
                        await asyncio.sleep(.01)
                    assert path.read_bytes() == raw
                    assert status["weight_codec"] == codec
                    assert status["weight_delta"] == (version == 1)
                    if version == 1:
                        assert status["weight_wire_bytes"] < len(raw) // 10
                with pytest.raises(ValueError):
                    unpack_weights(b"", len(data), digest, False)
            finally:
                stop.set()
                # Wake a client already waiting for the next publication.
                async with relay.updated:
                    relay.latest = 4, raw
                    relay.recent[4] = digest, raw
                    relay.packed.clear()
                    relay.updated.notify_all()
                await asyncio.to_thread(client.join, 5)

    asyncio.run(asyncio.wait_for(check(), 18))


def test_interrupted_shuffled_weights_leave_the_acknowledged_file(tmp_path):
    import hashlib
    import io
    from sts2rl.bridge import _install_zstd_weights
    from sts2rl.weight_delta import SHUFFLE_BLOCK, pack_weights, zstd_module
    if zstd_module() is None:
        pytest.skip("optional zstd support")

    old = np.random.default_rng(795).bytes(SHUFFLE_BLOCK + 7)
    new = old[:10] + bytes(4000) + old[4010:]
    digest = hashlib.sha256(new).digest()
    delta, wire = pack_weights(new, old, codec="zstd")
    assert delta

    class Socket:
        def __init__(self, data):
            self.stream = io.BytesIO(data)

        def recv_into(self, view, size):
            return self.stream.readinto(view[:size])

    path = tmp_path / "weights.pt"
    path.write_bytes(old)
    for payload, checksum, error in ((wire[:len(wire)//2], digest, ConnectionError), (wire, bytes(32), ValueError)):
        with pytest.raises(error):
            _install_zstd_weights(Socket(payload), path, len(new), len(wire), checksum, True)
        assert list(tmp_path.iterdir()) == [path] and path.read_bytes() == old
    _install_zstd_weights(Socket(wire), path, len(new), len(wire), digest, True)
    assert path.read_bytes() == new


@pytest.mark.parametrize("mirror_publishes", [True, False])
def test_weight_only_route_falls_back_and_recovers(tmp_path, monkeypatch, mirror_publishes):
    import asyncio
    import struct
    from sts2rl import bridge
    monkeypatch.setattr(bridge, "WEIGHT_ROUTE_RETRY_S", .5)

    async def exercise():
        token = bytes(range(32))
        stop, status = threading.Event(), {}
        path = tmp_path / "actor.pt"
        close_first = asyncio.Event()
        calls = []
        async def direct(reader, writer):
            try:
                assert await reader.readexactly(33) == token + b"W"
                have, = struct.unpack("<q", await reader.readexactly(8))
                calls.append(have)
                version = 1 if len(calls) == 1 else 4
                writer.write(struct.pack("<qQ", version, 1) + bytes([version]))
                await writer.drain()
                if version == 1:
                    await close_first.wait()
                else:
                    while not stop.is_set():
                        await asyncio.sleep(.01)
            finally:
                writer.close()
                await writer.wait_closed()

        mirror = bridge.BridgeServer("127.0.0.1", 0, token, lambda _: None, tmp_path/"unused")
        mirror.set_version(2, b"\x02")
        async def seen(version, route):
            while status.get("version") != version:
                await asyncio.sleep(.01)
            assert status["weight_route"] == route and path.read_bytes() == bytes([version])

        async with await asyncio.start_server(direct, "127.0.0.1", 0) as server:
            client = threading.Thread(target=bridge.weights_loop,
                                      args=("127.0.0.1", mirror.sock.getsockname()[1], token, path, stop, status),
                                      kwargs={"direct_port": server.sockets[0].getsockname()[1]}, daemon=True)
            client.start()
            try:
                await seen(1, "direct")
                close_first.set()
                await seen(2, "relay")
                if mirror_publishes:
                    mirror.set_version(3, b"\x03")
                    await seen(3, "relay")
                await seen(4, "direct")
                assert calls == [-1, 3 if mirror_publishes else 2]
            finally:
                stop.set()
                close_first.set()
                mirror.set_version(5, b"\x05")
                await asyncio.to_thread(client.join, 3)
                mirror.sock.close()
    asyncio.run(asyncio.wait_for(exercise(), 10))


def test_slow_disk_relay_client_keeps_its_verified_delta_base(tmp_path):
    import asyncio
    import hashlib
    import importlib.util
    from sts2rl.weight_delta import REQUEST, RESPONSE, unpack_weights

    script = Path(__file__).resolve().parents[2] / "tools/remote/collector_relay.py"
    spec = importlib.util.spec_from_file_location("disk_weight_relay", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    token = bytes(range(32))
    relay = module.CollectorRelay(0, token, cache_dir=tmp_path, max_weight_transfers=1)

    async def publish(version):
        raw = bytes(range(256)) * 300 + bytes([version])
        file = module.WeightFile(tmp_path)
        file.write(raw)
        file.file.flush()
        async with relay.updated:
            relay.latest = version, file
            relay.recent[version] = hashlib.sha256(raw).digest(), file
            while len(relay.recent) > 6:
                relay.recent.popitem(last=False)
            relay.packed.clear()
            relay.updated.notify_all()
        return raw

    async def check():
        async with await asyncio.start_server(relay.serve, "127.0.0.1", 0) as server:
            reader, writer = await asyncio.open_connection("127.0.0.1", server.sockets[0].getsockname()[1])
            writer.write(token + b"D")

            async def request(have, checksum, base, expect_delta):
                writer.write(REQUEST.pack(have, checksum))
                await writer.drain()
                header = await reader.readexactly(RESPONSE.size)
                version, delta, size, length, digest = RESPONSE.unpack(header)
                assert bool(delta) == expect_delta
                data = unpack_weights(await reader.readexactly(length), size, digest, delta, base)
                return version, data

            try:
                first = await publish(1)
                assert await request(-1, bytes(32), None, False) == (1, first)
                for version in range(2, 11):
                    latest = await publish(version)
                assert 1 not in relay.recent
                assert await request(1, hashlib.sha256(first).digest(), first, True) == (10, latest)
                assert await request(10, bytes(32), None, False) == (10, latest)
                # Hold the real transfer permit until the requester is queued. A newer
                # publication during the wait must be selected with the client's old base.
                queued = asyncio.Event()
                slots = relay.weight_slots

                class ObserveWait:
                    async def __aenter__(self):
                        queued.set()
                        return await slots.__aenter__()

                    async def __aexit__(self, *args):
                        return await slots.__aexit__(*args)

                async with slots:
                    relay.weight_slots = ObserveWait()
                    await publish(11)
                    waiting = asyncio.create_task(request(10, hashlib.sha256(latest).digest(), latest, True))
                    await queued.wait()
                    newest = await publish(12)
                assert await waiting == (12, newest)
            finally:
                writer.close()
                await writer.wait_closed()

    asyncio.run(asyncio.wait_for(check(), 10))
