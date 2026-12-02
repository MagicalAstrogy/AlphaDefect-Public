"""Execute the production TPU policy path on native whole-run observations."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch


def native_frames(project, sampler_config, course_config):
    sys.path.insert(0, str(project / "python"))
    from sts2env import Sts2Env
    from sts2rl.config import TrainConfig
    from sts2rl.downfall import native_run_route, whole_run_request

    cfg = TrainConfig.from_args(["--config", str(sampler_config)])
    course = TrainConfig.from_args(["--config", str(course_config)])
    # The learner publishes the Downfall course through weights. The collector config
    # separately supplies the model shape and simulator settings for every reset.
    assert course.downfall_full_run and course.run_fraction == 1 and not course.rolling_archetypes
    assert course.run_start_probs == [1, 0, 0]
    assert course.character == cfg.character and course.model == cfg.model
    assert course.active_archetypes == cfg.active_archetypes
    assert cfg.nostalgic_cards and cfg.full_card_pool and not cfg.skip_easy and not cfg.train_bonus_hp
    assert course.nostalgic_cards and course.full_card_pool
    dll = project / "engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    frames, routes = [], []
    started = time.monotonic()
    with Sts2Env(dll=dll, engine="csharp") as env:
        for i in range(8):
            request = whole_run_request(f"FORESTCRAFT-TPU-NATIVE-QUALIFY-{i}")
            assert request.pop("mode") and request["ascension"] == 10
            frame = env.reset_run(**request, route_summary=cfg.route_summary, privileged=True,
                                  future_content=cfg.model.future_content, oracle=cfg.model.oracle, **cfg.cut_flags())
            route = (frame.extra or {}).get("shadowverse_boss_route")
            assert frame.act == 0 and not frame.stuck and frame.header[0] == 30 and frame.num_actions
            assert native_run_route(route)
            frames.append(frame)
            routes.append(route)
    return cfg, dll, frames, routes, time.monotonic() - started


def file_sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def qualify(project, sampler_config, course_config):
    cfg, dll, frames, routes, native_seconds = native_frames(project, sampler_config, course_config)
    from sts2rl.actor import MODE_RUN
    from sts2rl.bridge import trajectory_revision
    from sts2rl.features import Ragged
    from sts2rl.model import PolicyValueNet
    from sts2rl.tpu_actor import TpuActorInference, open_tpu
    from torch_xla.debug import metrics
    from torch_xla.runtime import addressable_runtime_device_count

    batch = Ragged.from_obs(frames, np.full(len(frames), MODE_RUN, dtype=np.int64))
    torch.manual_seed(1947)
    with tempfile.TemporaryDirectory(prefix="forestcraft-xla-native-") as temp:
        device = open_tpu(temp)
        net = PolicyValueNet(cfg.model).eval().to(device).infer_ready()
        actor = TpuActorInference(net, device)
        actor.weights_loaded()
        first = time.monotonic()
        logits, value, phi = actor.forward(batch)
        seconds = time.monotonic() - first
        assert len(logits) == len(value) == len(phi) == len(frames)
        assert torch.isfinite(value).all().item() and torch.isfinite(phi).all().item()
        assert all(torch.isfinite(row[:frame.num_actions]).all().item()
                   for row, frame in zip(logits, frames, strict=True))
        assert addressable_runtime_device_count() == 1
        assert actor.reported and metrics.metric_data("ExecuteTime")[0] > 0
    schema = json.dumps(routes, sort_keys=True, separators=(",", ":")).encode()
    return dict(native=file_sha(dll), trajectory_revision=trajectory_revision(), routes_sha256=hashlib.sha256(schema).hexdigest(),
                sampler_config_sha256=file_sha(sampler_config), course_config_sha256=file_sha(course_config),
                frames=len(frames), engine_seconds=native_seconds, xla_seconds=seconds,
                device=str(device), real_device=True, at=time.time())


if __name__ == "__main__":
    project, sampler_config, course_config, output = map(Path, sys.argv[1:])
    proof = qualify(project, sampler_config, course_config)
    output.write_text(json.dumps(proof))
