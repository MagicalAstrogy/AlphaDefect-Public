import json
from types import SimpleNamespace as NS

import pytest

import init_tpu_v6e as entry


def test_missing_pair_never_touches_a_guest(monkeypatch):
    monkeypatch.setattr(entry, "status", lambda placement: {"same_zone": False})
    for deploy in (False, True):
        result, ok = entry.deploy_or_verify(None, None, deploy=deploy)
        assert not ok and result["state"] == "waiting_for_same_zone"


def test_new_request_clears_previous_timeout(tmp_path):
    path = tmp_path / "requests"
    rows = [dict(event="request", at=1), dict(event="response", at=2, exit=1, timed_out=True),
            dict(event="request", at=3)]
    path.write_text("".join(json.dumps(dict(row, name="tpu")) + "\n" for row in rows))
    result = entry.last_request(path, "tpu")
    assert result["ended"] is None and result["started"] == entry.stamp(3)


def test_verify_requires_current_rank_900_evidence(monkeypatch, tmp_path):
    zone = "us-east1-d"
    gpu = dict(name="gpu", endpoint_sha="g"*64, zone=zone)
    tpu = dict(name="tpu", endpoint_sha="a"*64, zone=zone)
    snapshot = dict(learner="gpu", assignments=[gpu, tpu], same_zone=True, g4_admin_ssh=True)
    monkeypatch.setattr(entry, "status", lambda placement: snapshot)
    monkeypatch.setattr(entry, "OPS", tmp_path)
    owner = tmp_path / "owner.json"
    owner.write_text(json.dumps(dict(tpu_session="tpu", colab={"tpu": dict(boot="boot", release="bundle")})))
    placement = NS(TPU="tpu", OWNER=owner, owned=lambda *args: True)
    spec = dict(native="native", trajectory_revision="b"*64)
    receipt = tmp_path / ("tpu-" + "a"*12 + "-" + "b"*12)
    receipt.mkdir()
    ready = dict(collector="tpu", endpoint=tpu["endpoint_sha"], boot="boot", zone=zone, native="native",
                 accelerator="V6E1", worlds=240, bundle="bundle", config="cfg",
                 native_inference=dict(frames=8, real_device=True, trajectory_revision=spec["trajectory_revision"]))
    (receipt / "paired-tpu-ready.json").write_text(json.dumps(ready))
    sampler = dict(boot="boot", release="bundle", rank=900, envs=240, pid=9, config_sha256="cfg")
    (receipt / "sampler-started.json").write_text(json.dumps(sampler))
    attach = NS(physical_match=lambda match: None, live_spec=lambda match: (spec, dict(native="native")),
                paired_tpu=NS(here=tmp_path), field=lambda record: None)
    result, ok = entry.deploy_or_verify(placement, attach, deploy=False)
    assert not ok and result["state"] == "awaiting_rank_900_ppo"
    attach.field = lambda record: dict(zone=zone, version=19, direct=dict(weight_version=18), latest=[16,17,19],
                                       terminal_rows=[{}])
    result, ok = entry.deploy_or_verify(placement, attach, deploy=False)
    assert ok and result["rank"] == 900 and result["native_terminals"] == 1
    ready["boot"] = "previous-boot"
    (receipt / "paired-tpu-ready.json").write_text(json.dumps(ready))
    with pytest.raises(RuntimeError, match="registration"):
        entry.deploy_or_verify(placement, attach, deploy=False)
