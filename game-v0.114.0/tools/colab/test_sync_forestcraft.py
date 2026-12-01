import hashlib
import json
import os
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest

import sync_forestcraft as sync


@pytest.fixture
def local_pull(tmp_path, monkeypatch):
    def setup(remote, dest):
        replies = []
        real_run = subprocess.run

        def local_ssh(argv, **kwargs):
            command = argv[argv.index("root@colab-runtime") + 1:]
            if command == ["python3", "-"]:
                result = real_run([sys.executable, "-"], **kwargs)
                replies.append(json.loads(result.stdout))
                return result
            assert command == ["cat", replies[-1]["archive"]]
            return real_run(command, **kwargs)

        monkeypatch.setattr(sync, "REMOTE", str(remote))
        monkeypatch.setattr(sync.subprocess, "run", local_ssh)

        def pull(**options):
            sync.sync_once("test", dest, control_socket=tmp_path / "test.sock", **options)
            return replies[-1]

        return pull
    return setup


def test_sync_appends_verified_suffix_and_recovers_rewritten_log(tmp_path, local_pull):
    remote = tmp_path / "vm"
    run = remote / "runs/forestcraft"
    dest = tmp_path / "mirror"
    run.mkdir(parents=True)
    (remote / ".forestcraft-release").write_text("test-release")
    source = run / "log.jsonl"
    status = run / "status.json"
    status.write_text('{"version":1}')
    before = b'{"v":1}\n' * 150_000
    source.write_bytes(before)
    model = bytes(128_000)
    (run / "latest.pt").write_bytes(model)
    pull = local_pull(remote, dest)
    assert pull()["offsets"] == {}
    assert json.loads((dest / "status.json").read_text()) == {"version": 1}
    assert (dest / "latest.pt").read_bytes() == model
    frozen = tmp_path / "pinned-log"
    os.link(dest / "log.jsonl", frozen)

    suffix = b'{"v":2}\n'
    status.write_bytes(b"")
    with source.open("ab") as f:
        f.write(suffix)
    result = pull()
    assert result["offsets"] == {"log.jsonl": len(before)}
    assert "status.json" not in result["files"]
    assert json.loads((dest / "status.json").read_text()) == {"version": 1}
    with tarfile.open(result["archive"], "r:gz") as archive:
        assert archive.extractfile("log.jsonl").read() == suffix
    assert (dest / "log.jsonl").read_bytes() == before + suffix
    assert frozen.read_bytes() == before
    assert not (dest / "log_history").exists()

    replacement = before.replace(b"1", b"7") + suffix * 2
    status.write_text('{"version":')
    source.write_bytes(replacement)
    assert pull()["offsets"] == {}
    assert json.loads((dest / "status.json").read_text()) == {"version": 1}
    assert (dest / "log.jsonl").read_bytes() == replacement
    source.write_bytes(suffix)
    status.write_text('{"version":2}')
    assert pull()["offsets"] == {}
    assert json.loads((dest / "status.json").read_text()) == {"version": 2}
    assert (dest / "log.jsonl").read_bytes() == suffix
    assert frozen.read_bytes() == before
    history = dest / "log_history/log"
    previous = [before + suffix, replacement]
    assert sorted(f.name for f in history.iterdir()) == sorted(hashlib.sha256(b).hexdigest()+".jsonl" for b in previous)
    assert all((history / (hashlib.sha256(b).hexdigest()+".jsonl")).read_bytes() == b for b in previous)


def test_small_restarted_diagnostic_log_keeps_prior_rows_on_retry(tmp_path, local_pull):
    remote, dest = tmp_path / "vm", tmp_path / "mirror"
    run = remote / "runs/forestcraft"
    run.mkdir(parents=True)
    (remote / ".forestcraft-release").write_text("same-curriculum")
    log = run / "stuck.jsonl"
    first, second, fresh = b'{"version":2}\n', b'{"version":3}\n', b'{"version":5}\n'
    pull = local_pull(remote, dest)
    for content in (first, first + second):
        log.write_bytes(content)
        pull()
    assert not (dest / "log_history").exists()
    for content in (fresh, first + second, fresh):
        log.write_bytes(content)
        pull()
    assert (dest / "stuck.jsonl").read_bytes() == fresh
    retained = dest / "log_history/stuck"
    assert sorted(x.read_bytes() for x in retained.iterdir()) == sorted((first+second, fresh))


def test_a_changed_local_prefix_cannot_be_installed(tmp_path):
    existing, tail = tmp_path / "original", tmp_path / "tail"
    existing.write_bytes(b"wrong")
    tail.write_bytes(b" suffix")
    with pytest.raises(ValueError, match="prefix"):
        sync.join_log(existing, tail, 5, hashlib.sha256(b"right").hexdigest())
    assert existing.read_bytes() == b"wrong"

def test_periodic_backups_and_immediate_milestones(tmp_path, local_pull, monkeypatch):
    remote, dest = tmp_path / "vm", tmp_path / "mirror"
    run = remote / "runs/forestcraft"
    (run / "best").mkdir(parents=True)
    release = remote / ".forestcraft-release"
    release.write_text("first")
    latest, best = run / "latest.pt", run / "best/policy.pt"
    status, log = run / "status.json", run / "log.jsonl"
    latest.write_bytes(b"first checkpoint")
    best.write_bytes(b"first best")
    log.write_text("1\n")
    status.write_text('{"version":1}')
    pull = local_pull(remote, dest)
    at = 1_000_000
    monkeypatch.setattr(sync, "time", SimpleNamespace(time=lambda: at, time_ns=sync.time.time_ns, strftime=sync.time.strftime))
    options = dict(checkpoint_interval=7200, log_interval=600, defer_best=True)

    assert {"latest.pt", "best/policy.pt", "log.jsonl"} <= pull(**options)["files"].keys()
    latest.write_bytes(b"next checkpoint")
    best.write_bytes(b"next best")
    log.write_text("1\n2\n")
    status.write_text('{"version":2}')
    at += 60
    assert set(pull(**options)["files"]) == {"status.json"}
    at += 540
    assert set(pull(**options)["files"]) == {"log.jsonl"}
    assert (dest / "latest.pt").read_bytes() == b"first checkpoint"
    at += 6600
    assert set(pull(**options)["files"]) == {"latest.pt", "best/policy.pt"}
    assert (dest / "best/policy.pt").read_bytes() == best.read_bytes()

    latest.write_bytes(b"rotation checkpoint")
    at += 15
    assert set(pull(**options, force=True)["files"]) == {"latest.pt"}
    latest.write_bytes(b"final checkpoint")
    (run / "mastered.pt").write_bytes(b"evaluated policy")
    at += 10
    assert set(pull(**options)["files"]) == {"latest.pt", "mastered.pt"}
    at += 5
    release.write_text("successor")
    (run / "mastered.pt").unlink()
    latest.write_bytes(b"successor checkpoint")
    assert {"latest.pt", "best/policy.pt", "log.jsonl"} <= pull(**options)["files"].keys()
    assert (dest / "latest.pt").read_bytes() == latest.read_bytes()
    assert next(tmp_path.glob("mirror-before-*/mastered.pt")).read_bytes() == b"evaluated policy"


def test_sync_keeps_exact_passing_snapshot_before_master_marker(tmp_path, local_pull):
    remote, dest = tmp_path / "vm", tmp_path / "mirror"
    run = remote / "runs/forestcraft"
    run.mkdir(parents=True)
    (remote / ".forestcraft-release").write_text("test-release")
    (run / "latest.pt").write_bytes(b"regular checkpoint")
    pull = local_pull(remote, dest)
    options = dict(checkpoint_interval=7200, log_interval=600, defer_best=True)
    pull(**options)

    policy = b"frozen exact evaluated model"
    snapshot = ".downfall_run_eval_snapshot.pt"
    journal = ".downfall_run_eval_pending.json"
    pending = dict(kind="downfall_run", snapshot_sha256=hashlib.sha256(policy).hexdigest(),
                   rounds=[{"eligible": True}] * 2)
    (run / snapshot).write_bytes(policy)
    (run / journal).write_text(json.dumps(pending))
    assert not pull(**options)["files"]
    assert not (dest / snapshot).exists()

    pending["rounds"].append({"eligible": True})
    (run / journal).write_text(json.dumps(pending))
    assert set(pull(**options)["files"]) == {snapshot, journal}
    assert (dest / snapshot).read_bytes() == policy
    assert json.loads((dest / journal).read_bytes()) == pending
    assert not pull(**options)["files"]
