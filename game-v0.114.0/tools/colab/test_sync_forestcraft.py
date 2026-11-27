import hashlib
import json
import os
import subprocess
import sys
import tarfile

import pytest

import sync_forestcraft as sync


def test_sync_appends_verified_suffix_and_recovers_rewritten_log(tmp_path, monkeypatch):
    remote = tmp_path / "vm"
    run = remote / "runs/forestcraft"
    dest = tmp_path / "mirror"
    run.mkdir(parents=True)
    (remote / ".forestcraft-release").write_text("test-release")
    source = run / "log.jsonl"
    before = b'{"v":1}\n' * 150_000
    source.write_bytes(before)
    model = bytes(128_000)
    (run / "latest.pt").write_bytes(model)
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

    def pull():
        sync.sync_once("test", dest, control_socket=tmp_path / "test.sock")
        return replies[-1]

    assert pull()["offsets"] == {}
    assert (dest / "latest.pt").read_bytes() == model
    frozen = tmp_path / "pinned-log"
    os.link(dest / "log.jsonl", frozen)

    suffix = b'{"v":2}\n'
    with source.open("ab") as f:
        f.write(suffix)
    result = pull()
    assert result["offsets"] == {"log.jsonl": len(before)}
    with tarfile.open(result["archive"], "r:gz") as archive:
        assert archive.extractfile("log.jsonl").read() == suffix
    assert (dest / "log.jsonl").read_bytes() == before + suffix
    assert frozen.read_bytes() == before

    replacement = before.replace(b"1", b"7") + suffix * 2
    source.write_bytes(replacement)
    assert pull()["offsets"] == {}
    assert (dest / "log.jsonl").read_bytes() == replacement
    source.write_bytes(suffix)
    assert pull()["offsets"] == {}
    assert (dest / "log.jsonl").read_bytes() == suffix
    assert frozen.read_bytes() == before


def test_a_changed_local_prefix_cannot_be_installed(tmp_path):
    existing, tail = tmp_path / "original", tmp_path / "tail"
    existing.write_bytes(b"wrong")
    tail.write_bytes(b" suffix")
    with pytest.raises(ValueError, match="prefix"):
        sync.join_log(existing, tail, 5, hashlib.sha256(b"right").hexdigest())
    assert existing.read_bytes() == b"wrong"
