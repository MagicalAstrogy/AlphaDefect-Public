import hashlib
import json
import os

import pytest

from g4_runtime import prepare_alias, verify_members


def test_launcher_is_repeatable_and_preserves_the_stock_runtime(tmp_path):
    stage = tmp_path / "throughput5000/native-abcdef123456"
    stock = stage / "release/dotnet/dotnet"
    stock.parent.mkdir(parents=True)
    stock.write_bytes(b"stock host")
    stock.chmod(0o755)
    members = {"dotnet/dotnet": [hashlib.sha256(stock.read_bytes()).hexdigest(), 0o755]}
    (stage / "file-hashes.json").write_text(json.dumps(members))

    launcher = prepare_alias(tmp_path, stage)
    assert prepare_alias(tmp_path, stage) == launcher
    assert (launcher / "runtime/dotnet").samefile(stock)
    assert not (launcher / "dotnet").samefile(stock)
    assert os.access(launcher / "dotnet", os.X_OK)
    verify_members(stage / "release", members)
    (launcher / "dotnet").write_text("wrong launcher")
    with pytest.raises(ValueError, match="Runtime member differs"):
        prepare_alias(tmp_path, stage)
