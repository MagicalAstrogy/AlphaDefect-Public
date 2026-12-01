"""RitsuLib's synthetic property must survive native card snapshot serialization."""
import json
import os
import shutil
import struct
import subprocess
from pathlib import Path

import pytest
from sts2env import Sts2Env
from sts2env.env import DEFAULT_DLL, DEFAULT_GAME_DIR, DOTNET, REPO
from sts2env.protocol import parse

FIXTURE = Path(__file__).parent / "fixtures" / "forestcraft_saved_property"


def requests():
    games = json.loads((FIXTURE/"games.json").read_bytes())
    return [req for game in games for req in [game["req"], *[dict(op="step", action=a) for a in game["actions"]]]]


def test_card_snapshot_stays_playable_on_recorded_resets():
    with Sts2Env() as env:
        for request in requests():
            env._proc.send(request)
            o = parse(env._proc.recv())
            assert not o.stuck and not o.done and o.num_actions > 0


def test_pending_saved_properties_match_normal_table_and_gameplay(tmp_path):
    sdk = shutil.which("dotnet")
    if not sdk or not subprocess.check_output([sdk, "--list-sdks"], text=True).strip():
        pytest.skip("Compiling the controlled initialization probe requires a .NET SDK")
    output = tmp_path / "out"
    subprocess.run([sdk, "build", str(FIXTURE/"Probe.csproj"), "-c", "Release", "-o", str(output),
                    "-p:BaseIntermediateOutputPath=" + str(tmp_path/"obj") + os.sep,
                    "-p:NuGetAudit=false", "--nologo"], check=True, capture_output=True, timeout=180)
    env = dict(os.environ, DOTNET_EnableWriteXorExecute="0", DOTNET_TieredPGO="1", DOTNET_ROOT=str(DOTNET.parent))
    env.setdefault("STS2_GAME_DIR", str(DEFAULT_GAME_DIR))
    env.setdefault("STS2_VOCAB", str(REPO/"engine/catalog/vocab.txt"))
    env.setdefault("STS2_NO_DOWNSIDE_RELICS", str(REPO/"engine/catalog/no_downside_relics.txt"))
    wire = "".join(json.dumps(q)+"\n" for q in [*requests(), dict(op="close")]).encode()

    def start(extra):
        process = subprocess.run([str(DOTNET), str(output/"Probe.dll"), str(DEFAULT_DLL), "--serve", *extra],
                                 input=wire, capture_output=True, env=env, timeout=130)
        assert process.returncode == 0, process.stderr.decode(errors="replace")[-2000:]
        table, = [json.loads(l.partition(b"FC_PROPERTY_TABLE ")[2]) for l in process.stderr.splitlines()
                  if l.startswith(b"FC_PROPERTY_TABLE ")]
        return table, process.stdout

    normal, expected = start([])
    recovered, actual = start(["--miss-completion"])
    assert normal["names"]["RitsuLib_ModelSavedData"] is not None
    assert {k:recovered[k] for k in ("names","bits","pcount","hash","finalized")} == {
        k:normal[k] for k in ("names","bits","pcount","hash","finalized")}
    assert recovered["patch"]["_completed"] and recovered["patch"]["_remainingGameplayTypes"] == 0
    offset = 0
    for _ in requests():
        length, = struct.unpack_from("<i",expected,offset)
        o = parse(expected[offset+4:offset+4+length])
        assert not o.stuck and o.num_actions > 0
        offset += 4 + length
    assert offset == len(expected) and actual == expected
