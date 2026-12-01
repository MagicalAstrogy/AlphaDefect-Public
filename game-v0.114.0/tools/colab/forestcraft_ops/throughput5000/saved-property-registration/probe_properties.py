"""Replay the recorded game decisions on both initialization paths of an installed runtime."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys


def replay(dotnet, harness, native, wire, pending, env):
    cmd = [dotnet, str(harness), str(native), "--serve"]
    if pending:
        cmd.append("--miss-completion")
    result = subprocess.run(cmd, input=wire, capture_output=True, env=env, timeout=110)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-1800:])
    tag = b"FC_PROPERTY_TABLE "
    table, = [json.loads(line[len(tag):]) for line in result.stderr.splitlines() if line.startswith(tag)]
    frames = []
    pos = 0
    while pos < len(result.stdout):
        size, = struct.unpack_from("<i", result.stdout, pos)
        pos += 4
        assert size > 4 and pos + size <= len(result.stdout)
        frames.append(hashlib.sha256(result.stdout[pos:pos+size]).hexdigest())
        pos += size
    assert pos == len(result.stdout)
    return {"frames":frames, "table":{key:table[key] for key in
            ("ritsu", "names", "pcount", "bits", "hash", "patch", "finalized")}}


def main():
    project, native, harness = map(Path, sys.argv[1:])
    games = json.load(sys.stdin)
    commands = []
    for game in games:
        commands.append(game["req"])
        commands.extend({"op":"step", "action":action} for action in game["actions"])
    wire = "".join(json.dumps(command)+"\n" for command in [*commands, {"op":"close"}]).encode()
    env = dict(os.environ, STS2_VOCAB=str(project/"engine/catalog/vocab.txt"),
               STS2_NO_DOWNSIDE_RELICS=str(project/"engine/catalog/no_downside_relics.txt"))
    variants = [replay(env["STS2_DOTNET"], harness, native, wire, pending, env) for pending in (False, True)]
    assert variants[0] == variants[1] and len(variants[0]["frames"]) == len(commands)
    print(json.dumps(variants[0]))


if __name__ == "__main__":
    main()
