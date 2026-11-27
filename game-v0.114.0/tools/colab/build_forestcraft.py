"""Publish the v0.114.0 headless engine and package the installed game for Forestcraft Colab training."""
import argparse
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = "9.0.23"
RID = "linux-x64"


def build(config, output, game, dotnet_host):
    version = (ROOT / "engine/game_version.txt").read_text().strip()
    packages = Path(os.environ.get("NUGET_PACKAGES", Path.home() / ".nuget/packages"))
    runtime_lib = packages / f"microsoft.netcore.app.runtime.{RID}/{RUNTIME}/runtimes/{RID}/lib/net9.0"
    crossgen = packages / f"microsoft.netcore.app.crossgen2.{RID}/{RUNTIME}/tools/crossgen2"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="forestcraft-") as tmp:
        stage = Path(tmp) / ROOT.name
        dest = stage / f"game/{version}"
        subprocess.run(["dotnet", "publish", str(ROOT / "engine/Sts2Headless"), "-c", "Release",
                        "-r", RID, "--self-contained", "false", "-p:PublishReadyToRun=true",
                        f"-p:RuntimeFrameworkVersion={RUNTIME}", "-o", str(stage / "engine/Sts2Headless/bin/Release/net9.0")], check=True)
        shutil.copytree(game, dest)
        refs = {p.name: p for p in game.glob("*.dll")}
        refs.update({p.name: p for p in (game / "mods").rglob("*.dll") if p.parent.name != "STS2-RitsuLib"})
        refs.update({p.name: p for p in runtime_lib.glob("*.dll")})
        for rel in ("sts2.dll", "mods/MinionLib/MinionLib.dll", "mods/shadowversebydmod/shadowversebydmod.dll"):
            src = game / rel
            subprocess.run([str(crossgen), str(src), "-o:" + str(dest / rel), "--targetos:linux", "--targetarch:x64",
                            "--Od", "--parallelism:6", *["-r:" + str(p) for name, p in sorted(refs.items()) if name != src.name]], check=True)
        for rel in ("game_version.txt", "catalog/vocab.txt", "catalog/no_downside_relics.txt", f"catalog/{version}/catalog.json"):
            target = stage / "engine" / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / "engine" / rel, target)
        shutil.copytree(ROOT / "python", stage / "python", ignore=shutil.ignore_patterns("runs", "__pycache__", ".pytest_cache"))
        (stage / "tools/colab").mkdir(parents=True)
        shutil.copy2(ROOT / "tools/colab/forestcraft_scale.py", stage / "tools/colab")
        (stage / "tools/remote").mkdir()
        for name in ("remote_actors.py", "collector_relay.py"):
            shutil.copy2(ROOT / "tools/remote" / name, stage / "tools/remote")
        host = Path(tmp) / "dotnet"
        for rel in (f"shared/Microsoft.NETCore.App/{RUNTIME}", f"host/fxr/{RUNTIME}"):
            shutil.copytree(dotnet_host / rel, host / rel)
        shutil.copy2(dotnet_host / "dotnet", host / "dotnet")
        pending = output.with_suffix(".tmp")
        with tarfile.open(pending, "w:gz", compresslevel=4) as archive:
            archive.add(stage, arcname=stage.name)
            archive.add(host, arcname=host.name)
            archive.add(config, arcname="forestcraft_config.json")
        os.replace(pending, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--game", type=Path, default=Path.home() / ".local/share/sls2/game/v0.114.0")
    parser.add_argument("--dotnet-host", type=Path, default=Path.home() / ".dotnet")
    args = parser.parse_args()
    build(args.config, args.output, args.game, args.dotnet_host)
