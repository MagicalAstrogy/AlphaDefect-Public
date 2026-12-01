import os
import hashlib
import io
import json
import subprocess
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

d = Path(__file__).resolve().parent
c = d.parent
previous = c / "reward-fix"
source = Path(
    os.environ.get("FORESTCRAFT_RITSU_ARCHIVE") or d / "STS2-RitsuLib.0.6.16.1.variant-pack.zip"
).expanduser().resolve()
zip_hash = "ff417dcaa7d7db9816a52151717737dc647bb726ba687a06183d14720931b4a2"
prefix = "game-v0.114.0/game/v0.114.0/mods/STS2-RitsuLib"
archive = d / "forestcraft-ritsu-06161.tar.gz"
native_rel = "game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(p):
    return json.loads(p.read_text())


def pack():
    base = previous / "forestcraft-reward.tar.gz"
    baseline = load(previous / "manifest.json")
    assert sha(base) == baseline["bundle"] and sha(source) == zip_hash
    old = load(previous / "file-hashes.json")
    with zipfile.ZipFile(source) as z:
        entries = {v.filename: v for v in z.infolist() if not v.is_dir()}
        assert len(entries) == sum(not v.is_dir() for v in z.infolist()) and z.testzip() is None
        assert all(not PurePosixPath(k).is_absolute() and ".." not in PurePosixPath(k).parts for k in entries)
        hashes = {n: hashlib.sha256(z.read(n)).hexdigest() for n in entries}
        game_manifest = json.loads(z.read("mod_manifest.json"))
        assert (game_manifest["id"], game_manifest["version"], game_manifest["min_game_version"]) == (
            "STS2-RitsuLib", "0.6.16+1", "0.114.0")
        variants = json.loads(z.read("ritsulib-variants.manifest"))
        assert variants["schema"] == 2 and [v["compatTarget"] for v in variants["variants"]] == ["0.114.0"]
        assert z.read("compat/0.114.0/compat-target.txt").decode("utf-8-sig").strip() == "0.114.0"
        declared = {f"shared/{x['assembly']}.dll": x["sha256"] for x in variants["shared"]}
        declared.update({f"compat/0.114.0/{x['assembly']}.dll": x["sha256"] for x in variants["variants"][0]["files"]})
        assert set(declared) == {n for n in entries if n.endswith(".dll") and "/" in n}
        assert all(hashes[n] == h for n, h in declared.items())
        tmp = archive.with_suffix(".new")
        with tarfile.open(tmp, "w:gz", compresslevel=3) as tf:
            with tarfile.open(base, "r|gz") as original:
                for entry in original:
                    if entry.name != prefix and not entry.name.startswith(prefix + "/"):
                        tf.addfile(entry, original.extractfile(entry) if entry.isfile() else None)
            for name in sorted(entries):
                content = z.read(name)
                member = tarfile.TarInfo(prefix + "/" + name)
                member.mode, member.size = 0o644, len(content)
                tf.addfile(member, io.BytesIO(content))
        tmp.replace(archive)
    stage = d / "extracted"
    with tarfile.open(archive) as tf:
        tf.extractall(stage, filter="data")
        files = {m.name: [sha(stage / m.name), m.mode & 0o777] for m in tf if m.isfile()}
    assert {p: v for p, v in files.items() if not p.startswith(prefix + "/")} == {
        p: v for p, v in old.items() if not p.startswith(prefix + "/")}
    assert {p.removeprefix(prefix + "/"): v[0] for p, v in files.items() if p.startswith(prefix + "/")} == hashes
    probe = d / "probe/bin/Release/net9.0/ManagedIdentity.dll"
    dotnet = stage / "dotnet/dotnet"
    assembly_paths = [stage / prefix / n for n in sorted(hashes) if n.endswith(".dll")]
    identities = json.loads(subprocess.check_output([str(dotnet), str(probe), *map(str, assembly_paths)], text=True))
    for row in identities:
        rel = Path(row["path"]).relative_to(stage / prefix).as_posix()
        assert row["sha256"] == hashes[rel]
        assert row["version"] == ("1.0.0.0" if rel == "STS2-RitsuLib.dll" else "0.6.16.1")
        row["path"] = rel
    manifest = dict(base=baseline["bundle"], bundle=sha(archive), zip_sha256=zip_hash, game_manifest_version=game_manifest["version"],
                    compat_target="0.114.0", variants_manifest=variants, zip_members=hashes, identities=identities,
                    unchanged_files=len(files)-len(hashes), files={prefix+"/"+n: digest for n, digest in hashes.items()},
                    previous_model_engine=files[native_rel][0])
    (d / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (d / "file-hashes.json").write_text(json.dumps(files, separators=(",", ":")))
    print(manifest["bundle"], len(files), manifest["unchanged_files"], len(declared), "declared modules validated")


if __name__ == "__main__":
    pack()
