"""Build the exact candidate from its verified predecessor and the new R2R engine."""
import os
import hashlib
import json
import struct
import tarfile
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[4]
).expanduser().resolve()

d = Path(__file__).resolve().parent
previous = d.parent / "replay-mix"
root = PROJECT_ROOT
base = previous / "forestcraft-replay.tar.gz"
publish = d.parent / "native-incidents/publish"
native = Path("engine/Sts2Headless/bin/Release/net9.0")
files = {str(Path(root.name) / native / ("Sts2Headless." + ext)): publish / ("Sts2Headless." + ext)
         for ext in ("dll", "pdb")}
for rel in ["python/tests/fixtures/forestcraft_rewards.json", "python/tests/test_forestcraft.py"]:
    files[str(Path(root.name) / rel)] = root / rel


def sha(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ready_to_run(p):
    pe = p.read_bytes()
    offset = struct.unpack_from("<I", pe, 60)[0]
    sections = struct.unpack_from("<H", pe, offset + 6)[0]
    optional_size = struct.unpack_from("<H", pe, offset + 20)[0]
    opt = offset + 24
    dirs = opt + (112 if struct.unpack_from("<H", pe, opt)[0] == 0x20b else 96)

    def address(rva):
        for i in range(sections):
            extent, start, size, raw = struct.unpack_from("<IIII", pe, opt + optional_size + 40 * i + 8)
            if start <= rva < start + max(extent, size):
                return raw + rva - start
        raise ValueError("PE address outside section table")

    cli = address(struct.unpack_from("<I", pe, dirs + 14 * 8)[0])
    r2r = address(struct.unpack_from("<I", pe, cli + 64)[0])
    signature, major, minor = struct.unpack_from("<IHH", pe, r2r)
    assert signature == 0x00525452
    return [major, minor]


if __name__ == "__main__":
    base_id = json.loads((previous / "manifest.json").read_text())["bundle"]
    assert sha(base) == base_id
    for name in ("Sts2Headless", "Sts2Headless.runtimeconfig.json", "Sts2Headless.deps.json"):
        assert sha(publish / name) == sha(previous / "extracted" / root.name / native / name)
    archive = d / "forestcraft-reward.tar.gz"
    target = archive.with_suffix(".partial")
    with tarfile.open(target, "w:gz", compresslevel=3) as tf:
        with tarfile.open(base, "r|gz") as old:
            for entry in old:
                if entry.name not in files:
                    tf.addfile(entry, old.extractfile(entry) if entry.isfile() else None)
        for name, path in files.items():
            tf.add(path, arcname=name, recursive=False)
    target.replace(archive)
    extract = d / "extracted"
    with tarfile.open(archive) as tf:
        tf.extractall(extract, filter="data")
        all_files = {f.name: [sha(extract / f.name), f.mode & 0o777] for f in tf if f.isfile()}
    old_files = json.loads((previous / "file-hashes.json").read_text())
    assert set(old_files) <= set(all_files)
    assert {n for n in all_files if all_files[n] != old_files.get(n)} == set(files)
    assemblies = [native / "Sts2Headless.dll", Path("game/v0.114.0/sts2.dll"),
                  Path("game/v0.114.0/mods/MinionLib/MinionLib.dll"),
                  Path("game/v0.114.0/mods/shadowversebydmod/shadowversebydmod.dll")]
    meta = dict(base=base_id, bundle=sha(archive), files={n: sha(p) for n, p in files.items()},
                r2r={str(rel): ready_to_run(extract / root.name / rel) for rel in assemblies})
    assert all(v == [10, 1] for v in meta["r2r"].values())
    (d / "file-hashes.json").write_text(json.dumps(all_files, separators=(",", ":")))
    (d / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta["bundle"], len(all_files))
