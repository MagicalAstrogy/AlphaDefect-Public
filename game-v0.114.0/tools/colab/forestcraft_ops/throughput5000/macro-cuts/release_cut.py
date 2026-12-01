"""Build the learner-only cut release on the exact verified incumbent."""
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

here = Path(__file__).resolve().parent
t = here.parent
p = t / "puppet-revival"
sys.path.insert(0, str(t/"glade-lesson"))
from build_roles import read, save, sha, root, run, member_hashes

out = run/"performance_5000/macro-cuts"
pred = read(p/"g4-release.json")
origin = read(p/"g4-started.json")


def record(name, value):
    save(here/(name+".json"), value)
    save(out/(name+".json"), value)


def build():
    proof = read(here/"parity.json")
    assert proof["incumbent"] == pred["bundle"] == origin["release"]
    assert pred["native"] == read(p/"g4-admission.json")["native_sha"]
    assert all(v["all_fields_exact"] for v in proof["variants"])
    old = Path(pred["directory"])
    patch = {}
    for name, digest in proof["candidate"].items():
        assert sha(root/name) == digest
        patch["game-v0.114.0/"+name] = (root/name).read_bytes()
    config_name = pred["config_member"]
    source_cfg = old/"extracted"/config_name
    assert sha(source_cfg) == origin["config_sha"] == pred["config_sha"]
    cfg = read(source_cfg)
    assert cfg["macro_cross_segment"] and not cfg.get("macro_release_at_cut") and cfg["run_group"] == 1
    assert cfg["total_steps"] == origin["cap"] and (cfg["max_policy_lag"], cfg["macro_defer_lag"]) == (6,12)
    patch[config_name] = (json.dumps(dict(cfg, macro_release_at_cut=True), ensure_ascii=False, indent=2)+"\n").encode()
    return build_image(pred, origin, patch, here, record)


def build_image(pred, origin, patch, work, write):
    old = Path(pred["directory"])
    archive_name = pred["source_archive"]
    config_name = pred["config_member"]
    cfg = json.loads(patch[config_name])
    assert sha(old/archive_name) == pred["bundle"] == origin["release"]
    assert cfg["total_steps"] == origin["cap"]
    index = read(old/"file-hashes.json")
    changes = {name: hashlib.sha256(value).hexdigest() for name, value in patch.items()}
    assert all(name in index and changes[name] != index[name][0] for name in changes)
    for name, digest in changes.items():
        index[name][0] = digest
    if (work/"g4-release.json").exists():
        result = read(work/"g4-release.json")
        assert result["parent"] == pred["bundle"]
        assert result["changed"] == changes and sha(Path(result["directory"])/archive_name) == result["bundle"]
        return result
    with tempfile.TemporaryDirectory(dir=work) as temp:
        pkg = Path(temp)/"package"
        pkg.mkdir()
        blob = pkg/archive_name
        with blob.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", filename="", compresslevel=3, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w") as dest, tarfile.open(old/archive_name) as src:
                for member in src:
                    if member.isdir():
                        dest.addfile(member)
                        continue
                    assert member.isfile()
                    if member.name in patch:
                        data = patch[member.name]
                        member.size = len(data)
                        dest.addfile(member, io.BytesIO(data))
                    else:
                        dest.addfile(member, src.extractfile(member))
        digest = sha(blob)
        image = pkg/"extracted"
        image.mkdir()
        with tarfile.open(blob) as tf:
            assert member_hashes(tf) == index
            tf.extractall(image, filter="data")
        assert all(sha(image/name) == entry[0] for name, entry in index.items())
        save(pkg/"file-hashes.json", index)
        shutil.copyfile(old/"source-hashes.json", pkg/"source-hashes.json")
        save(pkg/"manifest.json", dict(bundle=digest, base=pred["bundle"], previous_primary=pred["bundle"],
             files=changes, runtime_version="0.6.16.1", total_files=len(index), unchanged=len(index)-len(changes),
             total_steps=cfg["total_steps"]))
        target = t/("native-"+digest[:12])
        if target.is_dir():
            assert sha(target/archive_name) == digest
        else:
            pkg.rename(target)
    result = dict(role="g4", package=target.name, directory=str(target), bundle=digest, parent=pred["bundle"],
                  previous_primary=pred["bundle"], runtime_stage="throughput5000/"+target.name,
                  native=pred["native"], source_native=pred["native"], files=len(index), changed=changes,
                  config_member=config_name, config_sha=changes[config_name], previous_config=origin["config_sha"],
                  source_archive=archive_name, prior_cap=origin["cap"], next_cap=origin["cap"], at=time.time())
    write("g4-release", result)
    return result


def suite(role, *, work=here, write=record, expected=None):
    rel = read(work/"g4-release.json")
    image = Path(rel["directory"])/"extracted"
    game = image/"game-v0.114.0"
    project = root if role == "public" else game
    env = dict(os.environ, STS2_DOTNET=str(image/"dotnet/dotnet"), STS2_GAME_DIR=str(game/"game/v0.114.0"),
               STS2_DLL=str(game/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"),
               STS2_VOCAB=str(game/"engine/catalog/vocab.txt"), STS2_NO_DOWNSIDE_RELICS=str(game/"engine/catalog/no_downside_relics.txt"),
               PYTHONPATH=str(project/"python"), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               DOTNET_EnableWriteXorExecute="0", DOTNET_TieredPGO="1", PYTHONDONTWRITEBYTECODE="1")
    official = "python/tests/test_forestcraft.py::test_evaluator_commits_real_fixed_seed_results"
    tests = ["python/tests","tools/remote/test_collector_relay.py","--deselect",official]
    if role == "public":
        tests.extend(["tools/colab/test_sync_forestcraft.py","tools/test_value_probe.py","tools/test_sim_pimc.py"])
    rows = []
    for i, group in enumerate(([official], tests)):
        dst = work/f"{role}-suite-{i}.log"
        with dst.open("w") as log:
            subprocess.run([sys.executable,"-m","pytest","-q","-p","no:cacheprovider",*group],
                           cwd=project,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=750)
        rows.append(dst.read_text().strip().splitlines()[-1])
    passed = sum(int(s.split()[0]) for s in rows)
    if expected is None:
        expected = read(p/(role+"-suite.json"))["passed"] + 2
    assert passed == expected, rows
    write(role+"-suite",dict(bundle=rel["bundle"],native=rel["native"],passed=passed,rows=rows,at=time.time()))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        print(build()["bundle"])
    else:
        suite(sys.argv[1])
