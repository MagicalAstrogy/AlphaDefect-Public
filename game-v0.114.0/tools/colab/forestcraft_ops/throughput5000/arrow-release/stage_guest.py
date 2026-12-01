"""Install candidate files beside the live runtime and replay the recorded encounter."""
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def install_file(path, data):
    if path.exists():
        assert path.read_bytes() == data, str(path)
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(data)
        tmp = Path(stream.name)
    tmp.replace(path)


def stage_tree(src, dest, index, changes, files):
    assert set(changes) <= set(index)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            tree = Path(tmp) / "tree"
            for name, (expected, mode) in index.items():
                assert not Path(name).is_absolute() and ".." not in Path(name).parts
                item = tree / name
                item.parent.mkdir(parents=True, exist_ok=True)
                if name in changes:
                    data = files[name]
                    assert hashlib.sha256(data).hexdigest() == expected == changes[name]
                    item.write_bytes(data)
                    item.chmod(mode)
                else:
                    os.link(src / name, item)
            verify_tree(tree, index)
            tree.rename(dest)
    verify_tree(dest, index)


def verify_tree(tree, index):
    for name, (expected, mode) in index.items():
        path = tree / name
        assert digest(path) == expected and (path.stat().st_mode & 0o111) == (mode & 0o111), name


def main(plan):
    role = plan["role"]
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    assert boot == plan["boot"]
    home = Path("/content/sv_rl")
    case_key = "game-v0.114.0/python/tests/fixtures/forestcraft_glade_boss_pair.json"
    engine_key = "game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|gz") as archive:
        contents = {member.name: archive.extractfile(member).read() for member in archive if member.isfile()}
    assert {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()} == plan["payload"]
    probe = contents.pop("native_probe.py")
    preview_probe = contents.pop("probe_previews.py", None)
    reward_probe = contents.pop("probe_reward.py", None)
    if role in ("g4", "tpu"):
        assert Path("/proc/self/cgroup").read_text().strip() == "0::/"
        if role == "g4":
            old = home / plan["source_stage"]
            assert read(old / "manifest.json")["bundle"] == plan["parent"]
            assert int((home / "forestcraft-job.pid").read_text()) == plan["pid"]
            source = old / "release"
            lab = home / plan["stage"]
            dest = lab / "release"
        else:
            lab = home / "tpu-v6e1"
            assert read(lab / "adaptive-release.json")["bundle"] == plan["parent"]
            source = lab / ("standby-" + plan["parent"][:12])
            dest = lab / plan["stage"]
        assert digest(source / engine_key) == plan["old_native"]
        manifest, index = map(json.loads, (contents["manifest.json"], contents["file-hashes.json"]))
        assert manifest["bundle"] == plan["bundle"] and len(index) == plan["file_count"]
        stage_tree(source, dest, index, plan["changes"], contents)
        if role == "tpu" and manifest.get("lesson_config_sha256"):
            baseline = read(lab / "train-config.json")
            lesson = read(dest / "forestcraft-lesson-config.json")
            assert digest(dest / "forestcraft-lesson-config.json") == manifest["lesson_config_sha256"]
            changed = {k for k in baseline if baseline[k] != lesson.get(k)}
            assert baseline.keys() == lesson.keys()
            assert changed == {"run_start_probs", "boss_act_probs", "boss_chain_share", "second_boss_share"}, sorted(changed)
        if role == "g4":
            for name in ("manifest.json", "file-hashes.json"):
                install_file(lab / name, contents[name])
            install_file(lab / "ppo-audit.py", (old / "ppo-audit.py").read_bytes())
        project = dest / "game-v0.114.0"
        native = dest / engine_key
        game = project / "game/v0.114.0"
        dotnet = dest / "dotnet/dotnet"
        python = "/usr/bin/python3" if role == "g4" else str(lab / "xla-env312/bin/python")
        work = lab / ("preflight-" + plan["bundle"][:12])
        else_pid = None
    else:
        pid = int(subprocess.check_output(["systemctl", "show", plan["unit"], "-p", "MainPID", "--value"]))
        proc = Path("/proc") / str(pid)
        args = os.fsdecode((proc / "cmdline").read_bytes()).rstrip(chr(0)).split(chr(0))
        env = dict(v.split("=", 1) for v in os.fsdecode((proc / "environ").read_bytes()).split(chr(0)) if "=" in v)
        entry = Path(next(v for v in args if v.endswith("/tools/remote/remote_actors.py")))
        project = entry.parents[2]
        assert str(project) == plan["role_dir"] and args[args.index("--rank0")+1] == plan["rank"]
        assert digest(Path(args[args.index("--config")+1])) == plan["config_sha"]
        worlds = int(args[args.index("--actors")+1]) * int(args[args.index("--envs")+1])
        assert worlds == plan["worlds"]
        previous = Path(env["STS2_DLL"])
        assert digest(previous) == plan["old_native"]
        source = previous.parent
        work = home / "throughput5000" / (plan.get("work_prefix", "native-glade-") + plan["native"][:12])
        dest = work / "engine"
        index = {str(f.relative_to(source)): [digest(f), f.stat().st_mode & 0o777]
                 for f in source.rglob("*") if f.is_file()}
        for name, expected in plan["changes"].items():
            index[name][0] = expected
        stage_tree(source, dest, index, plan["changes"], contents)
        native = dest / "Sts2Headless.dll"
        dotnet, game, python = Path(env["STS2_DOTNET"]), Path(env["STS2_GAME_DIR"]), args[0]
        else_pid = pid
    assert digest(native) == plan["native"]
    work.mkdir(parents=True, exist_ok=True)
    script = work / "native_probe.py"
    install_file(script, probe)
    env = dict(os.environ, STS2_DOTNET=str(dotnet), STS2_GAME_DIR=str(game),
               DOTNET_EnableWriteXorExecute="0", DOTNET_TieredPGO="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    result = subprocess.run(["nice", "-n", "15", python, "-I", str(script), str(project), str(native)],
                            env=env, input=contents[case_key], capture_output=True, timeout=110)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-1800:])
    proof = json.loads(result.stdout)
    assert proof["native"] == plan["native"] and proof["ritsu"] == plan["ritsu"]
    assert proof["actions"] == 103 and proof["second_hp"] == 59
    if preview_probe is not None:
        path = work / "probe_previews.py"
        install_file(path, preview_probe)
        checked = subprocess.run(["nice", "-n", "15", python, "-I", str(path), "physical", "--project", str(project),
                                  "--dll", str(native), "--format", "30"], env=env, capture_output=True, timeout=110)
        if checked.returncode:
            raise RuntimeError(checked.stderr.decode(errors="replace")[-1800:])
        proof["previews"] = json.loads(checked.stdout)
        assert proof["previews"] == plan["preview_expected"]
    if reward_probe is not None:
        entry = work / "probe_reward.py"
        install_file(entry, reward_probe)
        tested = subprocess.run(["nice", "-n", "15", python, "-I", str(entry), str(project), str(native)],
                                env=env, input=contents[plan["reward_fixture"]], capture_output=True, timeout=130)
        if tested.returncode:
            raise RuntimeError(tested.stderr.decode(errors="replace")[-1200:])
        proof["calamity"] = json.loads(tested.stdout)
        assert proof["calamity"] == plan["reward_expected"]
    if "puppet_cases" in plan:
        runner = work / "probe_puppets.py"
        install_file(runner, contents["probe_puppets.py"])
        tested = subprocess.run(["nice", "-n", "15", python, "-I", str(runner), str(project), str(native)], env=env,
                                input=contents["puppet-cases.json"], capture_output=True, timeout=150)
        if tested.returncode:
            raise RuntimeError(tested.stderr.decode(errors="replace")[-1500:])
        proof["puppets"] = json.loads(tested.stdout)
        assert proof["puppets"] == plan["puppet_cases"]
    arrow = work / "probe_arrow.py"
    install_file(arrow, contents["probe_arrow.py"])
    branch = subprocess.run(["nice", "-n", "15", python, "-I", str(arrow), str(project), str(native)], env=env,
                            input=contents[plan["arrow_fixture"]], capture_output=True, timeout=130)
    if branch.returncode:
        raise RuntimeError(branch.stderr.decode(errors="replace")[-1600:])
    proof["arrow"] = json.loads(branch.stdout)
    assert proof["arrow"] == plan["arrow_expected"]
    if "closed_fixture" in plan:
        script = work / "probe_closed.py"
        install_file(script, contents["probe_closed.py"])
        checked = subprocess.run(["nice","-n","15",python,"-I",str(script),str(project),str(native)],env=env,
                                 input=contents[plan["closed_fixture"]],capture_output=True,timeout=150)
        if checked.returncode:
            raise RuntimeError(checked.stderr.decode(errors="replace")[-1800:])
        proof["closed_hand"] = json.loads(checked.stdout)
        assert proof["closed_hand"] == plan["closed_expected"]
    if "selection_expected" in plan:
        script = work / "selection_case.py"
        install_file(script, contents["selection_case.py"])
        selected = subprocess.run(["nice", "-n", "15", python, "-I", str(script), str(project), str(native)],
                                  env=env, input=contents["selection_case.json"], capture_output=True, timeout=160)
        if selected.returncode:
            raise RuntimeError(selected.stderr.decode(errors="replace")[-1800:])
        proof["selection"] = json.loads(selected.stdout)
        assert proof["selection"] == plan["selection_expected"]
    if "property_expected" in plan:
        for name in ("probe_properties.py","Probe.dll","Probe.deps.json","Probe.runtimeconfig.json"):
            install_file(work / name, contents[name])
        result = subprocess.run(["nice", "-n", "15", python, "-I", str(work / "probe_properties.py"),
                                 str(project), str(native), str(work / "Probe.dll")], env=env,
                                input=contents["saved-property-games.json"], capture_output=True, timeout=230)
        if result.returncode:
            raise RuntimeError(result.stderr.decode(errors="replace")[-1900:])
        proof["saved_property"] = json.loads(result.stdout)
        assert proof["saved_property"] == plan["property_expected"]
    print(json.dumps(dict(role=role, boot=boot, previous=plan["old_native"], remote_directory=str(dest),
                          source_pid=else_pid or plan.get("pid"), previous_directory=str(source),
                          native=proof["native"], bundle=plan.get("bundle"), files=len(index), probe=proof, at=time.time())))


main(plan)
