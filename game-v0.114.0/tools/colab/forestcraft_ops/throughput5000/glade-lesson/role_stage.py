"""Check and stage the exact validated native revision on each currently assigned collector."""
import argparse
import concurrent.futures
import hashlib
import json
import sys
from pathlib import Path

from build_roles import w, t, c, u, l, case, root, out, read, record, sha

sys.path.insert(0, str(l))
from roll_common import g4, m, overlay


def checks():
    native = read(case / "verified.json")["candidate"]
    for role in ("g4", "tpu"):
        release = read(w / (role + "-release.json"))
        suite = read(w / (role + "-suite.json"))
        assert suite["bundle"] == release["bundle"] and suite["native"] == release["native"] == native
        assert suite["result"].startswith("46 passed")
    assert (case / "full-public-suite.log").read_text().splitlines()[-1].startswith("49 passed, 1 skipped")
    controls = read(t / "native-incidents-late/glade-active-controls/result.json")
    assert len(controls) >= 16 and all(v["stuck"] and v["action_index"] == v["actions_expected"] for v in controls)
    return read(w / "g4-release.json")


def cpu_role(role):
    if role == "gce":
        west = c / "gce-west4"
        admission = read(west / "admission.json")
        launch = read(west / "release.json")
        assert admission["release"] == launch["bundle"] and admission["zone"] == "europe-west4-a"
        directory = "/content/sv_rl/throughput5000/native-" + launch["bundle"][:12] + "/release/game-v0.114.0"
        profile = launch["config_sha"]
        trial = t / "certified-practice"
        if (trial / "admission.json").is_file() and not (trial / "restored.json").is_file():
            active = read(trial / "admission.json")
            assert active["boot"] == admission["host"]["boot"] and active["mapped"] == 30
            directory, profile = active["role_dir"], active["config"]
        reconnect = t / "weight-reconnect"
        if (reconnect / "admission.json").is_file() and not (reconnect / "rolled-back.json").is_file():
            active = read(reconnect / "admission.json")
            assert active["boot"] == admission["host"]["boot"] and active["maps"] == 30
            directory, profile = active["role_dir"], active["config"]
        arrow = t / "arrow-release"
        if (arrow / "gce-admission.json").is_file():
            proof, service = read(arrow / "gce-admission.json"), read(arrow / "gce-process.json")
            assert proof["boot"] == service["boot"] == admission["host"]["boot"] and proof["maps"] == 30
            directory, profile = service["sampler_directory"], service["config"]
        return dict(role_dir=directory, boot=admission["host"]["boot"], config_sha=profile,
                    rank="500", worlds=30, unit="forestcraft-gce-collector.service")
    old = read(l / "aws-incumbent.json")
    memory = t / "aws-memory"
    if (memory / "admission.json").is_file():
        active = read(memory / "admission.json")
        assert active["boot"] == old["boot"] and active["maps"] == 20 and active["config"] == old["config_sha"]
        old["role_dir"] = active["role_dir"]
    return {k: old[k] for k in ("role_dir", "boot", "config_sha", "rank", "worlds", "unit")}


def one(role):
    common = checks()
    proof = w / (role + "-preflight.json")
    if proof.is_file():
        assert read(proof)["native"] == common["native"]
        return read(proof)
    case_name = "game-v0.114.0/python/tests/fixtures/forestcraft_glade_boss_pair.json"
    files = {"native_probe.py": (w / "native_probe.py").read_bytes(),
             case_name: (root / case_name.split("/",1)[1]).read_bytes()}
    params = dict(role=role, native=common["native"], old_native=common["source_native"],
                  ritsu=read(c / "gce-west4/release.json")["ritsu"])
    if role in ("g4", "tpu"):
        q = read(w / (role + "-release.json"))
        folder = Path(q["directory"])
        tree = folder / "extracted" if role == "g4" else folder / "verified" / q["bundle"][:12]
        for name in q["changed"]:
            files[name] = (tree / name).read_bytes()
        files["file-hashes.json"] = (folder / "file-hashes.json").read_bytes()
        files["manifest.json"] = (folder / ("manifest.json" if role == "g4" else "release.json")).read_bytes()
        previous = read(l / (role + "-release.json"))
        assert previous["bundle"] == q["parent"]
        params.update(parent=q["parent"], stage=q["runtime_stage"], bundle=q["bundle"],
                      changes=q["changed"], file_count=q["files"], source_stage=previous["runtime_stage"])
        if role == "g4":
            start = read(l / "g4-started.json")
            params.update(boot=start["boot"], pid=start["pid"])
        else:
            assert (t / "tpu-direct-serving/maintenance").is_file(), "TPU workload management requires the available official SSH session"
            params["boot"] = read(u / "host.json")["boot"]
    else:
        params.update(cpu_role(role))
        changes = {}
        for name in ("Sts2Headless.dll", "Sts2Headless.pdb"):
            file = case / "published" / name
            files[name] = file.read_bytes()
            changes[name] = sha(file)
        params["changes"] = changes
    params["payload"] = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    body = (w / "stage_guest.py").read_text()
    if role == "g4":
        code, node = g4.remote_program(body, plan=params), m.leader
    elif role == "tpu":
        code, node = m.code(body, plan=params), m.name
    else:
        code, node = "plan=" + repr(params) + "\n" + body, role
    result = json.loads(m.remote(node, code, overlay(files), timeout=165))
    assert result["native"] == common["native"] and result["boot"] == params["boot"]
    record(role + "-preflight", result)
    print(role, result["files"], result["probe"]["second_boss"], result["native"], flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("roles", nargs="+", choices=["g4", "tpu", "gce", "aws"])
    args = parser.parse_args()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(one, args.roles))
