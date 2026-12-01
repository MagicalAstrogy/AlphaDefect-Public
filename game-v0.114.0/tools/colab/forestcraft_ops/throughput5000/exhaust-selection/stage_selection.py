"""Run the observed Jewel Dress-Up case on each staged runtime before admitting its engines."""
import hashlib
import json
from pathlib import Path
import sys
from package_selection import here, t, parent, root, read, record
import roll_roles as arrow

case_key = "game-v0.114.0/python/tests/fixtures/forestcraft_tree_of_wonders.json"


def releases(directory=here):
    verified = read(directory / "field-verified.json")
    for role in ("public", "g4", "tpu"):
        build_role = "g4" if role == "public" else role
        candidate = read(directory / (build_role + "-release.json"))
        suite = read(directory / (role + "-suite.json"))
        assert suite["bundle"] == candidate["bundle"] and suite["native"] == verified["native"]
        assert candidate["parent"] == read(parent / (build_role + "-release.json"))["bundle"]
    return read(directory / "g4-release.json")


def stage(role, *, directory=here, native_directory=None, write=record, extra_payload=None,
          property_expected=None, work_prefix="native-exhaust-selection-"):
    common = releases(directory)
    baseline = read(parent / (role + "-preflight.json"))
    expected = read(directory / "field-verified.json")["corrected"]
    files = {
        "native_probe.py": (t / "glade-lesson/native_probe.py").read_bytes(),
        "probe_arrow.py": (t / "arrow-release/probe_arrow.py").read_bytes(),
        "probe_closed.py": (parent / "probe_closed.py").read_bytes(),
        "selection_case.py": (here / "field_case.py").read_bytes(),
        "selection_case.json": (here / "field-case.json").read_bytes(),
    }
    for member in (arrow.prev.GLADE, arrow.arrow_key, case_key):
        files[member] = (root / member.removeprefix("game-v0.114.0/")).read_bytes()
    settings = dict(role=role, native=common["native"], old_native=common["source_native"],
                    ritsu=baseline["probe"]["ritsu"], work_prefix=work_prefix,
                    arrow_fixture=arrow.arrow_key, arrow_expected=dict(baseline["probe"]["arrow"], native=common["native"]),
                    closed_fixture=case_key, closed_expected=dict(baseline["probe"]["closed_hand"], native=common["native"]),
                    selection_expected=expected)
    if property_expected is not None:
        settings["property_expected"] = property_expected
        files.update(extra_payload)
    m = arrow.prev.m
    if role in ("g4", "tpu"):
        node = m.leader if role == "g4" else m.name
        ownership = read(m.c / "campaign-ownership.json")
        settings["boot"] = ownership["colab"][node]["boot"]
        release = read(directory / (role + "-release.json"))
        old = read(parent / (role + "-release.json"))
        package = Path(release["directory"])
        image = arrow.tree(role, release)
        for member in release["changed"]:
            files[member] = (image / member).read_bytes()
        files["manifest.json"] = (package / ("manifest.json" if role == "g4" else "release.json")).read_bytes()
        files["file-hashes.json"] = (package / "file-hashes.json").read_bytes()
        settings.update(stage=release["runtime_stage"], source_stage=old["runtime_stage"], parent=old["bundle"],
                        bundle=release["bundle"], changes=release["changed"], file_count=release["files"])
        if role == "g4":
            live = m.current_learner()
            assert (live["release"], live["boot"]) == (old["bundle"], settings["boot"])
            settings["pid"] = live["pid"]
    else:
        assert role in ("gce", "aws")
        node = role
        settings.update(arrow.cpu_role(role))
        assert settings["boot"] == baseline["boot"]
        native = {name: ((native_directory or here / "published") / name).read_bytes() for name in ("Sts2Headless.dll", "Sts2Headless.pdb")}
        settings["changes"] = {k: hashlib.sha256(v).hexdigest() for k, v in native.items()}
        files.update(native)
    result = directory / (role + "-preflight.json")
    if result.exists():
        q = read(result)
        assert q["boot"] == settings["boot"] and q["native"] == settings["native"] and q["probe"]["selection"] == expected
        assert q["probe"].get("saved_property") == property_expected
        return q
    settings["payload"] = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    program = "plan=" + repr(settings) + "\n" + (t / "arrow-release/stage_guest.py").read_text()
    q = json.loads(m.remote(node, program, arrow.prev.overlay(files), timeout=410 if property_expected is not None else 310))
    assert (q["boot"], q["native"], q["probe"]["selection"]) == (settings["boot"], settings["native"], expected)
    assert q["probe"].get("saved_property") == property_expected
    write(role + "-preflight", q)
    return q


if __name__ == "__main__":
    stage(sys.argv[1])
