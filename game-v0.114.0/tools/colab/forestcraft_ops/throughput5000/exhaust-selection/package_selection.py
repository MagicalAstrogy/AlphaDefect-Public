"""Package the validated native selection fix on each role's actual parent and run its regression suite."""
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
t = here.parent
sys.path.insert(0, str(t / "arrow-release"))
import package_arrow as images
from package_arrow import read, save, sha, root, run
sys.path.insert(0, str(t / "macro-cuts"))
import release_cut

out = run / "performance_5000/exhaust-selection"
out.mkdir(exist_ok=True)
parent = t / "closed-hand"
test_name = "python/tests/test_forestcraft_exhaust_selection.py"


def record(name, data):
    for folder in (here, out):
        save(folder / (name + ".json"), data)


def build():
    check = read(here / "field-verified.json")
    assert check["corrected"]["next_state"] == check["original"]["next_state"]
    assert check["source_native"] == read(parent / "g4-release.json")["native"]
    native = here / "published/Sts2Headless.dll"
    assert sha(native) == check["native"] and check["repeated"] == 794
    source = root / "engine/Sts2Headless"
    g4 = read(parent / "g4-release.json")
    old_pins = read(Path(g4["directory"]) / "source-hashes.json")
    diff = {name: (sig, sha(source / name)) for name, sig in old_pins.items() if sha(source / name) != sig}
    assert set(diff) == {"AgentCardSelector.cs", "HeadlessFixes.cs", "Engine/RunSession.cs",
                         "Engine/Observation.cs", "Engine/Obs/Candidates.cs", "Engine/Obs/Cand29.cs"}
    test = "game-v0.114.0/" + test_name
    parts = {test: (root / test_name).read_bytes()}
    for name in ("Sts2Headless.dll", "Sts2Headless.pdb"):
        parts["game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/" + name] = (here / "published" / name).read_bytes()
    for role in ("g4", "tpu"):
        base = read(parent / (role + "-release.json"))
        assert base["native"] == check["source_native"]
        images.native_image(role, base, parts, work=here, write=record, native=check["native"],
                            source_changes=diff, added={test}, tpu_package="exhaust-selection-release")
    record("field-verified", check)
    record("source-changes", diff)


def main():
    build()
    for role in ("public", "g4", "tpu"):
        if (here / (role + "-suite.json")).is_file():
            continue
        expected = read(parent / (role + "-suite.json"))["passed"] + 2
        test = release_cut.suite if role == "public" else images.suite
        test(role, work=here, write=record, expected=expected)


if __name__ == "__main__":
    main()
