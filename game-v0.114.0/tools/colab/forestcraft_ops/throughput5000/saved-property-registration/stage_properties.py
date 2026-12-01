"""Verify each assigned machine's immutable candidate with the original gameplay and property fixtures."""
from package_properties import here, t, y, root, x, read, record, sha
import sys
sys.path.insert(0, str(x))
import stage_selection as selection


def stage(role):
    cohort = read(y/"cohort-verified.json")
    assert cohort["input"]["matched"] == cohort["stock_stuck"] == 416 and not cohort["different_vs_healthy"]
    assert cohort["candidate"] == read(here/"g4-release.json")["native"] and cohort["corrected_stuck"] == 0
    combined = read(here/"combined-fixtures.json")
    assert combined["candidate"]==cohort["candidate"] and combined["source"]==cohort["source"]
    assert combined["repeat_count"]==794 and combined["corrected"]==read(here/"field-verified.json")["corrected"]
    fixture = root/"python/tests/fixtures/forestcraft_saved_property"
    harness = here/"probe-artifacts"
    pins = read(here/"harness.json")
    assert all(sha(fixture/name) == digest for name,digest in pins["source"].items())
    assert all(sha(harness/name) == digest for name,digest in pins["binary"].items())
    files = {name:(harness/name).read_bytes() for name in ("Probe.dll", "Probe.runtimeconfig.json", "Probe.deps.json")}
    files["saved-property-games.json"] = (fixture/"games.json").read_bytes()
    files["probe_properties.py"] = (here/"probe_properties.py").read_bytes()
    healthy = read(here/"fixture-healthy.json")
    assert healthy["native"] == cohort["source"] and healthy["fixture_sha"] == sha(fixture/"games.json")
    expected = {"frames":[o["frame"] for o in healthy["frames"]], "table":{k:healthy["table"][k] for k in
                ("ritsu", "names", "pcount", "bits", "hash", "patch", "finalized")}}
    return selection.stage(role, directory=here, write=record, native_directory=y/"published", extra_payload=files,
                           property_expected=expected, work_prefix="native-saved-property-")


if __name__ == "__main__":
    stage(sys.argv[1])
