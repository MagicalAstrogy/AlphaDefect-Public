"""Check recovery, a real evaluation and sustained simulator memory for the admitted learner."""
import ast
import gzip
import importlib.util
import statistics
import tempfile
from types import SimpleNamespace
from roll_common import *

if str(m.root/"python") not in sys.path:
    sys.path.insert(0,str(m.root/"python"))
from sts2rl.archetypes import evaluation_seeds, sample_eval_archetypes

def freeze_kit(start, directory=w, files=None, write_receipt=record):
    cold = c / "recover-primary"
    kit = directory / "restore-kit"
    kit.mkdir(exist_ok=True)
    spec = importlib.util.spec_from_file_location("forestcraft_prepare", cold / "prepare.py")
    prepare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prepare)
    prepare.d = kit
    profile_name = "profile-" + Path(start["stage"]).name + ".json"
    profile = read(cold / profile_name)
    assert sha(cold / profile_name) == start["profile_sha"]
    assert profile["reserved_physical_cores"] == 2
    assert profile["env"]["STS2_ACTOR_ENGINE_RECYCLE_MIB"] == str(start["recycle_mib"])
    for source, dest in [(cold / profile_name, kit / profile_name), (cold / "resume.py", kit / "resume.py")]:
        shutil.copyfile(source, dest)
    for name, expected, variants in [("train-config.json", profile["config_sha256"], "configurations"),
                                      ("learner-gpu-sampler.py", profile["sampler_sha256"], "samplers")]:
        source = cold / name
        if sha(source) != expected:
            source = cold / variants / (expected + source.suffix)
        assert sha(source) == expected
        shutil.copyfile(source, kit / name)
    prepare.prepare()
    idx = read(kit / "index.json")
    assert idx["version"] >= start["version"] + 5 and idx["archive_sha256"] == start["release"]
    archive = c / idx["runtime_stage"] / idx["runtime_archive"]
    with tempfile.TemporaryDirectory(dir=directory, prefix="cold-") as temp:
        dest = Path(temp) / "campaign"
        subprocess.run([sys.executable, str(cold / "restore_tree.py"), str(kit / "index.json"), str(archive),
                        str(kit / "state.tar"), str(dest)], check=True, timeout=210)
        runtime = dest / start["stage"] / "release"
        py = runtime / "game-v0.114.0/python"
        assert sha(runtime / native_key) == start["native"]
        native_r = read(dest / "recovery/restored.json")["runtime"]
        assert native_r["files"] == (meta("g4")["files"] if files is None else files)
        assert sha(dest / "recovery/profile.json") == start["profile_sha"]
        # Exercise the same restored policy, optimizer states and v30 game reset as the previous genuine cold drill.
        source = ast.parse((t / "cpu-profile/verify-identity-recovery.py").read_text())
        code, = [n.value.value for n in ast.walk(source) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
                 and any(isinstance(x, ast.Name) and x.id == "code" for x in n.targets)]
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   DOTNET_TieredPGO="1", DOTNET_EnableWriteXorExecute="0", DOTNET_ROOT=str(dest / "dotnet"))
        for key in ("STS2_DOTNET", "STS2_GAME_DIR", "STS2_VOCAB", "STS2_NO_DOWNSIDE_RELICS"):
            env[key] = str(dest / Path(profile["env"][key]).relative_to("/content/sv_rl"))
        proc = subprocess.run([sys.executable, "-I", "-c", code, str(py), str(dest / "runs/forestcraft"),
                               str(dest / "memory-update/train-config.json")], env=env, text=True, capture_output=True, timeout=160)
        if proc.returncode:raise RuntimeError("Cold probe failed: " + proc.stderr[-600:])
        real = json.loads(proc.stdout.splitlines()[-1])
        assert (real["version"], real["steps"], real["model"], real["adam"], real["muon"], real["ema"], real["v30_frames"]) == (
            idx["version"], idx["total_steps"], 163, 124, 38, 162, 13)
        write_receipt("g4-cold-restore", dict(**real, archive=idx["archive_sha256"], checkpoint=idx["checkpoint_sha256"],
               state_sha256=idx["state_sha256"], native=start["native"], files=native_r["files"], boot=start["boot"],
               profile_sha=start["profile_sha"], recycle_mib=start["recycle_mib"], restored_on="local CPU", at=time.time()))


def matches_exam(cfg,course,ev):
    state=dict(course,phase=ev["archetype_phase"],epoch=ev["archetype_epoch"],focus=ev["archetypes"],eval_cursor=ev["eval_cursor"])
    seeds=evaluation_seeds(SimpleNamespace(eval_runs=cfg["eval_runs"],eval_seeds=cfg.get("eval_seeds")),state)
    if not (len(seeds)==ev["expected_runs"]==ev["runs"]==len(ev["archetype_results"])==len(ev["res"])):
        return False
    groups,_=sample_eval_archetypes(state,len(seeds),ev["version"])
    rows=sorted(ev["archetype_results"],key=lambda r:r["tag"])
    return all(row["tag"]==i and row["seed"]==seeds[i] and row["archetypes"]==groups[i] for i,row in enumerate(rows))


def check_eval(start, write_receipt=record):
    path = run / "eval.jsonl"
    if not path.exists():return
    cfg = read(run / "config.json")
    course = read(run / "archetypes_state.json")
    for line in path.read_bytes().splitlines(keepends=True):
        if not line.endswith(b"\n"):continue
        ev = json.loads(line)
        if ev["version"] <= start["version"] or not matches_exam(cfg,course,ev):continue
        report={k:ev[k] for k in ("version","total_steps","time","seconds","runs","win_rate","reach_act3","weights",
                "floor_mean","stuck","seed_set","archetype_phase","archetype_epoch","archetypes")}
        write_receipt("g4-first-eval",dict(**report,source_learner=start["pid"],native=start["native"]))
        return


def memory(start):
    body = g4.remote_program("""
import psutil
folder=b/stage;pidfile=b/"forestcraft-job.pid";p=psutil.Process(pid)
assert int(pidfile.read_text())==pid and p.environ()["STS2_ACTOR_ENGINE_RECYCLE_MIB"]==str(limit)
rows=(folder/"engine-memory.jsonl").read_bytes().splitlines(keepends=True)
rows=[json.loads(l) for l in rows if l.endswith(b"\\n")]
print(json.dumps(dict(boot=boot,paused=p.status()==psutil.STATUS_STOPPED or (folder/"resource-pause.json").is_file(),rows=rows)))
""",stage=start["stage"],pid=start["pid"],limit=start["recycle_mib"])
    data = json.loads(m.remote(m.leader,body,timeout=48))
    assert data["boot"]==start["boot"]
    if not data["rows"]:return
    rows=data["rows"]
    assert all(q["pid"]==start["pid"] for q in rows)
    assert all(b["version"]>=a["version"] and b["steps"]>=a["steps"] and b["time"]>=a["time"] for a,b in zip(rows,rows[1:]))
    begin=rows[0]["time"]; warm=[q for q in rows if q["time"]>=begin+600]
    report=dict(learner=start["pid"],limit_mib=start["recycle_mib"],boot=data["boot"],paused=data["paused"],
                coverage_s=rows[-1]["time"]-begin,coverage_after_warm_s=warm[-1]["time"]-warm[0]["time"] if warm else 0,
                samples=len(rows),version=rows[-1]["version"],latest_free_gib=rows[-1]["available_gib"],
                min_after_warm_gib=min((r["available_gib"] for r in warm),default=None),recycles_seen=rows[-1]["recycles_seen"],at=time.time())
    record("g4-memory-latest",report)
    if data["paused"]:raise RuntimeError("The learner reached the real memory guard")
    if report["coverage_after_warm_s"]<3600 or report["recycles_seen"]<240:return
    assert warm[-1]["steps"]>warm[0]["steps"] and min(r["count"] for r in warm)>=200
    raw=b"".join((json.dumps(row,separators=(",",":"))+"\n").encode() for row in rows)
    dest=out/"g4-memory-hour.jsonl.gz";tmp=dest.with_suffix(".incoming")
    tmp.write_bytes(gzip.compress(raw,compresslevel=5,mtime=0));tmp.replace(dest)
    record("g4-memory-hour",dict(**report,initial_version=warm[0]["version"],last_version=warm[-1]["version"],
           committed_steps=warm[-1]["steps"]-warm[0]["steps"],peak_simulator_anon_mib=max(r["max_anon_mib"] for r in warm),
           median_free_gib=statistics.median(r["available_gib"] for r in warm),raw_sha256=sha(dest)))


def main():
    while not (w/"g4-admission.json").exists():time.sleep(8)
    start=read(w/"g4-started.json")
    while not all((w/(n+".json")).is_file() for n in ("g4-cold-restore","g4-first-eval","g4-memory-hour")):
        if not (w/"g4-cold-restore.json").exists():
            current=read(run.parent/".forestcraft_recovery/current/recovery.json")
            if current["runtime_release"]==start["release"] and current["version"]>=start["version"]+5:freeze_kit(start)
        if not (w/"g4-first-eval.json").exists():check_eval(start)
        if not (w/"g4-memory-hour.json").exists():
            try:memory(start)
            except (OSError,subprocess.SubprocessError):pass
        if all((w/(n+".json")).is_file() for n in ("g4-cold-restore","g4-first-eval","g4-memory-hour")):break
        time.sleep(40)

if __name__=="__main__":main()
