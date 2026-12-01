"""Match observed minibatch indices to committed learner updates and compare two fixed time windows."""
import json
import subprocess
import time

from stage import c, d, meta, reports, root, save

run = root / "python/runs/forestcraft_colab"
ranks = {"0","1","100","101","200","201","300","301","500","501","502","600","601"}


def load(path):
    return json.loads(path.read_text())


def lines(path):
    if path.is_file():
        with path.open("rb") as f:
            for line in f:
                if line.endswith(b"\n"):
                    yield json.loads(line)


def measure(entries, first, last):
    out = json.loads(subprocess.check_output(["python3", str(c/"capacity.py"), str(first), str(last)]))
    out["fresh_received_by_rank"] = out.pop("used_by_rank")
    elapsed = entries[last]["time"] - entries[first-1]["time"]
    out["collect_wall_percent"] = 100 * sum(entries[v]["t_collect"] for v in range(first,last+1)) / elapsed
    out["stale_received_percent"] = 100 * out["stale_received_fraction"]
    out["ppo_over_30s"] = [dict(version=v,ppo_s=entries[v]["t_ppo"]) for v in range(first,last+1) if entries[v]["t_ppo"]>30]
    return out


def assess():
    if (reports/"acceptance.json").is_file():
        existing=load(reports/"acceptance.json")
        assert existing["release"]==meta["bundle"] and existing["loaded_checkpoint"]["optimizer_equal"]
        return "VERIFIED"
    needed = ["switch.json","loaded-checkpoint.json","ppo-ranks.jsonl","course-at-handoff.json","resumed-course.json","window-before.json"]
    if not all((reports/p).is_file() for p in needed):
        return "Awaiting actual native resume and PPO records"
    sw = load(reports/"switch.json")
    loaded = load(reports/"loaded-checkpoint.json")
    resumed_course = load(reports/"resumed-course.json")
    assert resumed_course["course"]==load(reports/"course-at-handoff.json") and resumed_course["course_equal"]
    assert resumed_course["course_sha256"]==sw["curriculum_sha256"]
    assert loaded["version"] == loaded["checkpoint_version"] == sw["version"] and loaded["total_steps"]==sw["total_steps"]
    assert all(loaded[k] for k in ("model_equal","optimizer_equal","optimizer_state_equal","ema_equal")), loaded
    pre = load(reports/"window-before.json")
    first_needed = min(pre["start_version"]-1, sw["version"])
    keys = ("time","version","total_steps","epochs","t_collect","t_ppo","nan_skipped","remote_bad","remote_used","rank_lag")
    entries = {r["version"]:{k:r[k] for k in keys} for r in lines(run/"log.jsonl") if r["version"]>=first_needed}
    matched = {}
    for evidence in lines(reports/"ppo-ranks.jsonl"):
        version=evidence["version"]
        if version not in entries or version-1 not in entries:
            continue
        row=entries[version]
        assert evidence["total_steps"] == row["total_steps"]
        assert evidence["rows"] == row["total_steps"]-entries[version-1]["total_steps"]
        assert abs(evidence["nan_skipped"]-row["nan_skipped"])<1e-6 and evidence["epochs"]==row["epochs"]
        assert sum(v["used"] for v in evidence["ranks"].values()) == evidence["rows"]
        assert all(v["direct_post_switch"]+v["deferred_post_switch"]==v["post_switch"]<=v["used"]
                   for v in evidence["ranks"].values())
        assert evidence["checkpoint_version"]==sw["version"]
        assert sum(v["used"] for k,v in evidence["ranks"].items() if int(k)>=100)==row["remote_used"]
        matched[version]=evidence
    qualifying=[v for v,e in matched.items() if set(e["ranks"])==ranks and e["epochs"]>=1 and e["nan_skipped"]==0
                and entries[v]["remote_bad"]==0 and all(a["post_switch"]>0 for a in e["ranks"].values())]
    if not qualifying:
        return f"Awaiting one committed update with post-switch policy samples from every rank ({len(matched)} matched)"
    v=min(qualifying)
    evidence=matched[v]
    if not (reports/"first-accepted-ppo.json").is_file():
        save(reports/"first-accepted-ppo.json",evidence)
    # Predeclared: wait two minutes after actual use by all ranks, then measure whole contiguous updates.
    ready=entries[v]["time"]+120
    start=next((n for n in sorted(entries) if n>v and entries[n-1]["time"]>=ready),None)
    if start is None:return f"All ranks accepted at v{v}; warming"
    end=next((n for n in sorted(entries) if n>=start and entries[n]["time"]>=entries[start-1]["time"]+600),None)
    if end is None:return f"All ranks accepted at v{v}; {round(entries[max(entries)]['time']-entries[start-1]['time'])} of 600 seconds"
    assert set(range(start,end+1))<=set(matched), "Incomplete PPO evidence during the measurement"
    before=measure(entries,pre["start_version"],pre["end_version"]);after=measure(entries,start,end)
    applied=[n for n in range(start,end+1) if matched[n]["nan_skipped"]==0 and matched[n]["epochs"]>=1]
    total={r:sum(matched[n]["ranks"].get(r,{}).get("post_switch",0) for n in applied) for r in sorted(ranks,key=int)}
    after["updates_with_skipped_batches"]=[n for n in range(start,end+1) if n not in applied]
    assert all(total.values())
    assert sum(sum(x["used"] for x in matched[n]["ranks"].values()) for n in range(start,end+1))==after["steps"]
    if not (reports/"runtime-after.json").exists() or not (reports/"runtime-eval.json").exists():
        return "Measured both windows; waiting for the live module audits"
    er=load(reports/"runtime-eval.json")["sv-elf"]
    ev=next((r for r in lines(run/"eval.jsonl") if r["version"]==er["eval_progress"]["version"]),None)
    if not ev:return "Measured both windows; waiting for the observed evaluator to finish"
    assert ev["version"]>=sw["version"] and ev["runs"]==ev["expected_runs"]==len(ev["archetype_results"])
    state=load(run/"archetypes_state.json")
    summary=dict(zip_sha256=meta["zip_sha256"],base=meta["base"],release=meta["bundle"],game_manifest=meta["game_manifest_version"],
                 runtime_version="0.6.16.1",checkpoint=sw,loaded_checkpoint=loaded,curriculum_equal=resumed_course["course_equal"],
                 first_accepted=evidence,
                 post_window_rows_by_rank=total,before=before,after=after,
                 delta=dict(steps_per_second=after["steps_per_second"]-before["steps_per_second"],
                            throughput_percent=100*(after["steps_per_second"]/before["steps_per_second"]-1),
                            learner_wait_points=after["collect_wall_percent"]-before["collect_wall_percent"],
                            stale_points=after["stale_received_percent"]-before["stale_received_percent"]),
                 evaluation={k:ev[k] for k in ("version","runs","stuck","win_rate","floor_mean","archetype_epoch","archetypes")},
                 current_course={k:state[k] for k in ("phase","focus","epoch","mastery_streak","mastered")},
                 measured_at=time.time())
    save(reports/"acceptance.json",summary)
    return "VERIFIED"


if __name__=="__main__":
    print(assess(),flush=True)
