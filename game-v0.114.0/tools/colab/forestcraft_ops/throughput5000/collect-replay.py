"""Verify the common data/weights, actual epoch counts, memory limit and the resumed production learner."""
import json
import statistics
import sys
import time
from pathlib import Path

w=Path(__file__).resolve().parent
sys.path.insert(0,str(w.parent/"ritsu-06161"))
from stage import root,remote,save
out=root/"python/runs/forestcraft_colab/performance_5000"
def read(p):return json.loads(p.read_text())


def measure():
    code=r"""
from pathlib import Path
import json
b=Path('/content/sv_rl');w=b/'throughput5000/fixed-ppo';r=b/'runs/forestcraft'
pid=(b/'forestcraft-job.pid').read_text().strip();args=(Path('/proc')/pid/'cmdline').read_bytes().split(bytes(1))
rec=lambda f:json.loads(f.read_text()) if f.is_file() else {}
if (w/'failed').is_file():
 log=w/'cases.log'
 raise RuntimeError("Native replay interrupted; canonical learner resumed. "+log.read_text(errors="replace")[-380:])
s=rec(r/'status.json')
print(json.dumps(dict(pid=pid,live=any(a.endswith((b'/forestcraft-job.sh',b'/train_defect.py')) for a in args),version=s['version'],
 native=any(a.endswith(b'/train_defect.py') for a in args),switch=rec(w/'learner-switch.json'),complete=(w/'completed').is_file(),
 studies={f.stem:rec(f) for f in sorted(w.glob('*-e*.json')) if f.stem[:1].isdigit()})))
"""
    state=json.loads(remote("sv-elf",code))
    assert state["live"]
    if not state["complete"] or not state["native"] or state["version"]<=state["switch"].get("version",10**12):
        return f"v{state['version']} completed timing cases {sorted(state['studies'])}"
    studies=state.pop("studies");ids=["16384-e3","32768-e3","32768-e2"]
    assert sorted(studies)==sorted(ids)
    ck=read(out/"control-switch.json")
    snapshots={v["checkpoint_sha256"] for v in studies.values()}
    cohorts={v["cohort_sha256"] for v in studies.values()}
    sources={v["native_train_sha256"] for v in studies.values()}
    assert snapshots=={ck["sha256"]} and len(cohorts)==len(sources)==1
    results={}
    for key in ids:
        r=studies[key];bs,ep=r["config"]
        assert r["version"]==ck["version"] and r["device"]=="cuda" and r["effective_decisions"]==65536
        assert r["controlled_passes"] and r["minibatch"]==1024 and r["grad_accum"]==2
        assert sum(f["used"] for f in r["sources"])==65536 and r["sources"]==studies[ids[0]]["sources"]
        trials=[t for t in r["trials"] if not t["warmup"]]
        assert len(trials)>=3 and sum(t["warmup"] for t in r["trials"])==1
        for t in r["trials"]:
            assert 0<t["board_bound_bytes"]<19_000_000_000 and t["epochs"]==[ep]*(65536//bs)
        times=[t["seconds_per_10000"] for t in trials]
        results[key]=dict(config=[bs,ep],seconds_per_10000=statistics.median(times),repeated_times=times,
                          full_gpu_peak=max(t["gpu_peak_nvml_bytes"] for t in r["trials"]),
                          max_memory_bound=max(t["board_bound_bytes"] for t in r["trials"]))
    base,large,short=[results[i]["seconds_per_10000"] for i in ids]
    effects=dict(double_batch_percent_ppo_time_saved=100*(1-large/base),
                 remove_one_epoch_percent_ppo_time_saved=100*(1-short/large),
                 combined_percent_ppo_time_saved=100*(1-short/base))
    save(out/"matched-ppo.json",dict(checkpoint_sha256=ck["sha256"],cohort_sha256=next(iter(cohorts)),cases=results,raw=studies,
                                    effects=effects,production_resume=state))
    return "COMPLETE "+json.dumps(results)


if __name__=="__main__":
    while True:
        message=measure();print(message,flush=True)
        if message.startswith("COMPLETE"):break
        time.sleep(30)
