"""Compare true run victories with the rewards paid by the continuing PPO actors."""
import gzip
import hashlib
import inspect
import json
from pathlib import Path
import struct
import sys
import time
from package_closed import here, t, read, record, run, sha

columns = ("gid","rank","start_act","floor","won","stuck","final_boss_wins","return","hp_shaped","dmg_shaped",
           "pot_cost","skip_cost","relic_shaped","wasted_potions","decisions","final_reward","final_value","final_decision")
limit = 1200


def episode_outcome(t, rank):
    # The actor has accumulated the complete return. Its arrays cover the final submitted segment.
    return [t["gid"],int(rank),int(t.get("start_act",0)),int(t["floor"]),int(t["win"]),int(t["stuck"]),
            sum(bool(won) for enc,won in t["bosses"] if enc.startswith("2:")),float(t["reward"]),
            float(t["hp_shaped"]),float(t["dmg_shaped"]),float(t["pot_cost"]),float(t["skip_cost"]),
            float(t["relic_shaped"]),int(t["pot_wasted"]),int(t["run_len"]),float(t["rewards"][-1]),
            float(t["values"][-1]),int(t["ragged"].header[-1,1])]


def build():
    previous=read(t/"learner-memory/g4-started.json")
    candidate=read(here/"g4-release.json")
    directory=Path(candidate["runtime_stage"]).name
    original=run/"native_updates"/Path(previous["stage"]).name/"ppo-audit.py"
    source=original.read_text()
    before='                with (directory / "ppo-ranks.jsonl").open("a") as f:'
    extra=f'''                if directory.name == {directory!r} and version <= boundary + {limit}:
                    try:
                        proof["run_outcomes"] = [episode_outcome(t, rank_of(t)) for t in (*values["runs"], *values["mids"])]
                    except Exception as exc:
                        proof["outcome_error"] = f"{{type(exc).__name__}}: {{exc}}"
'''
    assert source.count(before)==1 and source.count("def install(train, directory):")==1 and "episode_outcome" not in source
    src=source.replace("def install(train, directory):",inspect.getsource(episode_outcome)+"\n\ndef install(train, directory):").replace(before,extra+before)
    compile(src,"ppo-audit.py","exec")
    audit=here/"outcome-ppo-audit.py"
    if audit.exists():assert audit.read_text()==src
    else:audit.write_text(src)
    # Reuse genuine archived actor packets through the regular bridge decoder. This checks both metadata and ragged arrays.
    sys.path.insert(0,str(Path(candidate["directory"])/"extracted/game-v0.114.0/python"))
    from sts2rl.bridge import decode
    packets=0;totals=0;delta=0.;episodes={};digests=[]
    import numpy as np
    for arm in ("train","holdout"):
        folder=t/"forest-training-mix/step-size"/arm
        meta=read(folder/"cohort.json")
        digests.append(sha(folder/"cohort.json"))
        for item in meta["files"]:
            if item["mode"]!=1:continue
            raw=(folder/item["file"]).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==item["sha"]
            h,n=struct.unpack_from("<QQ",raw,4);assert len(raw)==20+h+n
            _,rank,packet=decode(raw[20:20+h],raw[20+h:]);packets+=1
            gid=packet["gid"];episodes[gid]=episodes.get(gid,0.)+float(packet["rewards"].sum(dtype=np.float64))
            if not packet.get("segment"):
                row=dict(zip(columns,episode_outcome(packet,rank),strict=True))
                assert row["gid"]==gid and row["won"]==packet["win"] and row["decisions"]>=packet["len"]
                err=abs(row["return"]-episodes.pop(gid));delta=max(delta,err);assert err<1.e-4
                assert row["final_reward"]==float(packet["rewards"][-1]) and json.loads(json.dumps(row))==row
                totals+=1
    assert totals>12 and packets>totals
    p=dict(parent=sha(original),candidate=sha(audit),release=candidate["bundle"],stage=directory,columns=columns,
           updates=limit,archived_cohorts=digests,real_segments=packets,complete_games=totals,maximum_reward_error=delta)
    record("outcome-observer",p)
    return p


def analyze(n):
    import bisect
    import numpy as np
    spec=read(here/"outcome-observer.json");start=read(here/"g4-started.json");lo=start["version"]+1;hi=lo+n-1
    assert sha(here/"outcome-ppo-audit.py")==spec["candidate"] and start["release"]==spec["release"] and n<=limit
    audit=run/"native_updates"/spec["stage"]/"ppo-ranks.jsonl"
    def logs(path):
        with path.open("rb") as stream:
            for b in stream:
                if b.endswith(b"\n"):
                    obj=json.loads(b)
                    if lo<=obj["version"]<=hi: yield obj
    obs={r["version"]:r for r in logs(audit)}
    pub={r["version"]:r for r in logs(run/"log.jsonl")}
    if len(pub)!=n or len(obs)!=n:return False
    assert pub.keys()==obs.keys()
    seen={};all_rows=[];steps=0;duplicates=0
    for version in range(lo,hi+1):
        saved=obs[version];r=pub[version];assert "outcome_error" not in saved
        rows=[dict(zip(spec["columns"],x,strict=True)) for x in saved["run_outcomes"]]
        floor=[x for x in rows if x["start_act"]==0];steps+=saved["rows"]
        assert len(floor)==r["run_episodes"] and sum(x["decisions"] for x in floor)==r["run_steps"]
        assert sum(x["won"] for x in floor)==round(len(floor)*(r["run_win_rate"] or 0))
        if floor:assert abs(sum(x["return"] for x in floor)/len(floor)-r["run_return"])<0.000051
        for k,v in r.get("mid_runs",{}).items():
            subset=[x for x in rows if x["start_act"]==int(k)]
            assert [len(subset),sum(x["decisions"] for x in subset),sum(x["floor"] for x in subset),sum(x["won"] for x in subset)]==v
        for x in rows:
            if x["gid"] in seen:
                assert seen[x["gid"]]==x
                duplicates+=1
            else:
                seen[x["gid"]]=x
                all_rows.append(x)
    def comparison(wins,losses):
        if not wins or not losses:return None
        a=sorted(x["return"] for x in wins);b=sorted(x["return"] for x in losses)
        total=len(a)*len(b)
        mis=sum(len(b)-bisect.bisect_left(b,y) for y in a)/total
        return dict(wins=len(a),losses=len(b),all_pairs=total,fraction_loss_return_at_least_win=mis,
                    win_quantiles=np.quantile(a,[0,.1,.5,.9,1]).tolist(),loss_quantiles=np.quantile(b,[0,.1,.5,.9,1]).tolist(),
                    win_final_td_median=float(np.median([x["final_reward"]-x["final_value"] for x in wins])),
                    loss_final_td_median=float(np.median([x["final_reward"]-x["final_value"] for x in losses])))
    groups={}
    for act in (0,1,2):
        cohort=[x for x in all_rows if x["start_act"]==act]
        wins=[x for x in cohort if x["won"] and not x["stuck"]]
        lost=[x for x in cohort if not x["won"] and not x["stuck"]]
        groups[str(act)]=dict(completed=len(cohort),wins=len(wins),stuck=sum(x["stuck"] for x in cohort),
              any_loss=comparison(wins,lost),lost_second_boss=comparison(wins,[x for x in lost if x["final_boss_wins"]==1]),
              final_boss_wins_histogram={str(i):sum(x["final_boss_wins"]==i for x in cohort) for i in range(3)})
    record("real-returns-"+str(n),dict(versions=[lo,hi],owner=start["pid"],observer=spec["candidate"],verified_updates=n,
           optimizer_rows=steps,received_finished_or_stuck_runs=len(seen)+duplicates,duplicate_packets=duplicates,distinct_runs=len(seen),groups=groups,at=time.time()))
    return True


if __name__ == "__main__":
    if sys.argv[-1]=="build":
        build()
    else:
        for n in (10,200,600,limit):
            while not (here/"g4-started.json").is_file() or not (run/"native_updates"/read(here/"outcome-observer.json")["stage"]/"ppo-ranks.jsonl").is_file() or read(run/"status.json")["version"]<read(here/"g4-started.json")["version"]+n or not analyze(n):
                if read(run/"archetypes_state.json")["mastered"]:sys.exit()
                time.sleep(35)
