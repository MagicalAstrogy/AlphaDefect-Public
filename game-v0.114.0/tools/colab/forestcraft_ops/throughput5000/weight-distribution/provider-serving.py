"""Bounded live comparison of approved official Colab weight connections, using the same serving actor processes."""
import concurrent.futures
import importlib
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

p=importlib.import_module("provider-ssh");slot=importlib.import_module("provider-slot-test")
fleet=importlib.import_module("fleet-field");ga=fleet.ga;actors=fleet.actors
d=p.d;out=p.out;run=ga.run
place=out/"provider-ssh/serving-trial";write=p.save;read=ga.read
names=("sv-elf-gpu1","sv-elf-cpu3","sv-elf-cpu")
ranks={"sv-elf-gpu1":["700","701"],"sv-elf-cpu3":["300","301"],"sv-elf-cpu":["100","101"]}
def live(node,pair):
    probe="""
import json,os
from pathlib import Path
b=Path("/content/sv_rl");r=b/"runs/collector";pid=int((b/"collector.pid").read_text())
proc=Path("/proc")/str(pid);args=[os.fsdecode(x) for x in (proc/"cmdline").read_bytes().split(bytes(1)) if x]
assert any(x.endswith("/remote_actors.py") for x in args)
st=json.loads((r/"collector.json").read_text());f=(r/"resource.jsonl").open("rb")
f.seek(max(0,(r/"resource.jsonl").stat().st_size-16000));f.readline();rows=[json.loads(q) for q in f if q.endswith(b"\\n")];f.close()
print(json.dumps(dict(pid=pid,boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
 source_status={k:st.get(k) for k in ("version","weights_t","weight_transfer_s","weight_wire_bytes","weight_codec","weight_delta","sent","sent_mb","alive","restarts","connected","time")},
 resource={k:rows[-1].get(k) for k in ("cpu_util","gpu_util","time")} if rows else {})))
"""
    return json.loads(p.call('''
import shlex
ready=json.loads((w/"ready.json").read_text());pid=ready["ssh_pid"];pr=Path("/proc")/str(pid)
args=[os.fsdecode(q) for q in (pr/"cmdline").read_bytes().split(bytes(1)) if q]
control=next(q.split("=",1)[1] for q in args if q.startswith("ControlPath="))
assert Path(control).is_relative_to("/dev/shm") and Path(control).is_socket()
child=subprocess.run(["ssh","-F","/dev/null","-S",control,"-o","ProxyCommand=false","-o","BatchMode=yes","root@127.0.0.1",shlex.join(["python3","-I","-c",probe])],
 capture_output=True,timeout=12)
if child.returncode:raise RuntimeError("Bounded trial inspection lost the authorized control stream")
report=json.loads(child.stdout)
events=[v for line in (w/"channel.log").read_text().splitlines() if line.startswith("{") for v in [json.loads(line)] if v.get("serving")]
acks=[x for x in events if x["event"]=="collector_ack"]
frames={(x["version"],x["sha256"]):x["codec"] for x in events if x["event"]=="weight_frame"}
for a in acks:a["codec"]=frames.get((a["version"],a["sha256"]))
report.update(ssh=ready,latest_ack=acks[-1] if acks else None,acknowledged_count=len(acks),
 delegated_roles=sorted({(x["role"],x["source_port"]) for x in events if x["event"]=="authenticated_role"}),
 counters=json.loads((w/"counters.json").read_text()) if (w/"counters.json").is_file() else {})
print(json.dumps(report))
''',node=node,pair=pair,probe=probe))
def tick(active):
    def sample(item):
        node,ctx=item;v=live(node,ctx["pair"])
        assert v["pid"]==ctx["original"]["pid"] and v["boot"]==p.top[node]["boot"]
        if v["latest_ack"] and time.time()-v["latest_ack"]["at"]>100:raise RuntimeError("The serving source stopped acknowledging fresh policies on "+node)
        return node,v
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:values=dict(pool.map(sample,active.items()))
    with (place/"telemetry.jsonl").open("a") as f:f.write(json.dumps(dict(time=time.time(),nodes=values))+"\n")
    return values
def attach(node,active):
    until=time.monotonic()+150
    while True:
        original=actors.state(node)
        if original["status"].get("weight_route")=="relay" and original["status"].get("weight_codec")=="zstd":break
        if time.monotonic()>until:raise RuntimeError("The original serving path has not returned to zstd on "+node)
        time.sleep(4)
    cfg_version=ga.native(2**31)["version"]
    path,guard=slot.guard(node,"ppo-"+node+"-"+str(time.time_ns()),hold_seconds=1410)
    ctx=dict(node=node,original=original,guard=str(path),guard_config=guard,cutoff=cfg_version,pair=None)
    active[node]=ctx
    def acquire(n,ident):
        assert n==node
        ctx["pair"]=ident;write(path/"trial-pair.json",dict(pair=ident))
        slot.release(path,guard)
    rec=p.start(node,47325,1310,acquire_slot=acquire,serving_trial=True);ctx["pair"]=rec["pair"]
    until=time.monotonic()+145
    while time.monotonic()<until:
        state=live(node,ctx["pair"]);ack=state["latest_ack"]
        if state["pid"]==original["pid"] and ack and ack.get("codec")=="Z" and state["source_status"].get("weight_codec")=="zstd" and ack["version"]>=cfg_version and ["Z",47325] in state["delegated_roles"] and ["T",47329] in state["delegated_roles"] and ["C",47329] in state["delegated_roles"]:
            ctx.update(first_ack=ack,at=time.time(),state=state)
            write(place/(node+"-admitted.json"),ctx)
            print(node,"normal actor confirmed direct SHA v",ack["version"],"PID",state["pid"],flush=True);return
        time.sleep(2)
    raise RuntimeError("Normal weight acknowledgements and original trajectory/course routes did not appear on "+node)
def restore(active):
    restored={}
    def one(item):
        node,ctx=item;control=Path(ctx["guard"]);guard=ctx["guard_config"]
        try:
            if ctx["pair"]:
                try:
                    logs=p.call('''
report=[]
for line in (w/"channel.log").read_text().splitlines():
 if line.startswith("{"):
  data=json.loads(line)
  if data.get("serving") and data["event"] in ("collector_ack","weight_frame","authenticated_role"):report.append(data)
print(json.dumps(report))
''',node=node,pair=ctx["pair"])
                    write(place/(node+"-source-log.json"),json.loads(logs))
                finally:slot.stop_candidate(node,ctx["pair"])
        finally:
            (control/"resume").touch();slot.continue_sup(guard)
        end=time.monotonic()+95;st=None
        while time.monotonic()<end:
            try:
                mid=slot.master(node)
                if mid==guard["master"]:time.sleep(1);continue
                st=actors.state(node)
                assert st["pid"]==ctx["original"]["pid"]
                return node,dict(master=mid,pid=st["pid"],policy=st["status"]["version"],at=time.time(),route="restored original management service")
            except (OSError,RuntimeError,subprocess.SubprocessError):time.sleep(2)
        raise RuntimeError("Original management session repair is pending on "+node)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures={pool.submit(one,item):item[0] for item in active.items()}
        errors={}
        for task in concurrent.futures.as_completed(futures):
            try:n,q=task.result();restored[n]=q
            except Exception as err:errors[futures[task]]=str(err)[-160:]
    write(place/"restoration.json",dict(restored=restored,errors=errors))
    if errors:raise RuntimeError("Inspect restoration receipts for "+",".join(errors))
def main():
    ga.wait_for(out/"provider-ssh/one-slot-results.json")
    trials=read(out/"provider-ssh/one-slot-results.json")["trials"]
    rates={x["node"]:x["restore"]["collector"]["proof"] for x in trials}
    baseline=read(out/"fleet-weight-codec-comparison.json")
    selected=[n for n in names if rates.get(n) and rates[n]["passed"] and
        rates[n]["updates"][-1]["receive_s"]+rates[n]["updates"][-1]["decode_disk_verify_s"]<baseline["installed_policy_telemetry"][n]["median_install_s"]]
    assert selected,"No direct candidate improved physical installation time"
    place.mkdir(exist_ok=False,parents=True)
    write(place/"design.json",dict(selected=selected,per_node_rank=ranks,baseline=baseline["after"]["label"],window_s=600,warm_s=120,
        declaration="Same serving collector processes, model and course. The official Colab SSH slot directs only weight roles to the learner origin. Course and trajectory traffic still passes through the workstation relay, reached via a temporary learner-to-workstation backhaul."))
    active={};slot.backhaul("open")
    try:
        for n in selected:attach(n,active)
        cutoff={k:active[n]["first_ack"]["version"] for n in selected for k in ranks[n]}
        until=time.monotonic()+250
        while time.monotonic()<until:
            tick(active);observed=fleet.fresh_proofs(cutoff)
            if set(cutoff)<=set(observed):break
            time.sleep(10)
        else:raise RuntimeError("Live direct policies did not reach completed PPO passes")
        write(place/"optimizer-confirmation.json",observed);bound=max(q["commit"] for q in observed.values())
        label="weights-colab-provider-direct";before_label="weights-zstd-mixed-routes"
        deadline=time.monotonic()+950
        while time.monotonic()<deadline:
            tick(active)
            try:msg=ga.analyze(label,["0","1"],bound,600)
            except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
                print("Transient mainline measurement check",type(exc).__name__,flush=True);time.sleep(12);continue
            print(msg,flush=True)
            if msg.startswith("COMPLETE"):break
            time.sleep(16)
        else:raise RuntimeError("Bounded mainline measurement window was incomplete")
        raw=read(fleet.perf/"hardware"/(label+".json"));w=raw["window"]
        assert all(raw["confirmed_ppo_by_rank"].get(k,0)>0 for k in cutoff)
        after=ga.analyze_sources(label);before=ga.analyze_sources(before_label);st={n:{} for n in selected}
        for line in (place/"telemetry.jsonl").open():
            a=json.loads(line)
            for n,q in a["nodes"].items():
                s=q["source_status"]
                if w["first_time"]<=s["weights_t"]<=w["last_time"]:st[n][s["version"]]=dict(s,observed_cpu=q["resource"].get("cpu_util"),ack=q["latest_ack"])
        for n,v in st.items():assert len(v)>=4
        write(place/"comparison.json",dict(before=before,after=after,selected=selected,source_installs=st,rank_proofs=observed,
           trial_port=47321,weight_origin=47325,original_course_trajectory_backhaul=47329,model_and_optimizer_pid=ga.native(2**31)["pid"]))
    finally:
        try:restore(active)
        finally:
            slot.backhaul("close");marker=d/"provider-backhaul.json"
            if marker.is_file():
                saved=read(marker);saved["closed"]=True;write(marker,saved)
    print("Verified direct serving trial and restored original management sessions",flush=True)
if __name__=="__main__":main()
