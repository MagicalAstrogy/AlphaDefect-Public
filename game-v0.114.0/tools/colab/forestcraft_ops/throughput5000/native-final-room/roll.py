"""Continue one learner across the verified final-room fix, including every owned Linux sampler."""
import concurrent.futures
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

d=Path(__file__).resolve().parent;t=d.parent;c=t.parent
sys.path[:0]=[str(c/"ritsu-06161"),str(t/"native-profile"),str(t/"hardware")]
os.environ["FORESTCRAFT_ENGINE_RELEASE"]="final-room"
from stage import root,save
from window import analyze,native,read
run=root/"python/runs/forestcraft_colab";p=run/"performance_5000";out=p/"native-final-room";t4=p/"collector-t4"
def retained():
    keep=t4/"retention-decision.json"
    if keep.is_file():return read(keep)["decision"]=="retain"
    release=t4/"candidate-release.json"
    if release.is_file() and read(release).get("confirmed_absent"):return False
    return None
def retry(fn,*args):
    for n in range(3):
        try:return fn(*args)
        except (OSError,subprocess.SubprocessError,RuntimeError) as exc:
            if n==2:raise
            print("Retrying",fn.__name__,args[0] if args else "",type(exc).__name__,flush=True);time.sleep(10)
def receipt(window):
    v=window["window"]
    return dict(first=v["start_version"],last=v["end_version"],seconds=v["elapsed_s"],steps=v["steps"],committed_sps=v["steps"]/v["elapsed_s"],
                wait=v["collect_wall_share"],ppo=v["ppo_wall_share"],stale=v["stale_received_fraction"],gpu=v.get("mean_gpu"),
                peak_gib=v.get("gpu_peak_gib"),ranks=window["confirmed_ppo_by_rank"])
def aws_network(window):
    a,b=window["window"]["first_time"],window["window"]["last_time"]
    values=[q for line in (run/"collectors/aws-singapore/history.jsonl").open() if line.endswith("\n") for q in [json.loads(line)]
            if a<=q["observed_at"]<=b and q["live"] and q["status"].get("sent_mb") is not None]
    assert len(values)>2 and len({q["pid"] for q in values})==1
    first,last=values[0],values[-1];seconds=last["observed_at"]-first["observed_at"]
    app=(last["status"]["sent_mb"]-first["status"]["sent_mb"])*2**20
    wire=last["tx_bytes"]-first["tx_bytes"]
    return dict(pid=last["pid"],level=last["status"].get("trajectory_compression_level",1),seconds=seconds,
                application_GB_per_hour=app/seconds*3600/1e9,nic_tx_GB_per_hour=wire/seconds*3600/1e9,application_bytes=app,nic_tx=wire,
                transmitted_frames=last["status"]["sent"]-first["status"]["sent"],mean_cpu=window["window"]["collectors"]["aws-singapore"]["cpu"])
def main():
    while not (out/"listener-decision.json").is_file() or retained() is None:
        if "Traceback" in (d/"build.log").read_text():raise RuntimeError("Inspect the verified image build")
        time.sleep(15)
    include=retained()
    before_label="t4-added" if include else "t4-before"
    before_window=read(p/"hardware"/(before_label+".json"))
    manifest=read(out/"manifest.json");stage_name="native-"+manifest["bundle"][:12]
    alias=t/stage_name
    if not alias.exists():alias.symlink_to((d/"release").resolve(),target_is_directory=True)
    assert alias.resolve()==(d/"release").resolve()
    previous="native-"+manifest["previous_primary"][:12]
    template=(c/"recover-primary"/("profile-"+previous+".json")).read_text()
    profile=c/"recover-primary"/("profile-"+stage_name+".json")
    expected=template.replace(previous,stage_name)
    if not profile.exists():profile.write_text(expected)
    assert profile.read_text()==expected
    inspections=importlib.import_module("fleet-inspect");nodes=["sv-elf-cpu3","gce","aws","sv-elf-cpu","sv-elf-gpu1"]
    if include:nodes.append("sv-elf-gpu2")
    before=d/"fleet-before.json"
    if not before.is_file():
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            roles=list(executor.map(lambda node:retry(inspections.inspect,node),["sv-elf",*nodes]))
        prior_hash=read(p/"native-identity/manifest.json")["files"]["game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"]
        assert all(all(h["mapped"] and h["sha256"]==prior_hash for h in item["paths"]) for item in roles)
        save(before,roles)
    roles=read(before);ranks={"0","1","800","801"}
    for item in roles:
        if item["ranks"]:
            low,n,_,_=item["ranks"];ranks.update(str(i) for i in range(int(low),int(low)+int(n)))
    assert ranks.issubset(before_window["confirmed_ppo_by_rank"].keys())
    save(out/"topology.json",dict(nodes=nodes,ranks=sorted(ranks,key=int),comparison=before_label,expected_primary=next(v["pid"] for v in roles if v["node"]=="sv-elf")))
    stager=importlib.import_module("stage-fleet");roller=importlib.import_module("roll-collectors")
    overlay=stager.overlay()
    def stage_if_needed(node):
        if not (out/"staged"/(node+".json")).is_file():
            retry(stager.stage,node,overlay)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(stage_if_needed,["sv-elf",*nodes]))
    print("Verified image staged",stage_name,nodes,flush=True)
    for node in nodes:
        retry(roller.roll,node,"apply")
    # Guard the sole canonical process and restore model, optimizer and EMA at an actual commit.
    subenv=dict(os.environ,FORESTCRAFT_ENGINE_RELEASE="final-room")
    for script,log,check in (("identity-primary.py","primary.log","primary-ppo.json"),("verify-identity-recovery.py","cold-recovery.log","cold-recovery.json")):
        if (out/check).is_file():continue
        with (d/log).open("ab") as file:
            subprocess.run([sys.executable,"-u",str(t/"cpu-profile"/script)],env=subenv,stdout=file,stderr=subprocess.STDOUT,check=True)
    bound=read(out/"primary-ppo.json")["commit"]["version"];name="final-room-fleet"
    # Each source is separately proven by the primary audit. Qualify a continuous training window after the handoff.
    while True:
        result=retry(analyze,name,["0","1","600","601"],bound,600)
        if result.startswith("COMPLETE"):break
        time.sleep(24)
    after_window=read(p/"hardware"/(name+".json"))
    required=set(read(out/"primary-ppo.json")["required_serving_ranks"])
    assert required.issubset(after_window["confirmed_ppo_by_rank"]) and ranks-required<={"800","801"}
    save(out/"throughput-comparison.json",dict(before=receipt(before_window),after=receipt(after_window),before_label=before_label,after_label=name,
        aws_network_before=aws_network(before_window),aws_network_after=aws_network(after_window),
        pending_external_ranks=sorted(ranks-set(after_window["confirmed_ppo_by_rank"])),partially_skipped_versions=after_window["unconfirmed_partial_updates"],
        fully_verified_steps=sum(after_window["confirmed_ppo_by_rank"].values()),
        note="Native room completion and the AWS sender compression setting changed. The measured whole-fleet difference includes both rollouts and normal gameplay and evaluation variation."))
    print("Validated final-room mainline and cold recovery",receipt(after_window)["committed_sps"],flush=True)
if __name__=="__main__":
    try:main()
    except Exception as exc:
        save(d/"roll-failed.json",dict(time=time.time(),type=type(exc).__name__,error=str(exc)[-550:]))
        raise
