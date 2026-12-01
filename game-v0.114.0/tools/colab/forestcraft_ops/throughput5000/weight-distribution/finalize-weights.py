"""Verify post-trial role recovery and the measured choice of weight distribution."""
import concurrent.futures
import importlib
import json
import time
from pathlib import Path
p=importlib.import_module("provider-ssh");fleet=importlib.import_module("fleet-field");ga=fleet.ga;actors=fleet.actors
out=p.out;read=ga.read;save=p.save
def credential_scope():
    body="""
import json,os,socket
from pathlib import Path
w=Path('/content/sv_rl/throughput5000/colab-weight-ssh')
reports=[];active=[];sensitive=[]
for name in names:
 for child in (w/name).iterdir():
  if not (child/'process.json').is_file():continue
  s=json.loads((child/'process.json').read_text());proc=Path('/proc')/str(s['pid'])/'cmdline'
  if proc.is_file() and os.fsencode(child/'colab-ssh-channel.py') in proc.read_bytes().split(bytes(1)):active.append(name)
  for f in child.iterdir():
   if f.is_file() and f.suffix in ('.json','.log') and b'colab-runtime-proxy-token=' in f.read_bytes():sensitive.append([name,f.name])
  reports.append(dict(node=name,pid=s['pid'],boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()))
holders=list(Path('/dev/shm').glob('forestcraft-ssh-*/identity'))
with socket.socket() as ss:
 ss.settimeout(1);opened=ss.connect_ex(('127.0.0.1',47329))==0
print(json.dumps(dict(recorded_trials=len(reports),still_running=active,receipt_or_log_contains_token_url=sensitive,
 ephemeral_identity_files=len(holders),temporary_backhaul_listening=opened)))
"""
    return json.loads(p.remote("sv-elf","names="+repr(p.allowed)+"\n"+body))
def main():
    while not (out/"single-source.json").is_file():time.sleep(5)
    restoration=read(out/"provider-ssh/serving-trial/restoration.json")
    assert not restoration["errors"] and set(restoration["restored"])=={"sv-elf-gpu1","sv-elf-cpu"}
    transport=credential_scope()
    assert not transport["still_running"] and not transport["receipt_or_log_contains_token_url"] and not transport["temporary_backhaul_listening"] and transport["ephemeral_identity_files"]==0
    base=ga.native(2**31)["version"];sources={};cuts={}
    for node,ids in {"sv-elf-gpu1":["700","701"],"sv-elf-cpu":["100","101"],"sv-elf-cpu3":["300","301"],"aws":["600","601"],"gce":["500","501","502"]}.items():
        deadline=time.monotonic()+175
        while time.monotonic()<deadline:
            try:
                q=actors.state(node);st=q["status"];route="direct" if node=="gce" else "relay"
                if st["version"]>=base and st.get("weight_codec")=="zstd" and st.get("weight_route")==route:break
            except (OSError,ValueError,RuntimeError):pass
            time.sleep(5)
        else:raise RuntimeError("Current post-trial source acknowledgement pending on "+node)
        assert node not in restoration["restored"] or q["pid"]==restoration["restored"][node]["pid"]
        sources[node]=dict(pid=q["pid"],policy=st["version"],route=route,codec=st["weight_codec"])
        cuts.update({k:st["version"] for k in ids})
    end=time.monotonic()+480
    while time.monotonic()<end:
        verified=fleet.fresh_proofs(cuts)
        if set(verified)==set(cuts):break
        time.sleep(12)
    else:raise RuntimeError("Waiting for all original source ranks in optimizer updates")
    a=read(out/"fleet-weight-codec-comparison.json");b=read(out/"provider-ssh/serving-trial/comparison.json")
    result=dict(at=time.time(),compression="independent one-frame shuffled XOR zstd",physical_routes=sources,optimizer=verified,credential_scope=transport,
        initial=read(out/"gce-field-zlib-comparison.json")["before"]["committed_sps"],direct_gce_legacy=a["before"]["committed_sps"],
        retained_compressed=a["after"]["committed_sps"],two_colab_direct_trial=b["after"]["committed_sps"],
        trial_stale=b["after"]["whole_stale_fraction"],retained_stale=a["after"]["whole_stale_fraction"],
        decision="Retain the independent lossless codec and the GCE direct connection. The two faster Colab direct downloads did not improve aggregate committed throughput in their bounded trial; the original Colab management routes were restored.",
        external_windows="monitored through the learner",aws_direct_tcp="dedicated account session renewal required for the source-specific SSH rule")
    save(out/"field-complete.json",result);print(result["retained_compressed"],result["two_colab_direct_trial"],sorted(verified),flush=True)
if __name__=="__main__":main()
