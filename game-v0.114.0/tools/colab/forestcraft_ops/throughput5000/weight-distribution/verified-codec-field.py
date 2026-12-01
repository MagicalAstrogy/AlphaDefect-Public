"""Keep the fast proven GCE direct route and use the measured independent zstd frame on every managed route."""
import importlib
import json
import subprocess
import time
from pathlib import Path

d=Path(__file__).resolve().parent
fleet=importlib.import_module("fleet-field");ga=fleet.ga;rtc=fleet.rtc
actors=fleet.actors;origin=fleet.origin
management=importlib.import_module("management-switch")
out=rtc.out;read=ga.read;save=rtc.save
roles={"gce":("direct",ga.ranks),**{n:("relay",ranks) for n,ranks in fleet.nodes.items()}}
def retry(func,*args):
    for i in range(4):
        try:return func(*args)
        except (OSError,RuntimeError,subprocess.SubprocessError) as exc:
            if i==3 or not any(term in str(exc).lower() for term in ("timed out","reset by peer","broken pipe","connection refused","connection closed")):raise
            time.sleep(3+3*i)
def main():
    ga.wait_for(out/"gce-field-zlib-comparison.json")
    assert len(read(out/"webrtc-bulk-result.json")["trials"])==4
    for n in ("sv-elf",*roles):assert (out/"staged-transport-release"/(n+".json")).is_file()
    if not (out/"zstd-origin-verified.json").is_file():retry(origin.start)
    if not (out/"management-zstd-cutover.json").is_file():retry(management.main)
    if not (out/"gce-direct-origin-47325.json").is_file():retry(origin.gce_source,47325)
    cutoffs={}
    for n,(route,ranks) in roles.items():
        dest=out/"serving-zstd"/(n+".json")
        if not dest.is_file():
            lower=ga.native(2**31)["version"];since=time.time()
            changed=retry(actors.change,n,"zstd")
            try:st=actors.ready(n,route,"zstd",lower,since,seconds=450)
            except Exception:
                retry(actors.change,n,"relay")
                raise
            status=st["status"];assert ("--weight-port" in st["args"])==(n=="gce") and status["weight_port"]==(47324 if n=="gce" else 47321)
            save(dest,dict(node=n,route=route,policy=status["version"],since=since,state=st,change=changed))
            print(n,route,"zstd from",status["version"],flush=True)
        cutoffs.update({r:read(dest)["policy"] for r in ranks})
    result=fleet.gather("mixed-zstd","weights-zstd-mixed-routes","weights-direct-zlib-gce",cutoffs,
                        destination=out/"fleet-weight-codec-comparison.json")
    print("Zstd route comparison",result["after"]["committed_sps"],result["after"]["whole_stale_fraction"],flush=True)
if __name__=="__main__":main()
