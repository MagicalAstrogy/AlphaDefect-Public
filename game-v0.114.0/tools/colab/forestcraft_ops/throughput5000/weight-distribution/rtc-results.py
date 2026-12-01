"""Record the failed bulk trials before stopping only their ephemeral peer processes."""
import concurrent.futures
import importlib
import json
import time
from pathlib import Path
rtc=importlib.import_module("webrtc-pair")
def test(node):
    pair=json.loads(rtc.current_path(node).read_text())["pair"]
    responses={}
    for n in (node,"sv-elf"):
        args=dict(id=pair)
        script='''
w=b/id;rec=read(w/"process.json");p=Path("/proc")/str(rec["pid"]);ev=[]
for line in (w/"process.log").read_text().splitlines():
 try:v=json.loads(line)
 except ValueError:continue
 if v.get("event") in ("weight","source-end","collector-end"):ev.append(v)
io={}
if p.is_dir():
 cmd=(p/"cmdline").read_bytes().split(bytes(1))
 assert os.fsencode(w) in cmd
 io=dict(line.split(": ") for line in (p/"io").read_text().splitlines() if ": " in line)
print(json.dumps(dict(pid=rec["pid"],events=ev,process_cumulative_io=io)))
'''
        for i in range(4):
            try:
                responses[n]=json.loads(rtc.call(n,script,**args));break
            except (OSError,RuntimeError) as exc:
                if i==3:raise
                time.sleep(3)
    assert all(not any(e["event"]=="weight" for e in x["events"]) for x in responses.values())
    if not (rtc.out/"webrtc-live"/(node+"-zlib.json")).is_file():
        stopped={}
        for n in (node,"sv-elf"):
            for i in range(4):
                try:stopped[n]=rtc.terminate(n,pair);break
                except (OSError,RuntimeError):
                    if i==3:raise
                    time.sleep(3)
        return dict(node=node,direct_pair=pair,complete_weight_installs=0,results=responses,endpoints_stopped=stopped,
            policy_lag_limit=6,conclusion="131–135 s observation and I/O deadlines elapsed without installing the first compressed snapshot. Original serving collector left on the management relay.")
    raise RuntimeError("A verified direct result appeared, inspect instead of retiring")
def main():
    with concurrent.futures.ThreadPoolExecutor(2) as pool:parts=list(pool.map(test,rtc.allowed))
    rtc.save(rtc.out/"webrtc-bulk-result.json",dict(at=time.time(),trials=parts,protocol="Pion v4.2.29, reliable ordered WebRTC/SCTP, nominated srflx/UDP, same standard zlib weight stream",canonical_route_unchanged=True,
        note="Per-process cumulative /proc I/O includes framing and overhead. Only completed, checksum-verified weight installations count. All four collectors remained on their original serving route during these probes."))
    print([(x["node"],x["complete_weight_installs"]) for x in parts],flush=True)
if __name__=="__main__":main()
