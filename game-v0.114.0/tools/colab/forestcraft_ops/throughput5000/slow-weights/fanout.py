"""Measure campaign-owned SSH traffic, the real relay and host uplink without touching their sockets."""
import argparse,collections,json,os,re,statistics,subprocess,time
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

d=Path(__file__).resolve().parent;c=d.parents[1]
out=PROJECT_ROOT / "python/runs/forestcraft_colab/performance_5000/weight-slow-clients"
parser=argparse.ArgumentParser();parser.add_argument("label");parser.add_argument("--seconds",type=int,default=60);a=parser.parse_args()
names=["forestcraft-colab-tunnels","forestcraft-colab-tunnels-cpu3","forestcraft-colab-tunnels-gpu1","forestcraft-colab-tunnels-gpu2","forestcraft-gce-tunnel","forestcraft-aws-tunnel","forestcraft-weight-relay-pinned","forestcraft-weight-forward"]
def group(name):
    path=subprocess.check_output(["systemctl","--user","show",name,"-p","ControlGroup","--value"],text=True).strip()
    return Path("/sys/fs/cgroup")/path.lstrip("/") if path else None
groups={name:path for name in names if (path:=group(name)) is not None and (path/"cgroup.procs").is_file()}
def snapshot():
    owners={int(pid):name for name,p in groups.items() for q in p.rglob("cgroup.procs") for pid in q.read_text().splitlines()}
    # Keep only inode counters from this campaign's own established connections.
    text=subprocess.check_output(["ss","-Htinpe","state","established"],text=True)
    sockets={}
    for line in text.splitlines():
        if line[:1].isspace():
            if current:
                v={}
                for key in ("bytes_sent","bytes_acked","bytes_received","bytes_retrans","busy","rwnd_limited","sndbuf_limited"):
                    m=re.search(r"(?<![\w])"+key+r":(\d+)",line)
                    if m:v[key]=int(m[1])
                m=re.search(r"\brtt:([\d.]+)",line)
                if m:v["rtt_ms"]=float(m[1])
                sockets[current]["counters"]=v
        else:
            current=None
            ids=re.findall(r"pid=(\d+)",line);match=next((int(i) for i in ids if int(i) in owners),None)
            if match is None:continue
            key=re.search(r"\bino:(\d+)",line)
            if not key:continue
            current=key[1]
            sockets[current]=dict(unit=owners[match],loopback=("127.0.0.1:" in line or "[::1]:" in line))
    link=next(q.split()[4] for q in subprocess.check_output(["ip","-o","route","show","default"],text=True).splitlines())
    nic=Path("/sys/class/net")/link/"statistics";relay=groups["forestcraft-weight-relay-pinned"]
    return dict(at=time.time(),link=link,tx=int((nic/"tx_bytes").read_text()),rx=int((nic/"rx_bytes").read_text()),sockets=sockets,
                memory={a:int(b) for l in (relay/"memory.events").read_text().splitlines() for a,b in [l.split()]},
                psi={name:float((relay/(name+".pressure")).read_text().splitlines()[1].split()[-1].split("=")[1]) for name in ("cpu","io","memory")})
left=snapshot();time.sleep(a.seconds);right=snapshot();elapsed=right["at"]-left["at"]
bucket=collections.defaultdict(lambda:collections.Counter());rtt=collections.defaultdict(list)
for k,q in right["sockets"].items():
    if k not in left["sockets"] or "counters" not in q:continue
    prior=left["sockets"][k].get("counters",{});label=q["unit"]+(" loopback" if q["loopback"] else " external")
    bucket[label]["connections"]+=1
    for key in ("bytes_sent","bytes_received","bytes_retrans","rwnd_limited","sndbuf_limited","busy"):
        bucket[label][key]+=max(0,q["counters"].get(key,0)-prior.get(key,0))
    if "rtt_ms" in q["counters"]:rtt[label].append(q["counters"]["rtt_ms"])
totals={label:dict(data,tx_Mbit_s=round(8*data["bytes_sent"]/elapsed/1e6,2),rx_Mbit_s=round(8*data["bytes_received"]/elapsed/1e6,2),
                   median_rtt_ms=statistics.median(rtt[label]) if rtt[label] else None) for label,data in bucket.items()}
result=dict(seconds=elapsed,from_time=left["at"],to_time=right["at"],nic=left["link"],host_tx_Mbit_s=(right["tx"]-left["tx"])*8/elapsed/1e6,
            host_rx_Mbit_s=(right["rx"]-left["rx"])*8/elapsed/1e6,campaign_connections=totals,
            relay_full_psi_fraction={k:(v-left["psi"][k])/1e6/elapsed for k,v in right["psi"].items()},
            relay_memory_event_deltas={k:v-left["memory"].get(k,0) for k,v in right["memory"].items()})
target=out/("fanout-"+a.label+".json");target.write_text(json.dumps(result,indent=2)+"\n")
print(result["host_tx_Mbit_s"],result["host_rx_Mbit_s"],{x:v["tx_Mbit_s"] for x,v in totals.items()},result["relay_full_psi_fraction"])
