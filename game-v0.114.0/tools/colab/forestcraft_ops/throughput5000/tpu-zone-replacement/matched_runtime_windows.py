"""Summarize the last full warm pre-transfer H window and the corresponding same-zone windows."""
import os
from pathlib import Path
import json
import statistics
import sys
import time

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

here=Path(__file__).resolve().parent
t=here.parent
c=t.parent
h=t/"alberta-additional-hooks"
run=PROJECT_ROOT / "python/runs/forestcraft_colab"
out=run/"performance_5000"/here.name

def read(p):return json.loads(p.read_bytes())
def save(name,doc):
    for path in (here,out):
        f=path/(name+".json");tmp=f.with_suffix(".next");tmp.write_text(json.dumps(doc,indent=2)+"\n");tmp.replace(f)

def paths(source_boot,peer):
    dirs=[]
    for f in t.glob("direct-pair-*/authorization.json"):
        a=read(f)
        if (a["source_boot"],a["collector_boot"])==(source_boot,peer):dirs.append(f.parent)
    assert len(dirs)==1
    return dirs[0]

def observe(windows,directory,learner,donor):
    rates=[];telemetry={}
    for z in windows:
        assert z["seconds"]>=600 and len(z["ranks"])==14 and not z["skipped"]
        assert all(v["pid"]==learner["pid"] and v["release"]==learner["release"] for v in z["learners"])
        rates.append({k:z[k] for k in ("range","start","end","seconds","used","valid_sps","valid_tpu_sps","contributions","hardware")})
    for l in (directory/"health.jsonl").open():
        if not l.endswith("\n"):continue
        s=json.loads(l).get("device",{});point=s.get("measured",{})
        if s.get("pid")!=donor["ppid"] or point.get("pid")!=donor["ppid"] or point.get("boot")!=donor["boot"]:continue
        stamp=point.get("weights_t")
        if not stamp or point.get("weight_transfer_s") is None:continue
        if any(z["start"]<=stamp<=z["end"] for z in windows):
            telemetry[stamp]=[point["weight_transfer_s"],point.get("weight_wire_bytes"),point.get("version")]
    ordered=sorted(telemetry)
    quant=lambda vals: statistics.median(vals) if vals else None
    grant=read(directory/"authorization.json")
    before=windows[0]["start"];end=windows[-1]["end"]
    destination=here/("weight-acks-"+learner["boot"][:8]+"-"+str(windows[0]["range"][0])+".json")
    if destination.is_file():
        acknowledged=read(destination)
    else:
        sys.path.insert(0,str(c/"ritsu-06161"))
        from stage import remote
        script="""
from pathlib import Path
import json,re,statistics,sys
p=json.load(sys.stdin)
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==p['boot']
assert re.fullmatch(r'[A-Za-z0-9_-]+',p['peer'])
base=Path('/content/sv_rl/throughput5000/tpu-official-ssh')/p['peer']
installs={};sizes={}
for f in base.glob('one-*/channel.log'):
 for l in f.open(errors='replace'):
  if not l.startswith('{') or not l.endswith('\\n'):continue
  try:v=json.loads(l)
  except ValueError:continue
  if not p['start']-60<=v.get('at',0)<=p['end'] or not v.get('serving'):continue
  if v.get('event') not in ('weight_frame','collector_ack'):continue
  key=(f.parent.name,v['version'],v['sha256'])
  if v['event']=='weight_frame':sizes[key]=v['wire_bytes']
  elif p['start']<v['at']:installs[key]=v['at']
assert installs and all(k in sizes for k in installs)
stamps=sorted(installs.values())
print(json.dumps(dict(boot=p['boot'],start=p['start'],end=p['end'],unique_authenticated_installs=len(stamps),
 median_install_interval_s=statistics.median(b-a for a,b in zip(stamps,stamps[1:])) if len(stamps)>1 else None,
 acknowledged_wire_bytes=sum(sizes[k] for k in installs),first=min(k[1] for k in installs),last=max(k[1] for k in installs))))
"""
        params=dict(start=before,end=end,peer=grant["collector"],boot=learner["boot"])
        acknowledged=json.loads(remote(grant["source"],script,json.dumps(params).encode(),timeout=35,nice=True))
        save(destination.stem,acknowledged)
    assert (acknowledged["start"],acknowledged["end"])==(before,end)
    return dict(learner=learner["pid"],source_boot=learner["boot"],donor=donor["ppid"],donor_boot=donor["boot"],recycle_mib=donor["shape"]["engine_recycle_mib"],
                native=learner["native"],elapsed=sum(z["seconds"] for z in windows),actual_updates=[z["range"] for z in windows],windows=rates,
                sampled_transfers=len(ordered),median_sampled_body_s=quant([telemetry[s][0] for s in ordered]),
                median_sampled_weight_mib=quant([telemetry[s][1]/2**20 for s in ordered if telemetry[s][1]]),
                acknowledgements=acknowledged,at=time.time())

def main():
    donor=read(h/"tpu-admission.json");old=read(h/"g4-started.json");cut=read(here/"source-gate.json")["at"]
    prev=[read(f) for f in h.glob("field-window-*.json")]
    prev=[z for z in prev if old["at"]+600<=z["start"]<z["end"]<=cut]
    last=max(prev,key=lambda z:z["end"])
    saved=here/"same-runtime-before-migration.json"
    if saved.is_file():
        before=read(saved)
        assert (before["source_boot"],before["learner"],before["donor"],before["actual_updates"])==(old["boot"],old["pid"],donor["ppid"],[last["range"]])
    else:
        before=observe([last],paths(old["boot"],donor["boot"]),old,donor)
        save("same-runtime-before-migration",before)
    if not (here/"same-zone-direct-measured.json").is_file():return
    new=read(here/"g4-started.json")
    assert old["release"]==new["release"] and old["native"]==new["native"]
    route=paths(new["boot"],donor["boot"]);direct=read(route/"serving.json")
    commit=read(here/"pair-accepted.json")["commit"]
    assert direct["first_ppo"]["version"]==commit
    # The ordinary capacity monitor stops after three passing windows, including a
    # three-minute warmup. This comparison starts ten minutes into this assignment.
    sys.path.insert(0,str(t/"checkpoint-io"))
    import field
    stamps={r["version"]:r["time"] for r in field.training_rows(commit)}
    warm=[v for v,ts in stamps.items() if ts>=new["at"]+600]
    if not warm:return
    cut=min(warm)
    windows=[]
    for i in range(3):
        ends=[v for v,ts in stamps.items() if ts>=stamps[cut]+600]
        if not ends:return
        end=min(ends)
        windows.append(field.measure(f"matched-field-window-{i+1}",cut+1,end,here,save))
        cut=end
    assert all(a["range"][1]+1==b["range"][0] for a,b in zip(windows,windows[1:]))
    after=observe(windows,route,new,donor)
    save("same-runtime-after-migration",after)

if __name__=="__main__":
    if sys.argv[1:]==["watch"]:
        while not (here/"same-runtime-after-migration.json").is_file():
            main()
            if (here/"same-runtime-after-migration.json").is_file() or read(run/"archetypes_state.json")["mastered"]:break
            time.sleep(45)
    else:main()

