"""Join collector-side install timestamps to learner publication times on the measured intervals."""
import bisect,importlib,json,statistics,sys,time
m=importlib.import_module("tpu-control")
def measure(mode):
 q=m.read(m.report/("two-core-"+mode+".json"))
 window=m.read(m.report.parent/"hardware"/(q["label"]+".json"))["window"]
 start,end=window["first_time"],window["last_time"];lo,hi=q["versions"]
 pids={r.get("ppid") for r in [m.read(m.w/"adaptive-first-ppo.json")]}
 result=measure_interval(mode,start,end,lo,hi,pids)
 m.record("device-weight-audit-"+mode,result);print(mode,result["observed"],result["medians"],flush=True)

def measure_interval(mode,start,end,lo,hi,pids,probe=None):
 rows=(probe or m.call)('''
rows=[]
for line in (w/"field-telemetry.jsonl").read_text().splitlines():
 try:r=json.loads(line)
 except ValueError:continue
 if r["boot"]==expected_boot and r.get("weights_t") is not None and start<=r["weights_t"]<=end and r["time"]<=end+90:
  rows.append({k:r.get(k) for k in ("pid","version","weights_t","weight_transfer_s","weight_wire_bytes")})
print(json.dumps(rows))
''',start=start,end=end)
 official={}
 with (m.root/"python/runs/forestcraft_colab/log.jsonl").open() as f:
  for l in f:
   if l.endswith("\n"):
    a=json.loads(l)
    if lo-120<=a["version"]<=hi+2:official[a["version"]]=a["time"]
 vs=sorted(official);times=[official[n] for n in vs]
 installs={}
 for r in rows:
  v=r["version"];t=r["weights_t"];duration=r["weight_transfer_s"]
  if r["pid"] not in pids or not duration or not v:continue
  installs[v]=dict(version=v,install_lag=vs[bisect.bisect_right(times,t)-1]-v,
    lag_at_body_start=vs[bisect.bisect_right(times,t-duration)-1]-v,body_s=duration,wire_mb=r["weight_wire_bytes"]/1e6)
 assert installs
 stats={k:statistics.median([z[k] for z in installs.values()]) for k in ("body_s","install_lag","lag_at_body_start","wire_mb")}
 return dict(mode=mode,versions=[lo,hi],first_time=start,last_time=end,observed=len(installs),medians=stats,installs=list(installs.values()),at=time.time())
if __name__=="__main__":
 for mode in sys.argv[1:]:measure(mode)
