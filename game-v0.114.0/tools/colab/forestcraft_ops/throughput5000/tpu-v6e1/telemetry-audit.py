"""Summarize real runtime and host utilization for the same wall interval as the optimizer audit."""
import importlib,statistics,time
m=importlib.import_module("tpu-control")
def capture(tag,label,pid):
 window=m.read(m.report.parent/"hardware"/(label+".json"))["window"];start=window["first_time"];end=window["last_time"]
 rows=m.call('''
f=w/"field-telemetry.jsonl";vals=[]
for ln in f.read_text().splitlines():
 try:r=json.loads(ln)
 except ValueError:continue
 if r["pid"]==pid and start<=r["time"]<=end:vals.append(r)
print(json.dumps(vals))
''',pid=pid,start=start,end=end)
 assert len(rows)>50 and all(r["boot"]==m.read(m.w/"host.json")["boot"] for r in rows)
 def vals(k):return [r[k] for r in rows if r.get(k) is not None]
 duty=vals("tpu_duty_percent")
 result=dict(pid=pid,start=start,end=end,samples=len(rows),coverage_s=rows[-1]["time"]-rows[0]["time"],host_cpu_percent=statistics.mean(vals("cpu")),
   mean_duty_percent=statistics.mean(duty) if duty else None,hardware_samples=len(duty),min_host_available_gib=min(vals("available_gib")),
   peak_tpu_hbm_gib=max(vals("tpu_used_bytes"))/2**30 if vals("tpu_used_bytes") else None,native_counts=sorted(set(vals("envs"))),
   reboots=sorted(set(vals("boot"))),restarts=sorted(set(vals("restarts"))),time=time.time())
 m.record(tag+"-host-metrics",result);return result
