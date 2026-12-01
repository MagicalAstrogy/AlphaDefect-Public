"""Sample the owned TPU's runtime counters and native collector CPU/memory without creating another PJRT client."""
import json,os,statistics,time
from pathlib import Path
import grpc,psutil
from tpu_info.metrics import MetricName
from tpu_info.proto import tpu_metric_service_pb2 as metrics
from tpu_info.proto import tpu_metric_service_pb2_grpc as api
w=Path("/content/sv_rl/tpu-v6e1");b=w.parent;run=b/"runs/collector"
host=json.loads((w/"host.json").read_text())
assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==host["boot"]
channel=grpc.secure_channel("localhost:8431",grpc.local_channel_credentials());client=api.RuntimeMetricServiceStub(channel)
def counter(key):
 response=client.GetRuntimeMetric(metrics.MetricRequest(metric_name=key.value),timeout=.7,wait_for_ready=False)
 data=response.metric.metrics
 if len(data)!=1:return None
 return data[0].gauge.as_double if key==MetricName.DUTY_CYCLE_PCT else data[0].gauge.as_int
def sample():
 rec=json.loads((w/"collector-start.json").read_text());parent=psutil.Process(rec["pid"])
 assert os.getsid(parent.pid)==parent.pid and any(arg.endswith("/remote_actors.py") for arg in parent.cmdline())
 natives=[];actors=[]
 for ch in parent.children(recursive=True):
  try:
   if ch.name()=="dotnet":natives.append(ch)
   elif any("spawn_main" in a for a in ch.cmdline()):actors.append(ch)
  except (psutil.NoSuchProcess,psutil.AccessDenied):pass
 stat=json.loads((run/"collector.json").read_text()) if (run/"collector.json").is_file() else {}
 data=dict(time=time.time(),pid=parent.pid,boot=host["boot"],cpu=psutil.cpu_percent(),available_gib=psutil.virtual_memory().available/2**30,envs=len(natives),
           version=stat.get("version"),sent=stat.get("sent",0),restarts=stat.get("restarts",0),weight_transfer_s=stat.get("weight_transfer_s"),weights_t=stat.get("weights_t"),weight_wire_bytes=stat.get("weight_wire_bytes"),
           actors=[dict(pid=p.pid,utime=p.cpu_times().user,stime=p.cpu_times().system) for p in actors if p.is_running()])
 try:
  data.update(tpu_duty_percent=counter(MetricName.DUTY_CYCLE_PCT),tpu_used_bytes=counter(MetricName.MEMORY_USAGE),tpu_total_bytes=counter(MetricName.TOTAL_MEMORY))
 except grpc.RpcError as e:data["metric_status"]=e.code().name
 return data
if __name__=="__main__":
 psutil.cpu_percent()
 with (w/"field-telemetry.jsonl").open("a",buffering=1) as out:
  while True:
   try:out.write(json.dumps(sample())+"\n")
   except (OSError,psutil.Error,ValueError,AssertionError):pass
   time.sleep(5)
