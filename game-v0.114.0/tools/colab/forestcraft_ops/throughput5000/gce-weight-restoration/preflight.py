"""Verify the existing GCE weight receiver and its pinned SSH host from this Forestcraft G4."""
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time

here=Path(__file__).resolve().parent
t=here.parent
sys.path.insert(0,str(t/"tpu-v6e1"))
m=importlib.import_module("tpu-control")
x=importlib.import_module("gce-own-weights")
gce=x.gce
root=t.parent
run=m.root/"python/runs/forestcraft_colab"
prior=m.read(t/"saved-property-registration/gce-admission.json")
owner=m.read(root/"campaign-ownership.json")
learner=m.current_learner()
assert m.leader==owner["learner_session"] and owner["colab"][m.leader]["boot"]==learner["boot"]
assert owner["gce"]["zone"]=="europe-west4-a" and gce.stage["boot"]==prior["boot"]
physical=gce.node(gce.inspect_code+"""
args=process()
q=json.loads((Path(args["run_dir"])/"collector.json").read_bytes())
line=(Path("/etc/ssh/ssh_host_ed25519_key.pub").read_text().strip().split())
from pathlib import Path
endpoint=Path('/content/sv_rl/throughput5000/direct-weights-gce/gce-endpoint.py')
print(json.dumps(dict(boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),pid=args['pid'],config=args['config_sha'],
  native=hashlib.sha256(Path(args['dll']).read_bytes()).hexdigest(),host_key=line[:2],endpoint_sha=hashlib.sha256(endpoint.read_bytes()).hexdigest(),
  weights_port=args['args'][args['args'].index('--weight-port')+1] if '--weight-port' in args['args'] else None,
  ranks=[args['args'][args['args'].index('--rank0')+1],args['args'][args['args'].index('--actors')+1]],
  route={k:q.get(k) for k in ('version','weight_route','weight_port','weight_transfer_s','sent','restarts','time')})))
""")
assert (physical["pid"],physical["boot"],physical["native"],physical["config"])==(prior["pid"],prior["boot"],prior["native"],prior["config"])
assert physical["ranks"]==["500","3"] and physical["weights_port"]=="47324"
assert physical["endpoint_sha"]==m.sha(t/"weight-distribution/gce-endpoint.py")
# Only retrieve the configured receiver's public host key. No collector account identity is offered.
host_key=physical.pop("host_key")
assert len(host_key)==2 and host_key[0]=="ssh-ed25519"
expected=hashlib.sha256(" ".join(host_key).encode()).hexdigest()
body="""
import hashlib,json,subprocess,time
from pathlib import Path
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot
assert int(Path('/content/sv_rl/forestcraft-job.pid').read_text())==pid
a=time.monotonic()
p=subprocess.run(['ssh-keyscan','-4','-T','8','-t','ed25519',host],capture_output=True,timeout=12)
matches=[' '.join(l.split()[1:]) for l in p.stdout.decode().splitlines() if len(l.split())==3]
digest={hashlib.sha256(k.encode()).hexdigest() for k in matches}
print(json.dumps(dict(matched=digest=={expected},keys=len(matches),seconds=time.monotonic()-a,boot=boot,pid=pid,time=time.time())))
"""
prefix="\n".join(k+"="+repr(v) for k,v in dict(boot=learner["boot"],pid=learner["pid"],host=x.host,expected=expected).items())
answer=json.loads(m.remote(m.leader,prefix+"\n"+body,timeout=30))
assert answer["matched"] and answer["keys"]==1
z=dict(learner=answer,collector=physical,verified_host_key_sha256=expected,data_channel_started=False)
for dest in (here/"preflight.json",run/"performance_5000/gce-weight-restoration/preflight.json"):m.save(dest,z)
print(physical['ranks'],physical['pid'],physical['weights_port'],physical['route'],answer)
