"""Resume from the untouched training boundary after verifying the explicit CUDA device on the G4."""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from package_memory import here, read, record, run, t
import roll_cut as handoff


def main():
    handoff.here=here
    failed=read(here/"failed-device-index.json") if (here/"failed-device-index.json").exists() else read(here/"g4-started.json")
    if not (here/"failed-device-index.json").exists():
        record("failed-device-index",failed)
    result=handoff.call("""
import fcntl,psutil
previous=work/'started.json';fix=work/'recovered-index.json';r=b/'runs/forestcraft'
if fix.is_file():
 x=value(fix);print(json.dumps(x));raise SystemExit
assert value(previous)==failed and failed['boot']==boot
assert not psutil.pid_exists(failed['pid']) and int((b/'forestcraft-job.pid').read_text())==failed['pid']
profile=b/'recovery/profile.json';p=value(profile);current=b/failed['stage']
assert sha(profile)==failed['profile_sha'] and sha(b/'memory-update/train-config.json')==failed['config_sha']
assert sha(r/'latest.pt')==failed['sha'] and (r/'latest.pt').samefile(work/'boundary.pt')
assert value(r/'status.json')['version']==value(work/'fenced.json')['version']==failed['version'] and not value(r/'archetypes_state.json')['mastered']
entry=str(current/'release/game-v0.114.0/python/train_defect.py')
for proc in psutil.process_iter(['cmdline']):
 args=proc.info['cmdline'] or []
 assert not any(arg.endswith('/train_defect.py') for arg in args),proc.pid
with (b/'forestcraft-job.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert '--learner-device' not in p['argv'] and entry in p['argv']
with (r/'train.log').open('rb') as stream:
 stream.seek(-16000,2);line=stream.read()
assert b'Expected a torch.device with a specified index or an integer' in line
probe="import torch,json;d=torch.device('cuda:0');t=torch.cuda.get_device_properties(d).total_memory;torch.cuda.set_per_process_memory_fraction(8192*2**20/t,d);q=torch.zeros(1,device=d);s=torch.cuda.memory_stats(d);assert s['allocated_bytes.all.peak']>0 and s['num_ooms']==0;print(json.dumps(dict(total=t,fraction=torch.cuda.get_per_process_memory_fraction(d),gpu=torch.cuda.get_device_name(d))))"
gpu=json.loads(subprocess.check_output([sys.executable,'-I','-c',probe],timeout=40))
assert abs(gpu['fraction']*gpu['total']-8192*2**20)<16384
atom(work/'failed-start.json',failed);atom(work/'failed-profile.json',p)
p['argv'] += ['--learner-device','cuda:0'];atom(profile,p)
with (current/'resume.log').open('ab') as log:
 child=subprocess.Popen([sys.executable,'-I','-u',str(b/'recovery/resume.py')],cwd=b,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
x=dict(failed,failed_launch_pid=failed['pid'],pid=child.pid,at=time.time(),profile_sha=sha(profile),explicit_cuda_probe=gpu)
atom(fix,x);atom(previous,x);print(json.dumps(x))
""",failed=failed,timeout=100)
    assert result["source_pid"]==failed["source_pid"] and result["failed_launch_pid"]==failed["pid"]
    for k in ("version","sha","config_sha","release","boot"):
        assert result[k]==failed[k]
    record("g4-index-recovery",result)
    record("g4-started",result)


if __name__=="__main__":main()
