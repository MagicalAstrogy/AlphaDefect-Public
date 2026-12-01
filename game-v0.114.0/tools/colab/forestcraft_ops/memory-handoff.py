"""Remote checkpoint-bound switch; only the explicitly identified, still-healthy learner is signalled."""
import hashlib,json,os,signal,sys,time
from pathlib import Path
import torch

base=Path('/content/sv_rl')
run=base/'runs/forestcraft';change=base/'memory-update'
pid=int(sys.argv[1]);checkpoint=run/'latest.pt';pin=change/'last-before-memory.pt'
expected=os.fsencode(base/'priority/train-config.json')
def current():
    try:a=Path(f'/proc/{pid}/cmdline').read_bytes().split(bytes(1))
    except FileNotFoundError:return False
    return expected in a and any(x.endswith(b'/train_defect.py') for x in a)
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert current() and not pin.exists()
first=checkpoint.stat().st_ino
while True:
    if not current():raise RuntimeError('Previous learner exited before a committed save')
    inode=checkpoint.stat().st_ino
    if inode!=first:
        first=inode
        try:e=json.loads((run/'eval_progress.json').read_text())
        except (OSError,ValueError):e={}
        if e.get('done',-1)==e.get('total',-2) and not (run/'.eval_pending.json').exists():break
    time.sleep(.2)
os.link(checkpoint,pin)
assert current()
tracking=change/'.next-pid';tracking.write_text(str(os.getppid())+'\n');tracking.replace(base/'forestcraft-job.pid')
os.kill(pid,signal.SIGTERM)
while current():time.sleep(.3)
saved=torch.load(pin,map_location='cpu',mmap=True,weights_only=False)
tail=json.loads((run/'log.jsonl').read_text().splitlines()[-1])
assert saved['version']==tail['version'] and saved['total_steps']==tail['total_steps']
assert saved['opt'] and saved['ema'] and saved['version']%5==0
sha=digest(pin)
if digest(checkpoint)!=sha:
    os.link(checkpoint,change/'last-interrupted.pt')
    temp=change/'checkpoint-link';os.link(pin,temp);temp.replace(checkpoint)
assert digest(checkpoint)==sha
rec=dict(version=saved['version'],total_steps=saved['total_steps'],previous_pid=pid,sha256=sha,
         time=time.time(),engine_release=(base/'.forestcraft-obs-revision').read_text().strip(),
         config='/content/sv_rl/memory-update/train-config.json',microbatch=1024,gradient_accumulation=2,effective_minibatch=2048,
         prior_peak_bytes=json.loads((change/'reason.json').read_text())['observed_peak_bytes'])
tmp=change/'switch.tmp';tmp.write_text(json.dumps(rec,indent=2));tmp.replace(change/'switch.json')
print('Ready to continue exact v',saved['version'],saved['total_steps'],sha,flush=True)
