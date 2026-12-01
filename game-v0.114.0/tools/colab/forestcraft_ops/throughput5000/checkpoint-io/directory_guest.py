"""Compare identical tiny status-like writes on two directories of the learner filesystem and tmpfs."""
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

pid=int(sys.argv[1]);boot=sys.argv[2];stage=sys.argv[3];base=Path('/content/sv_rl');run=base/'runs/forestcraft';folder=base/stage;proc=Path('/proc')/str(pid)
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot and int((base/'forestcraft-job.pid').read_text())==pid
assert os.fsencode(folder/'release/game-v0.114.0/python/train_defect.py') in (proc/'cmdline').read_bytes().split(bytes(1))
assert run.stat().st_dev==folder.stat().st_dev and run.stat().st_dev!=Path('/dev/shm').stat().st_dev
stop=threading.Event();rows={};paths={};versions=[]
def sample(name,directory):
    fd,raw=tempfile.mkstemp(prefix='.forestcraft-timing-',dir=directory);os.close(fd);path=Path(raw);paths[name]=path
    try:
        while not stop.is_set():
            started=time.time()
            with path.open('w') as f:
                opened=time.time();f.write(str(pid)+'\n')
            end=time.time();rows[name].append([started,opened-started,end-opened])
            stop.wait(.80)
    finally:path.unlink(missing_ok=True)
for name in ('run','sibling','shm'):rows[name]=[]
workers=[threading.Thread(target=sample,args=pair) for pair in (('run',run),('sibling',folder),('shm',Path('/dev/shm')))]
for q in workers:q.start()
tic=time.monotonic()
while time.monotonic()-tic<850 and proc.is_dir():
    try:
        status=json.loads((run/'status.json').read_text())
        if status['pid']!=pid:break
        stamp=[time.time(),status['version']]
        if not versions or stamp[1]!=versions[-1][1]:versions.append(stamp)
    except (ValueError,FileNotFoundError):pass
    if any(s[1]>7 or s[2]>7 for s in rows['run']) and time.monotonic()-tic>=180:break
    stop.wait(.6)
stop.set()
for q in workers:q.join()
doc=dict(pid=pid,boot=boot,stage=stage,seconds=time.monotonic()-tic,samples=rows,versions=versions)
path=folder/'directory-timing.json';tmp=path.with_suffix('.pending');tmp.write_text(json.dumps(doc,separators=(',',':')));tmp.replace(path)
