"""Measure filesystem waits of the assigned canonical learner during atomic checkpoint saves."""
import collections
import json
import os
from pathlib import Path
import shutil
import sys
import time

base=Path('/content/sv_rl');run=base/'runs/forestcraft';directory=Path(__file__).resolve().parent
pid=int(sys.argv[1]);boot=sys.argv[2];stage=sys.argv[3];duration=int(sys.argv[4])
proc=Path('/proc')/str(pid);assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot
assert int((base/'forestcraft-job.pid').read_text())==pid and os.fsencode(str(base/stage/'release/game-v0.114.0/python/train_defect.py')) in proc.joinpath('cmdline').read_bytes().split(b'\0')

def read_status():
    for _ in range(4):
        try:return json.loads((run/'status.json').read_text())
        except ValueError:time.sleep(.01)
    raise RuntimeError('Could not read trainer status')


def kernel_io():
    fields={k:int(v.strip()) for k,v in (s.split(':') for s in (proc/'io').read_text().splitlines())}
    return {k:fields[k] for k in ('wchar','write_bytes','cancelled_write_bytes')}


def observe():
    start=time.monotonic();samples=[];events=[];pending=None;previous=(run/'latest.pt').stat().st_ino
    before=kernel_io()
    while time.monotonic()-start<duration:
        status=read_status();assert status['pid']==pid
        if not (proc/'status').is_file():break
        try:tmp=(run/'latest.tmp').stat()
        except FileNotFoundError:tmp=None
        now=time.time();inode=(run/'latest.pt').stat().st_ino
        if tmp is not None:
            if pending is None or tmp.st_ino!=pending['inode']:
                if pending is not None:events.append({**pending,'last_observed':now,'superseded':True})
                pending=dict(begin=now,version=status['version'],inode=tmp.st_ino,max_bytes=0)
            pending['max_bytes']=max(pending['max_bytes'],tmp.st_size)
        if inode!=previous:
            events.append(dict(begin=pending['begin'] if pending and pending['inode']==inode else None,end=now,
                               version=status['version'],size=(run/'latest.pt').stat().st_size,inode=inode))
            if pending and pending['inode']==inode:pending=None
            previous=inode
        raw=(proc/'syscall').read_text().split();kind='running';dest=None
        if raw and raw[0].lstrip('-').isdigit():
            kind=raw[0]
            if kind in ('1','3','18','20','74','75','77') and len(raw)>1:
                try:target=os.readlink(proc/'fd'/str(int(raw[1],0)))
                except (FileNotFoundError,ValueError):target=''
                if target in (str(run/'latest.tmp'),str(run/'latest.pt')):dest=Path(target).name
        wchan=(proc/'wchan').read_text().strip();psi=Path('/proc/pressure/io').read_text().splitlines()[0].split()[1]
        samples.append([round(now,3),status['version'],round(now-status['time'],3),tmp.st_size if tmp else None,kind,dest,wchan,psi])
        time.sleep(.25)
    result=dict(pid=pid,boot=boot,stage=stage,duration=time.monotonic()-start,before=before,after=kernel_io(),
                free_shm=shutil.disk_usage('/dev/shm').free,free_run=shutil.disk_usage(run).free,
                columns=['time','version','status_age','temporary_bytes','syscall','checkpoint_fd','kernel_wait','io_psi_avg10'],events=events,samples=samples)
    f=directory/'observation.json';tmp=f.with_suffix('.pending');tmp.write_text(json.dumps(result,separators=(',',':'))+'\n');tmp.replace(f)


if __name__=='__main__':observe()
