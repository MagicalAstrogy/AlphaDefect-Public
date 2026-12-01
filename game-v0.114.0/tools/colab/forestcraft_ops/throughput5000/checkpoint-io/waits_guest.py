"""Attribute long gaps to kernel waits of this learner and its checkpoint writer using file metadata."""
import collections
import json
import os
import sys
import time
from pathlib import Path

pid=int(sys.argv[1]);boot=sys.argv[2];stage=sys.argv[3];base=Path('/content/sv_rl');run=base/'runs/forestcraft';out=base/stage;proc=Path('/proc')/str(pid)
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot
assert int((base/'forestcraft-job.pid').read_text())==pid and os.fsencode(out/'release/game-v0.114.0/python/train_defect.py') in (proc/'cmdline').read_bytes().split(bytes(1))
known={str(run/name):name for name in ('log.jsonl','status.json','latest.pt','latest.tmp','train.log','stuck.jsonl','eval.jsonl')}
for name in ('ppo-ranks.jsonl','audit-errors.jsonl'):known[str(out/name)]=name
for ext in ('pt','tmp'):known[f'/dev/shm/sts2rl_{pid}.'+ext]='shared_weights.'+ext
syscalls={0:'read',1:'write',2:'open',3:'close',9:'mmap',16:'ioctl',17:'pread',18:'pwrite',19:'readv',20:'writev',35:'nanosleep',42:'connect',44:'sendto',45:'recvfrom',74:'fsync',75:'fdatasync',76:'truncate',77:'ftruncate',82:'rename',202:'futex',232:'epoll_wait',257:'openat',264:'renameat',270:'pselect6',271:'ppoll',316:'renameat2'}
def sample_task(thread):
    try:
        ch=(thread/'wchan').read_text().strip()
        v=(thread/'syscall').read_text().split()
        if not v or v[0]=='running':return ['running',ch,None]
        number=int(v[0]);target=None;tag=syscalls.get(number,str(number))
        if number in (0,1,3,16,17,18,19,20,44,45,74,75,77):
            try:path=os.readlink(proc/'fd'/str(int(v[1],0)))
            except (FileNotFoundError,ValueError):path=''
            target=known.get(path,'other-fd')
        elif number==257:target='flags='+hex(int(v[3],0))
        return [tag,ch,target]
    except (FileNotFoundError,ProcessLookupError,ValueError):return ['exited',None,None]

def read_status(last):
    try:return json.loads((run/'status.json').read_text())
    except (OSError,ValueError):return last

def put(path,doc):
    tmp=path.with_suffix('.pending');tmp.write_text(json.dumps(doc,separators=(',',':')));tmp.replace(path)

tic=time.monotonic();last=read_status(None);assert last and last['pid']==pid
samples=[];windows=[];begin=None;field=[];version=last['version'];last_check=0
while time.monotonic()-tic<1450 and proc.is_dir() and int((base/'forestcraft-job.pid').read_text())==pid:
    now=time.time();st=read_status(last)
    if st['pid']!=pid:break
    last=st;age=now-st['time']
    if st['version']!=version:
        if field:
            windows.append(dict(version=version,age_max=max(r[1] for r in field),samples=field));field=[]
        version=st['version']
    if age>=4.5:
        workers=[]
        if now-last_check>=1.2:
            for thread in (proc/'task').iterdir():
                if thread.name==str(pid):continue
                k=sample_task(thread)
                if k[2] not in (None,'other-fd') and k[0] in ('write','pwrite','writev','fsync','fdatasync','ftruncate') or k[1] in ('balance_dirty_pages','rq_qos_wait','start_this_handle','wait_on_page_writeback','folio_wait_bit_common'):
                    workers.append([thread.name,k])
            last_check=now
        psi=Path('/proc/pressure/io').read_text().splitlines()[-1].split()[1]
        field.append([round(now,3),round(age,2),sample_task(proc),workers,psi,(run/'latest.tmp').exists(),(run/'status.json').stat().st_size])
    if not samples or now-samples[-1][0]>=25:
        samples.append([now,version])
        put(out/'waits-live.json',dict(pid=pid,progress=samples[-1],gaps_over_ten=[(w['version'],w['age_max']) for w in windows if w['age_max']>=10],
             current=field[-5:],elapsed=time.monotonic()-tic))
    if len([w for w in windows if w['age_max']>=16])>=4:break
    time.sleep(.30)
if field:windows.append(dict(version=version,age_max=max(r[1] for r in field),samples=field))
put(out/'waits-complete.json',dict(pid=pid,boot=boot,stage=stage,elapsed=time.monotonic()-tic,coverage=samples,windows=windows,
    columns=['wall','status_age','main_syscall_wchan_fd','concurrent_io_threads','io_psi_full_avg10','latest_tmp','status_bytes']))
