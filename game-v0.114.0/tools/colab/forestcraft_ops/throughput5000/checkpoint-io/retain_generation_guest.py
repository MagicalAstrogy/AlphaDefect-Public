"""Hold a read handle on the current checkpoint so eviction of its old inode happens outside rename."""
import collections
import concurrent.futures
import json
import os
import shutil
import sys
import time
from pathlib import Path

pid=int(sys.argv[1]);boot=sys.argv[2];stage=sys.argv[3];seconds=int(sys.argv[4]);b=Path('/content/sv_rl');r=b/'runs/forestcraft';folder=b/stage;proc=Path('/proc')/str(pid)
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot
assert int((b/'forestcraft-job.pid').read_text())==pid and os.fsencode(folder/'release/game-v0.114.0/python/train_defect.py') in (proc/'cmdline').read_bytes().split(bytes(1))
path=r/'latest.pt';log=[];drops=[];t0=time.monotonic();begin=time.time()
def put(p,d):
    tmp=p.with_suffix('.retention-pending');tmp.write_text(json.dumps(d,separators=(',',':')));tmp.replace(p)
def current():
    for _ in range(5):
        try:return json.loads((r/'status.json').read_text())
        except ValueError:time.sleep(.01)
    return {}
def release(old,old_inode):
    start=time.monotonic();stamp=time.time();os.close(old)
    return dict(inode=old_inode,began=stamp,close_s=time.monotonic()-start)
assert shutil.disk_usage(r).free>10*(2**30)
fd=os.open(path,os.O_RDONLY|os.O_CLOEXEC);inode=os.fstat(fd).st_ino;pending=collections.deque()
owner=current();assert owner['pid']==pid;proof=dict(pid=pid,boot=boot,start=begin,version=owner['version'],inode=inode,at=time.time())
put(folder/'retention-started.json',proof);last=0;reason='completed'
with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
    try:
        while time.monotonic()-t0<seconds:
            if not proc.exists() or int((b/'forestcraft-job.pid').read_text())!=pid:reason='learner ended';break
            while pending and pending[0].done():drops.append(pending.popleft().result())
            if path.stat().st_ino!=inode:
                new=os.open(path,os.O_RDONLY|os.O_CLOEXEC)
                nxt=os.fstat(new)
                if nxt.st_ino!=inode:
                    old,old_inode=fd,inode;fd,inode=new,nxt.st_ino
                    if len(pending)>=5:drops.append(pending.popleft().result())
                    pending.append(pool.submit(release,old,old_inode))
                    log.append(dict(inode=inode,prior=old_inode,seen=time.time(),bytes=nxt.st_size,held=len(pending)+1))
                else:os.close(new)
            if time.time()-last>=20:
                space=shutil.disk_usage(r).free
                if space<8*(2**30):reason='free space limit';break
                st=current();put(folder/'retention-live.json',dict(**proof,elapsed=time.monotonic()-t0,latest=st.get('version'),
                    captures=len(log),released=len(drops),max_close_s=max((d['close_s'] for d in drops),default=0),available_bytes=space))
                last=time.time()
            time.sleep(.07)
    finally:
        os.close(fd)
        while pending:drops.append(pending.popleft().result())
assert len(drops)==len(log) and [d['inode'] for d in drops]==[x['prior'] for x in log]
put(folder/'retention-finished.json',dict(**proof,end=time.time(),elapsed=time.monotonic()-t0,reason=reason,last_version=current().get('version'),published=log,drops=drops))
