import collections
import hashlib
import json
import subprocess
import time
from release import here,read,record,save
from stage_io import g4,m
def main():
    start=read(here/'g4-started.json');content=(here/'waits_guest.py').read_bytes();digest=hashlib.sha256(content).hexdigest()
    launch=g4.remote_program("""
assert int((b/'forestcraft-job.pid').read_text())==pid
f=b/stage/'waits_guest.py';rec=f.parent/'waits-observer.json';data=sys.stdin.buffer.read();assert hashlib.sha256(data).hexdigest()==digest
if f.exists():assert sha(f)==digest
else:f.write_bytes(data)
if rec.exists():result=json.loads(rec.read_text())
else:
 with (f.parent/'waits.log').open('ab') as log:p=subprocess.Popen(['nice','-n','12',sys.executable,'-I','-u',str(f),str(pid),boot,stage],cwd=f.parent,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
 result=dict(pid=pid,observer=p.pid,time=time.time());rec.write_text(json.dumps(result))
print(json.dumps(result))""",pid=start['pid'],stage=start['stage'],digest=digest)
    result=json.loads(m.remote(m.leader,launch,content,timeout=70));record('waits-observer',result)
    while True:
        req=g4.remote_program("""
f=b/stage/'waits-complete.json';st=f.parent/'waits-live.json';cmd=Path('/proc')/str(pid)/'cmdline'
if f.exists():sys.stdout.buffer.write(f.read_bytes())
elif not cmd.is_file() or os.fsencode(f.parent/'waits_guest.py') not in cmd.read_bytes().split(bytes(1)):raise RuntimeError((f.parent/'waits.log').read_text()[-400:])
elif st.exists():sys.stdout.buffer.write(st.read_bytes())
else:print(json.dumps(dict(starting=True)))""",stage=start['stage'],pid=result['observer'])
        try:d=json.loads(m.remote(m.leader,req,timeout=65))
        except (subprocess.TimeoutExpired,OSError):time.sleep(10);continue
        if 'windows' in d:break
        if not d.get('starting'):record('waits-live',d)
        time.sleep(29)
    save(here/'waits-data.json',d)
    gaps=[]
    for w in d['windows']:
        if w['age_max']<10:continue
        rec=w['samples'];hits=collections.Counter(tuple(r[2]) for r in rec);writers=collections.Counter(tuple(q) for r in rec for _,q in r[3])
        gaps.append(dict(version=w['version'],age_max=w['age_max'],kernel_modes=[[list(k),v] for k,v in hits.most_common(7)],
                    other_io_modes=[[list(k),v] for k,v in writers.most_common(6)],samples=len(rec),temporary_present=sum(r[5] for r in rec)))
    record('waits-summary',dict(pid=d['pid'],seconds=d['elapsed'],coverage=d['coverage'],gaps=gaps,at=time.time()))
if __name__=='__main__':main()
