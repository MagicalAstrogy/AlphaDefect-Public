import json,hashlib,statistics,subprocess,time
from release import here,read,save,record
from stage_io import m,g4
s=read(here/'g4-started.json');raw=(here/'directory_guest.py').read_bytes()
script=g4.remote_program("""
assert int((b/'forestcraft-job.pid').read_text())==pid
base=b/stage;f=base/'directory_guest.py';data=sys.stdin.buffer.read();assert hashlib.sha256(data).hexdigest()==digest
if f.exists():assert sha(f)==digest
else:f.write_bytes(data)
book=base/'directory-probe-process.json'
if book.exists():rec=json.loads(book.read_text())
else:
 with (base/'directory-probe.log').open('ab') as log:p=subprocess.Popen(['nice','-n','10',sys.executable,'-I','-u',str(f),str(pid),boot,stage],cwd=base,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
 rec=dict(observer=p.pid,learner=pid,started=time.time());book.write_text(json.dumps(rec))
print(json.dumps(rec))""",pid=s['pid'],stage=s['stage'],digest=hashlib.sha256(raw).hexdigest())
q=json.loads(m.remote(m.leader,script,raw,timeout=80));record('directory-probe',q)
while True:
    try:
        reply=json.loads(m.remote(m.leader,g4.remote_program("""
base=b/stage;result=base/'directory-timing.json';cmd=Path('/proc')/str(pid)/'cmdline'
if result.exists():sys.stdout.buffer.write(result.read_bytes())
elif cmd.exists() and os.fsencode(base/'directory_guest.py') in cmd.read_bytes().split(bytes(1)):print(json.dumps(dict(running=True)))
else:raise RuntimeError((base/'directory-probe.log').read_text()[-400:])""",stage=s['stage'],pid=q['observer']),timeout=65))
    except (OSError,subprocess.TimeoutExpired):time.sleep(10);continue
    if not reply.get('running'):break
    time.sleep(27)
save(here/'directory-measured.json',reply)
summary={}
for name,rs in reply['samples'].items():
    summary[name]=dict(n=len(rs),median_open_s=statistics.median(v[1] for v in rs),max_open_s=max(v[1] for v in rs),
        max_close_s=max(v[2] for v in rs),long=[[v[0],v[1],v[2]] for v in rs if sum(v[1:])>=1.0])
record('directory-summary',dict(pid=s['pid'],seconds=reply['seconds'],versions=[reply['versions'][0],reply['versions'][-1]],measurements=summary,at=time.time()))
