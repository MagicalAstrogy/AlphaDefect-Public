"""Start and retrieve the bounded publication observer on the same admitted learner."""
from collections import Counter
import hashlib
import json
import subprocess
import sys
import time
from release import here,record,read,run,save
from stage_io import g4,m

def main(directory=here,write_receipt=record):
    start=read(directory/'g4-started.json');source=(here/'publication_guest.py').read_bytes();digest=hashlib.sha256(source).hexdigest()
    launch=g4.remote_program("""
assert int((b/'forestcraft-job.pid').read_text())==pid
folder=b/stage;entry=folder/'publication_guest.py';proc=folder/'publication-observer.json'
raw=sys.stdin.buffer.read();assert hashlib.sha256(raw).hexdigest()==digest
if entry.exists():assert sha(entry)==digest
else:entry.write_bytes(raw)
if proc.exists():
 q=json.loads(proc.read_text());cmd=Path('/proc')/str(q['observer'])/'cmdline'
 assert (folder/'publication-complete.json').is_file() or (cmd.exists() and os.fsencode(entry) in cmd.read_bytes().split(bytes(1)))
else:
 with (folder/'publication-observer.log').open('ab') as log:p=subprocess.Popen(['nice','-n','15',sys.executable,'-I','-u',str(entry),str(pid),boot,stage,str(v)],cwd=folder,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
 q=dict(observer=p.pid,pid=pid,time=time.time());proc.write_text(json.dumps(q))
print(json.dumps(q))
""",pid=start['pid'],stage=start['stage'],v=start['version'],digest=digest)
    q=json.loads(m.remote(m.leader,launch,source,timeout=70));write_receipt('publication-observer',q)
    while True:
        try:
            raw=m.remote(m.leader,g4.remote_program("""
folder=b/stage;done=folder/'publication-complete.json';st=folder/'publication-status.json';entry=folder/'publication_guest.py';cmd=Path('/proc')/str(observer)/'cmdline'
if done.exists():sys.stdout.buffer.write(done.read_bytes())
elif not cmd.is_file() or os.fsencode(entry) not in cmd.read_bytes().split(bytes(1)):raise RuntimeError((folder/'publication-observer.log').read_text()[-540:])
elif st.exists():sys.stdout.buffer.write(st.read_bytes())
else:print(json.dumps(dict(starting=True)))""",observer=q['observer'],stage=start['stage']),timeout=80)
        except (OSError,TimeoutError,subprocess.TimeoutExpired):time.sleep(20);continue
        except RuntimeError as exc:
            if not any(word in str(exc).lower() for word in ('broken pipe','connection','mux_client','timed out','control socket')):raise
            time.sleep(15);continue
        data=json.loads(raw)
        if 'rows' in data:break
        if not data.get('starting'):write_receipt('publication-live',data)
        if read(run/'archetypes_state.json')['mastered']:return
        time.sleep(32)
    save(directory/'publication-measured.json',data)
    assert data['pid']==start['pid'] and data['observed_s']>=2000 and len(data['rows'])>1000 and len(data['checkpoints'])>10
    saves=data['checkpoints'];samples=data['rows'];large=[r for r in samples if r[1]-r[2]>=10]
    gaps=[(a['version'],b['version']) for a,b in zip(saves,saves[1:]) if b['version']!=a['version']+5]
    fractions=[v['allocated']/v['bytes'] for v in saves if v['version']>start['version'] and 'allocated' in v]
    write_receipt('publication-summary',dict(pid=start['pid'],origin=start['version'],seconds=data['observed_s'],samples=len(samples),
        first=saves[0],last=saves[-1],sampled_files=len(saves),uncaptured_intervals=gaps,all_observed_strictly_increasing=True,
        max_sampled_lag_versions=max(r[1]-r[2] for r in samples),max_learner_rss_mib=max(r[10] for r in samples),
        minimum_ram_gib=min(r[11] for r in samples),peak=data['peak'],cli_order=data['cli_order'],maximum_30s_cli_used_mib=max(m['cli'][2] for m in data['comparison']),
        samples_with_file_lag_at_least_ten=len(large),main_kernel_waits_while_behind=Counter(r[-1] for r in large),
        observed_file_sizes=sorted({i['bytes'] for i in saves}),max_allocated_fraction=max(fractions,default=None),at=time.time()))
if __name__=='__main__':main()
