"""Measure a bounded checkpoint inode-retention trial against successive actual optimizer windows."""
import collections
import hashlib
import json
import subprocess
import time
from field import describe,records,complete
from release import here,out,run,read,record,save
from stage_io import m,g4

def main():
    s=read(here/'g4-started.json')
    prereg=here/'inode-trial-design.json'
    if not prereg.is_file():record('inode-trial-design',dict(pid=s['pid'],release=s['release'],control='first four full ten-minute intervals after warmup',
                                 intervention='existing latest.pt has one read-only handle. Materialize no extra file. Release superseded handles on a bounded worker.',
                                 trials=3,seconds_per_interval=600,planned_duration=2150,created=time.time()))
    while not (here/'field-window-4.json').exists() and not complete():time.sleep(12)
    if complete():return
    source=(here/'retain_generation_guest.py').read_bytes();sha=hashlib.sha256(source).hexdigest()
    body=g4.remote_program("""
folder=b/stage;entry=folder/'retain_generation_guest.py';info=folder/'retention-observer.json';data=sys.stdin.buffer.read()
assert int((b/'forestcraft-job.pid').read_text())==pid and hashlib.sha256(data).hexdigest()==digest
if entry.exists():assert sha(entry)==digest
else:entry.write_bytes(data)
if not info.exists():
 with (folder/'retention.log').open('ab') as log:
  p=subprocess.Popen(['nice','-n','10',sys.executable,'-I','-u',str(entry),str(pid),boot,stage,'2150'],cwd=folder,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
 d=dict(observer=p.pid,learner=pid,at=time.time());info.write_text(json.dumps(d))
else:d=json.loads(info.read_text())
print(json.dumps(d))""",stage=s['stage'],pid=s['pid'],digest=sha)
    try:job=json.loads(m.remote(m.leader,body,source,timeout=90))
    except subprocess.TimeoutExpired:
        job=json.loads(m.remote(m.leader,g4.remote_program("print((b/stage/'retention-observer.json').read_text())",stage=s['stage']),timeout=60))
    record('inode-observer',job);cut=None;all_data=[]
    while True:
        req=g4.remote_program("""
folder=b/stage;f=folder/'retention-finished.json';lim=folder/'retention-live.json';cmd=Path('/proc')/str(obs)/'cmdline'
if f.exists():sys.stdout.buffer.write(f.read_bytes())
elif not cmd.exists() or os.fsencode(folder/'retain_generation_guest.py') not in cmd.read_bytes().split(bytes(1)):raise RuntimeError((folder/'retention.log').read_text()[-350:])
elif lim.exists():sys.stdout.buffer.write(lim.read_bytes())
else:print(json.dumps(dict(starting=True)))""",stage=s['stage'],obs=job['observer'])
        try:data=json.loads(m.remote(m.leader,req,timeout=60))
        except (OSError,subprocess.TimeoutExpired):time.sleep(9);continue
        except RuntimeError as exc:
            if not any(word in str(exc).lower() for word in ('broken pipe','connection','mux_client','timed out','control socket')):raise
            time.sleep(9);continue
        if not data.get('starting'):
            if 'end' in data:save(here/'inode-trial-measured.json',data)
            else:record('inode-trial-live',data)
            if cut is None:
                first=[r['version'] for r in records(run/'log.jsonl') if r['version']>=data['version'] and r['time']>=data['start']]
                if first:cut=min(first)
            if cut is not None and len(all_data)<3:
                stamps={r['version']:r['time'] for r in records(run/'log.jsonl') if r['version']>=cut}
                end=next((v for v,ts in stamps.items() if ts>=stamps[cut]+600),None) if cut in stamps else None
                if end is not None:
                    try:window=describe(cut+1,end)
                    except (KeyError,AssertionError,FileNotFoundError):window=None
                    if window:
                        assert window['start']>=data['start'] and (not data.get('end') or window['end']<=data['end'])
                        all_data.append(window);record('inode-trial-window-'+str(len(all_data)),window);cut=end
            if 'end' in data:
                if data['reason']!='completed':raise RuntimeError('The retained generation trial ended: '+data['reason'])
                if len(all_data)==3:
                    controls=[read(here/('field-window-'+str(i)+'.json')) for i in range(1,5)]
                    def aggregate(ws):
                        n=sum(w['used'] for w in ws);wall=sum(w['seconds'] for w in ws)
                        return dict(committed=n,seconds=wall,valid_sps=n/wall,windows=[w['valid_sps'] for w in ws],longest_update=max(w['commit_seconds']['max'] for w in ws))
                    record('inode-trial-result',dict(control=aggregate(controls),treatment=aggregate(all_data),captures=len(data['published']),
                        close_over_5_s=[d for d in data['drops'] if d['close_s']>=5],max_close_s=max(d['close_s'] for d in data['drops']),
                        peak_retained=max(v['held'] for v in data['published']),pid=s['pid'],at=time.time()))
                    return
        if complete():return
        time.sleep(17)
if __name__=='__main__':main()
