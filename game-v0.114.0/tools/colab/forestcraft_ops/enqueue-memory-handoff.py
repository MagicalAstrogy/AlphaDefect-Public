import json,shlex,subprocess
from pathlib import Path
cache=Path(__file__).resolve().parent
m=json.loads((cache/'obs-final-manifest.json').read_text())
code='import json,os,subprocess,sys\nfrom pathlib import Path\nrevision='+repr(m['bundle'])+'''
b=Path('/content/sv_rl');r=b/'runs/forestcraft';d=b/'memory-update';d.mkdir(exist_ok=True)
assert Path('/proc/self/cgroup').read_text().strip()=='0::/'
assert (b/'.forestcraft-obs-revision').read_text().strip()==revision
assert not (d/'switch.json').exists() and not (d/'last-before-memory.pt').exists()
pid=int((b/'forestcraft-job.pid').read_text())
argv=Path(f'/proc/{pid}/cmdline').read_bytes().split(bytes(1));cfg=b/'priority/train-config.json'
assert os.fsencode(cfg) in argv and any(a.endswith(b'/train_defect.py') for a in argv)
settings=json.loads(cfg.read_text());assert settings['actors']*settings['envs_per_actor']==16 and settings['learner_high_priority_stream']
assert not json.loads((r/'archetypes_state.json').read_text())['mastered']
assert settings['minibatch']==2048 and settings['grad_accum']==1
since=json.loads((b/'obs-update/switch.json').read_text())['time']
rows=[json.loads(line) for line in (r/'gpu_window.jsonl').read_text().splitlines()]
peak=max(row['peak_mib'] for row in rows if row['start']>=since)
observed=round(peak*2**20)
assert observed>19_000_000_000
reason=dict(observed_peak_mib=peak,observed_peak_bytes=observed,target_bytes=19_000_000_000,
            old_microbatch=2048,old_accumulation=1,new_microbatch=1024,new_accumulation=2)
(d/'reason.json').write_text(json.dumps(reason,indent=2))
settings.update(minibatch=1024,grad_accum=2)
(d/'train-config.json').write_text(json.dumps(settings,ensure_ascii=False,indent=2))
(d/'handoff.py').write_bytes(sys.stdin.buffer.read())
prefix=(b/'forestcraft-job.sh').read_text().split('exec 9>')[0]
job=d/'forestcraft-job.sh'
job.write_text(prefix+'exec 8>/content/sv_rl/memory-job.lock\\nflock -n 8 || exit 0\\n'
    +f'python3 -u memory-update/handoff.py {pid}\\n'
    +'exec 9>/content/sv_rl/forestcraft-job.lock\\nflock 9\\n'
    +'echo $$ > /content/sv_rl/forestcraft-job.pid\\n'
    +'exec python3 -I -u game-v0.114.0/python/train_defect.py --config /content/sv_rl/memory-update/train-config.json >>runs/forestcraft/train.log 2>&1\\n')
with (d/'handoff.log').open('ab') as log:
    supervisor=subprocess.Popen(['bash',str(job)],cwd=b,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
print(json.dumps(dict(previous=pid,supervisor=supervisor.pid,config=str(d/'train-config.json'))))
'''
cmd=['ssh','-S',str(cache/'sv-elf.sock'),'-o','ProxyCommand=false','root@colab-runtime',shlex.join(['python3','-c',code])]
r=subprocess.run(cmd,input=(cache/'memory-handoff.py').read_bytes(),capture_output=True,timeout=30)
print(r.stdout.decode().strip(),r.stderr.decode()[-220:]);r.check_returncode()
