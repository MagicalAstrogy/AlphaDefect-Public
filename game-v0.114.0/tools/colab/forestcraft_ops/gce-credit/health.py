import hashlib,json,os,subprocess,time
from pathlib import Path
import psutil
base=Path('/content/sv_rl')
unit='forestcraft-gce-collector.service'
pid=int(subprocess.check_output(['systemctl','show',unit,'-p','MainPID','--value'],text=True).strip())
proc=psutil.Process(pid) if pid else None
children=proc.children(recursive=True) if proc else []
args=proc.cmdline() if proc else []
keys=['--actors','--envs','--rank0','--actor-threads','--device']
shape={k[2:]:args[args.index(k)+1] for k in keys if k in args}
shape.update(weight_deltas='--weight-deltas' in args,live_engines=sum(c.name()=='dotnet' for c in children if c.is_running()))
runs=base/'runs/collector'
def last_json(path):
    if not path.is_file() or path.stat().st_size==0:return {}
    if path.suffix=='.json':return json.loads(path.read_text())
    with path.open('rb') as f:
        f.seek(max(0,path.stat().st_size-16384));lines=f.read().splitlines()
        return json.loads(lines[-1])
course=last_json(runs/'archetypes_state.json')
device=next(x for x in Path('/sys/class/net').iterdir() if x.name.startswith('en'))
entry=next((a for a in args if a.endswith('/remote_actors.py')),'')
revision=(base/'.forestcraft-release').read_text().strip()
for phase in ('ritsu-06161','reward-fix','replay-mix'):
    if entry.startswith(str(base/phase/'release')+'/'):
        revision=json.loads((base/phase/'staged.json').read_text())['bundle']
        break
# The native executable can be upgraded independently of the Python collector.
sampled=None
for engine in children:
    try:
        if engine.name()!="dotnet":continue
        actual=next((Path(v) for v in engine.cmdline() if v.endswith("/Sts2Headless.dll")),None)
        if actual is None or not actual.is_relative_to(base):continue
        game=Path(engine.environ()["STS2_GAME_DIR"])
        ritsu=game/"mods/STS2-RitsuLib/compat/0.114.0/STS2-RitsuLib.Runtime.dll"
        mem=Path("/proc")/str(engine.pid)/"maps"
        maps=mem.read_text().splitlines()
        def loaded(file):
            return file.is_file() and any(l.endswith(" "+str(file)) and l.split()[4]==str(file.stat().st_ino) for l in maps)
        stage=next((p.parent for p in actual.parents if p.name=="release"),None)
        manifest=last_json(stage/"staged.json") if stage else {}
        sampled=dict(pid=engine.pid,engine_dll=str(actual),game_dir=str(game),ritsu=str(ritsu),
                     native_mapped=loaded(actual),ritsu_mapped=loaded(ritsu),bundle=manifest.get("bundle"))
        if sampled["native_mapped"] and sampled["bundle"]:revision=sampled["bundle"]
        break
    except (OSError,KeyError,psutil.Error):continue
print(json.dumps(dict(observed_at=time.time(),sampled_native=sampled,live=proc is not None and any(s.endswith('/remote_actors.py') for s in args),pid=pid,actual_shape=shape,status=last_json(runs/'collector.json'),resources=last_json(runs/'resource.jsonl'),epoch=course.get('epoch'),active=course.get('active'),rx_bytes=int((device/'statistics/rx_bytes').read_text()),tx_bytes=int((device/'statistics/tx_bytes').read_text()),system_cpus=os.cpu_count(),revision=revision,entrypoint=entry)))
