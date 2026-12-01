"""Identify the module actually mapped by each engine, including the evaluator's transient children."""
import argparse
import concurrent.futures
import json
from pathlib import Path

from stage import c, d, meta, nodes, remote, reports, save

runtime = "mods/STS2-RitsuLib/compat/0.114.0/STS2-RitsuLib.Runtime.dll"
game_prefix = "game-v0.114.0/game/v0.114.0/"
counts = {"sv-elf": 16, "sv-elf-cpu": 20, "sv-elf-cpu2": 20, "sv-elf-cpu3": 20, "gce": 30, "aws": 20}
probe = r"""
import hashlib,json,os,subprocess,time
from pathlib import Path
b=Path('/content/sv_rl'); stage=b/release_name/'release'
primary=node=='sv-elf'
if node in ('gce','aws'):
    pid=int(subprocess.check_output(['systemctl','show','forestcraft-'+node+'-collector','-p','MainPID','--value']))
else:
    pid=int((b/('forestcraft-job.pid' if primary else 'collector.pid')).read_text())
def args(p):
    return [x.decode() for x in (Path('/proc')/str(p)/'cmdline').read_bytes().split(bytes(1)) if x]
parent_args=args(pid)
entry=next(x for x in parent_args if x.endswith('/train_defect.py' if primary else '/remote_actors.py'))
assert Path(entry).is_relative_to(stage),(node,entry)
config=json.loads(Path(parent_args[parent_args.index('--config')+1]).read_text())
expected=json.load(__import__('sys').stdin)
queue=[pid];seen=set();engines=[];dirs={};modules={}
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
while queue:
    k=queue.pop()
    if k in seen:continue
    seen.add(k);p=Path('/proc')/str(k)
    try:
        aa=args(k)
        binary=next((Path(x) for x in aa if x.endswith('/Sts2Headless.dll')),None)
        if binary:
            assert binary.is_relative_to(stage),(node,k,binary)
            gd=Path(next(x.decode().split('=',1)[1] for x in (p/'environ').read_bytes().split(bytes(1)) if x.startswith(b'STS2_GAME_DIR=')))
            assert gd==expected_game_dir,(node,k,gd,expected_game_dir)
            dll=gd/runtime
            mapped={(parts[3],int(parts[4]),parts[5]) for line in (p/'maps').read_text().splitlines()
                    if line.endswith('/STS2-RitsuLib.Runtime.dll') and len(parts:=line.split(maxsplit=5))==6}
            st=dll.stat()
            assert len(mapped)==1 and all(inode==st.st_ino and path==str(dll) and (p/'root'/path.lstrip('/')).samefile(dll)
                                          for dev,inode,path in mapped),(node,k,'mapped runtime',mapped)
            device,inode,path=next(iter(mapped))
            if str(gd) not in dirs:
                dirs[str(gd)]=sum(1 for rel,h in expected.items() if sha(gd/rel)==h)
                assert dirs[str(gd)]==len(expected),(node,'game payload differs')
            if path not in modules:
                inspector=b/'ritsu-06161/probe/ManagedIdentity.dll'
                dotnet=aa[0]
                identity=json.loads(subprocess.check_output([dotnet,str(inspector),path]))[0]
                assert identity['name']=='STS2-RitsuLib.Runtime' and identity['sha256']==expected[runtime]
                if require_new:assert identity['version']=='0.6.16.1'
                modules[path]=identity
            nice=os.getpriority(os.PRIO_PROCESS,k)
            role='evaluator' if primary and nice==config['eval_nice'] else ('local_actor' if primary else 'remote_actor')
            engines.append(dict(pid=k,role=role,nice=nice,game_dir=str(gd),mapped_path=path,mapped_device=device,
                                mapped_inode=inode,version=modules[path]['version'],sha256=modules[path]['sha256']))
        for children in (p/'task').glob('*/children'):queue.extend(map(int,children.read_text().split()))
    except (FileNotFoundError,ProcessLookupError):
        if p.exists():raise
assert sum(e['role']!='evaluator' for e in engines)==expected_count,(node,len(engines))
if require_evaluator:assert sum(e['role']=='evaluator' for e in engines)==config['eval_workers']*config['eval_envs']
mark=json.loads((b/release_name/'staged.json').read_text());assert mark['bundle']==expected_bundle
extra={}
if primary:
    extra['eval_progress']=json.loads((b/'runs/forestcraft/eval_progress.json').read_text())
    extra['learner_status']=json.loads((b/'runs/forestcraft/status.json').read_text())['version']
print(json.dumps(dict(node=node,supervisor=pid,entrypoint=entry,release=expected_bundle,game_dir_files=dirs,modules=modules,
                      engines=engines,observed_at=time.time(),**extra)))
"""


def check(node, after, evaluator=False):
    previous = c / "reward-fix"
    folder = d if after else previous
    filename = folder / "file-hashes.json"
    all_files = json.loads(filename.read_text())
    game = {k.removeprefix(game_prefix): v[0] for k, v in all_files.items() if k.startswith(game_prefix)}
    release = "ritsu-06161" if after else "reward-fix"
    gd = (f"/content/sv_rl/{release}/release/" if after else "/content/sv_rl/") + game_prefix.rstrip("/")
    params = dict(node=node, release_name=release, expected_count=counts[node], runtime=runtime, require_new=after,
                  require_evaluator=evaluator, expected_bundle=meta["bundle"] if after else meta["base"])
    prelude = "".join(f"{k}={v!r}\n" for k,v in params.items()) + f"from pathlib import Path\nexpected_game_dir=Path({gd!r})\n"
    return node, json.loads(remote(node, prelude + probe, json.dumps(game).encode(), timeout=135, nice=True))


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("mode", choices=["before","after","eval"])
    a=ap.parse_args()
    selected=("sv-elf",) if a.mode=="eval" else nodes
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(selected)) as pool:
        result=dict(pool.map(lambda n:check(n,a.mode!="before",a.mode=="eval"),selected))
    save(reports/("runtime-"+a.mode+".json"),result)
    for n,r in result.items():
        print(n,r["supervisor"],len(r["engines"]),next(iter(r["modules"].values()))["version"],list(r["game_dir_files"]),flush=True)
