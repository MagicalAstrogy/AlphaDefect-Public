"""Read existing actor-exported Act 3 practice tickets from the three admitted collectors."""
import collections
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap

here = Path(__file__).resolve().parent
t = here.parent
p = t/"puppet-revival"
sys.path.insert(0,str(p))
from stage_puppets import m, read, run, save
lab = here/"donor-tickets"
lab.mkdir(exist_ok=True)
public = run/"solver"
guest = """
import gzip,hashlib,json,os,sys
from pathlib import Path
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==expected
args=os.fsdecode((Path('/proc')/str(pid)/'cmdline').read_bytes()).rstrip(chr(0)).split(chr(0))
assert any(a.endswith('/tools/remote/remote_actors.py') for a in args)
assert int(args[args.index('--rank0')+1])==ranks[0] and int(args[args.index('--actors')+1])==len(ranks)
root=Path(args[args.index('--run-dir')+1]).resolve()
assert root.is_relative_to('/content/sv_rl')
base=root/'solver/pending';assert base.is_dir()
counts=[0,0,0];ignored=0;items=[]
for f in sorted(base.glob('*.json')):
 assert not f.is_symlink() and f.is_file() and f.stat().st_size<2000000
 d=json.loads(f.read_bytes());it=d['id'];act=d['spec']['act'];assert it==f.stem and d['label']['act']==act and 0<=act<=2
 if int(it.split('_')[0][1:]) not in ranks:ignored+=1;continue
 counts[act]+=1
 if act==2:items.append(d)
doc=dict(boot=expected,pid=pid,ranks=ranks,export_directory=str(base),counts=counts,other_ranks=ignored,items=items)
raw=gzip.compress(json.dumps(doc,ensure_ascii=False,separators=(',',':')).encode(),compresslevel=2,mtime=0)
"""


def tpu_download(expected):
    # The active weight-only tunnel occupies the TPU's SSH data slot. Use the
    # workstation's official kernel and file APIs to export the actor's existing tickets.
    cli=[str(Path.home()/".local/bin/colab"),"--auth=adc"]
    cfg=dict(os.environ,COLAB_CLI_REQUEST_TIMEOUT="35")
    remote="/content/sv_rl/tpu-v6e1/training-tickets-"+str(expected["pid"])+".json.gz"
    prepare="""
f=Path(destination)
tmp=f.with_suffix('.exporting');tmp.write_bytes(raw);tmp.replace(f)
print('FOREST_TICKET_FILE '+hashlib.sha256(raw).hexdigest())
"""
    prelude="\n".join(f"{k}={v!r}" for k,v in dict(expected,destination=remote).items())+"\n"
    with tempfile.TemporaryDirectory(dir=lab) as tmpdir:
        src=Path(tmpdir)/"export.py";dst=Path(tmpdir)/"tickets.gz"
        src.write_text("def _export_forest_training_tickets():\n"+textwrap.indent(prelude+guest+prepare,"    ")+"\n_export_forest_training_tickets()\ndel _export_forest_training_tickets\n")
        proc=subprocess.run([*cli,"exec","-s",m.name,"--timeout","25","-f",str(src)],env=cfg,capture_output=True,text=True,timeout=75,check=True)
        marker=next(line.strip().split("FOREST_TICKET_FILE ",1)[1] for line in proc.stdout.splitlines() if "FOREST_TICKET_FILE " in line)
        digest=marker[:64];assert len(digest)==64 and all(k in "0123456789abcdef" for k in digest)
        subprocess.run([*cli,"download","-s",m.name,remote,str(dst)],env=cfg,capture_output=True,timeout=100,check=True)
        raw=dst.read_bytes();assert hashlib.sha256(raw).hexdigest()==digest
        return raw


def capture(role):
    info = read(p/(role+"-admission.json"))
    ranks = {"tpu":[900], "aws":[600,601], "gce":[500,501,502]}[role]
    expected = dict(pid=info["ppid" if role=="tpu" else "pid"],expected=info["boot"],ranks=ranks)
    dest = lab/(role+".json.gz")
    if dest.is_file():
        raw = dest.read_bytes()
    elif role=="tpu":
        raw=tpu_download(expected)
    else:
        code = "\n".join(f"{k}={v!r}" for k,v in expected.items())+"\n"+guest+"\nsys.stdout.buffer.write(raw)"
        raw = m.remote(role,code,timeout=85)
    doc = json.loads(gzip.decompress(raw))
    assert doc["boot"]==info["boot"] and doc["pid"]==expected["pid"] and doc["ranks"]==ranks
    assert len(doc["items"])==doc["counts"][2]
    for item in doc["items"]:
        sp=item["spec"];assert sp["seed"]=="V"+item["id"] and sp["character"]=="SHADOWVERSEBYDMOD_CHARACTER_FORESTCRAFT_CHARACTER"
        state=json.loads(sp["player_snapshot"])["archetype_run_data"]
        assert sp["ascension"]==10 and state["FullCardPoolEnabled"] and state["NostalgicCardsEnabled"] and state["ResolvedPoolChecksum"]
        assert set(state["ResolvedActiveArchetypeIds"])==set(sp["archetypes"]) and len(sp["archetypes"])==4
    if not dest.exists():
        tmp=dest.with_suffix(".incoming");tmp.write_bytes(raw);tmp.replace(dest)
    return doc


def combine():
    roles={name:capture(name) for name in ("tpu","gce","aws")}
    items=[];unique=set()
    for role,doc in roles.items():
        for item in doc["items"]:
            assert item["id"] not in unique
            unique.add(item["id"])
            items.append(dict(role=role,**item))
    items.sort(key=lambda d:d["id"])
    data=gzip.compress(json.dumps(items,ensure_ascii=False,separators=(",",":")).encode(),mtime=0)
    dst=public/"act3-donor-tickets.json.gz";tmp=dst.with_suffix(".pending")
    tmp.write_bytes(data);tmp.replace(dst)
    report=dict(archive=dst.name,sha256=hashlib.sha256(data).hexdigest(),tickets=len(items),
                per_encounter=dict(collections.Counter(e["spec"]["encounter"] for e in items)),
                sources={role:{k:v for k,v in doc.items() if k!="items"} for role,doc in roles.items()})
    save(public/"act3-donor-manifest.json",report)
    print(report["tickets"],{role:doc["counts"] for role,doc in roles.items()})


if __name__=="__main__":
    if sys.argv[-1] in ("tpu","gce","aws"):
        d=capture(sys.argv[-1]);print(sys.argv[-1],d["counts"])
    else:
        combine()
