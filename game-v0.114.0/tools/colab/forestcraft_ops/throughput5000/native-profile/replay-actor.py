"""Replay mixed on-policy actor traffic against a binary, checking each native reply."""
import argparse
import collections
import gzip
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

here=Path(__file__).resolve().parent
release=here.parent/'optimized-v2/extracted'
game=release/'game-v0.114.0'
fixtures=here/'actor-fixtures'
ap=argparse.ArgumentParser();ap.add_argument('variant');ap.add_argument('label');args=ap.parse_args()
dll=game/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll' if args.variant=='deployed' else here/args.variant/'publish/Sts2Headless.dll'
os.environ.update(STS2_DOTNET=str(release/'dotnet/dotnet'),STS2_GAME_DIR=str(game/'game/v0.114.0'),STS2_VOCAB=str(game/'engine/catalog/vocab.txt'),
                  STS2_NO_DOWNSIDE_RELICS=str(game/'engine/catalog/no_downside_relics.txt'),STS2_TIMING='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
sys.path.insert(0,str(game/'python'))
from sts2env.env import Sts2Env
meta=json.loads((fixtures/'manifest.json').read_text());dest=here/('actor-replay-'+args.label);dest.mkdir(exist_ok=True)
cpu=lambda t:t.children_user+t.children_system
start=os.times();elapsed=time.monotonic();summary=[];warm_cpu=None
warm_cpu=0.0
for i in range(meta['slots']):
    with (dest/f'server-{i}.log').open('wb') as log,Sts2Env(dll,log=log) as native:
        native.vocab()
        proc_stat=Path('/proc')/str(native._proc.p.pid)/'stat'
        def ticks():
            fields=proc_stat.read_text().rsplit(') ',1)[1].split()
            return (int(fields[11])+int(fields[12]))/os.sysconf('SC_CLK_TCK')
        after_boot=ticks()
        counter=collections.Counter();wall=collections.Counter();start_cpu=ticks()
        with gzip.open(fixtures/f'slot-{i}.jsonl.gz','rt') as tape:
            last_mode=None
            for n,line in enumerate(tape):
                req,sha,length=json.loads(line)
                if req['op']=='reset':last_mode=req['mode']
                key=last_mode+'/'+req['op'];before=time.monotonic()
                native._proc.send(req);raw=native._proc.recv()
                wall[key]+=time.monotonic()-before;counter[key]+=1
                assert len(raw)==length and hashlib.sha256(raw).hexdigest()==sha,(i,n,req['op'],len(raw),length)
        summary.append(dict(slot=i,cpu=ticks()-start_cpu,wall=dict(wall),requests=dict(counter)))
        warm_cpu+=ticks()-after_boot
result=dict(variant=args.variant,sha256=hashlib.sha256(dll.read_bytes()).hexdigest(),slots=summary,cpu_after_boot=warm_cpu,
            process_cpu=cpu(os.times())-cpu(start),total_wall=time.monotonic()-elapsed,frames=sum(sum(s['requests'].values()) for s in summary))
stats={}
for line in (line for f in sorted(dest.glob('server-*.log')) for line in f.read_text(errors='replace').splitlines()):
    m=re.search(r'\[timing\]\s+(\w+)\s+(\d+)\s+次\s+平均 ([\d.]+) ms',line)
    if m:
        v=stats.setdefault(m[1],dict(count=0,total_ms=0.0));v['count']+=int(m[2]);v['total_ms']+=int(m[2])*float(m[3])
for v in stats.values():v['mean_ms']=v['total_ms']/v['count']
result['native_timing']=stats
(dest/'result.json').write_text(json.dumps(result,indent=2)+'\n')
print(result['variant'],result['frames'],result['cpu_after_boot'],stats)
