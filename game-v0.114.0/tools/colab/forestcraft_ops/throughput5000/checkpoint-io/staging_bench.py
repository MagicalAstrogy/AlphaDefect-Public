"""Compare synchronous serialization and complete in-memory captures of the same real policy checkpoint."""
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import statistics
import tempfile
import time

import torch

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

here=Path(__file__).resolve().parent
source=here.parent/'forest-training-mix/onpolicy-rate/initial.pt'
run=PROJECT_ROOT / "python/runs/forestcraft_colab"
report=run/'performance_5000/checkpoint-io/staging-bench.json'


def same(a,b):
    if isinstance(a,torch.Tensor):return a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,(list,tuple)):return type(a) is type(b) and len(a)==len(b) and all(same(v,w) for v,w in zip(a,b))
    return a==b


def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    blob=torch.load(source,map_location='cpu',mmap=True,weights_only=False)
    pin=json.loads((here.parent/'step-continuation/natural-limit.json').read_text());assert blob['version']==pin['version'] and blob['total_steps']==pin['steps']
    with source.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==pin['sha']
    rows=[]
    with tempfile.TemporaryDirectory(dir=here) as tmp:
        path=Path(tmp)/'latest.tmp';final=path.with_suffix('.pt')
        for interval,modes in enumerate((('disk','bytes','tmpfs'),('tmpfs','disk','bytes'),('bytes','tmpfs','disk'))):
            for mode in modes:
                start=time.monotonic();capture=None
                if mode=='disk':torch.save(blob,path)
                else:
                    with (io.BytesIO() if mode=='bytes' else tempfile.TemporaryFile(dir='/dev/shm')) as stage:
                        torch.save(blob,stage);stage.seek(0);capture=time.monotonic()-start
                        with path.open('wb') as f:
                            if mode=='bytes':f.write(stage.getbuffer())
                            else:shutil.copyfileobj(stage,f,4<<20)
                os.replace(path,final);finished=time.monotonic()
                check=torch.load(final,map_location='cpu',mmap=True,weights_only=False)
                assert same(blob,check);del check;gc.collect()
                rows.append(dict(iteration=interval+1,method=mode,capture_seconds=capture,atomic_complete_seconds=finished-start,
                                 bytes=final.stat().st_size,all_fields_equal=True))
                final.unlink()
    report.write_text(json.dumps(dict(initial=pin['sha'],version=pin['version'],model=len(blob['state']),adam=len(blob['opt']['state']),
        muon=len(blob['muon']['buf']),ema=len(blob['ema']),host='local CPU',rows=rows),indent=2)+'\n')

if __name__=='__main__':main()
