"""Compare normal and sparse checkpoint files byte for byte and restore the complete optimizer state."""
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import statistics
import tempfile
import time
import torch
from checkpoint_bytes import BLOCK_BYTES,write_checkpoint_bytes
root=Path(__file__).resolve().parent
def equal(a,b):
    if isinstance(a,torch.Tensor):return a.shape==b.shape and a.dtype==b.dtype and torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(v,b[k]) for k,v in a.items())
    if isinstance(a,(list,tuple)):return type(a) is type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(source,dir,modes):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    cases=[b'',b'abc',bytes(BLOCK_BYTES*3),b'a'+bytes(BLOCK_BYTES*3-2)+b'b',bytes(BLOCK_BYTES*2)+b'last',b'a'*BLOCK_BYTES+bytes(BLOCK_BYTES)+b'b'*BLOCK_BYTES]
    with tempfile.TemporaryDirectory(dir=dir) as folder:
        path=Path(folder)/'latest.pt'
        for data in cases:
            with path.open('wb') as f, memoryview(data) as view:write_checkpoint_bytes(f,view)
            assert path.read_bytes()==data
        original=torch.load(source,mmap=True,map_location='cpu',weights_only=False);counts=[len(original['state']),len(original['opt']['state']),len(original['muon']['buf']),len(original['ema'])]
        assert counts==[163,124,38,162]
        events=[]
        with io.BytesIO() as snapshot:
            torch.save(original,snapshot)
            with snapshot.getbuffer() as data:
                expected=hashlib.sha256(data).hexdigest()
                for mode in modes:
                    handle=path.with_suffix('.tmp');start=time.monotonic()
                    with handle.open('wb') as stream:
                        if mode=='sparse':write_checkpoint_bytes(stream,data)
                        else:assert stream.write(data)==len(data)
                        encoded=time.monotonic()
                        stream.flush();os.fdatasync(stream.fileno())
                    os.replace(handle,path);end=time.monotonic()
                    assert digest(path)==expected and path.stat().st_size==len(data)
                    restored=torch.load(path,mmap=True,map_location='cpu',weights_only=False);assert equal(original,restored);del restored;gc.collect()
                    events.append(dict(mode=mode,write_s=encoded-start,synced_publish_s=end-start,allocated=path.stat().st_blocks*512,logical=path.stat().st_size))
                    path.unlink()
        return dict(version=original['version'],steps=original['total_steps'],counts=counts,source_sha=digest(source),stream_sha=expected,edge_cases=len(cases),rows=events,at=time.time())
if __name__=='__main__':
    import sys
    report=check(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:]);print(json.dumps(report))
