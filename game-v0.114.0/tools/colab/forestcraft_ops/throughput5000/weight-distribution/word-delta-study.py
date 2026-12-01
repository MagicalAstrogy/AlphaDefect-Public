"""Measure reversible word prediction on the same real actor files used by the transport study."""
from pathlib import Path
import contextlib,hashlib,json,os,resource,statistics,tempfile,time
import numpy as np
from backports import zstd

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

root=Path(__file__).resolve().parent
out=PROJECT_ROOT / "python/runs/forestcraft_colab/performance_5000/weight-distribution"
def handled(data,prior,older,gap,prior_gap,mode,inverse):
 n=len(data)//4;s=n*4
 if inverse:
  x=np.frombuffer(data[:s],dtype=np.uint8).reshape((4,n)).T.copy().view("<u4").ravel()
 else:x=np.frombuffer(data[:s],dtype="<u4")
 b=np.frombuffer(prior[:s],dtype="<u4")
 if mode=="xor":
  y=x^b
 else:
  pred=b
  if older is not None and mode.startswith("predict"):
   other=np.frombuffer(older[:s],dtype="<u4")
   step=(b-other).view("<i4")
   # Truncation only changes the predictor. The encoded residual restores every source bit.
   k=gap if mode=="predict" else min(gap,prior_gap)
   shift=(step.astype(np.int64)*k//prior_gap).astype("<u4")
   pred=b+shift
  if inverse:
   y=pred+((x>>1)^(-(x&1)))
  else:
   residual=x-pred;y=(residual<<1) ^ (-(residual>>31))
 tail=bytes(a^z for a,z in zip(data[s:],prior[s:]))
 return (y.tobytes() if inverse else y.view('u1').reshape(-1,4).T.copy().tobytes())+tail
def case(a,b,c,mode):
 path=lambda v:root/'corpus'/f'{v}.pt'
 with tempfile.TemporaryFile() as wire,contextlib.ExitStack() as stack:
  last=path(c);size=last.stat().st_size;assert size==path(b).stat().st_size
  new=stack.enter_context(last.open('rb'));prior=stack.enter_context(path(b).open('rb'));older=stack.enter_context(path(a).open('rb')) if a is not None and mode.startswith('predict') else None
  z=zstd.ZstdCompressor(level=1);start=time.perf_counter();cpu=time.process_time()
  chunk=256<<10
  while raw:=new.read(chunk):
   old=prior.read(len(raw));third=older.read(len(raw)) if older else None
   wire.write(z.compress(handled(raw,old,third,c-b,b-a if a else 1,mode,False)))
  wire.write(z.flush());size_enc=wire.tell();enc=time.perf_counter()-start;enc_cpu=time.process_time()-cpu
  dec=zstd.ZstdDecompressor();prior.seek(0);wire.seek(0)
  if older:older.seek(0)
  crc=hashlib.sha256();decoded=0;pending=bytearray();start=time.perf_counter();cpu=time.process_time()
  while block:=wire.read(128<<10):
   pending.extend(dec.decompress(block))
   while decoded<size and len(pending)>=min(chunk,size-decoded):
    length=min(chunk,size-decoded);part=bytes(pending[:length]);del pending[:length]
    crc.update(handled(part,prior.read(length),older.read(length) if older else None,c-b,b-a if a else 1,mode,True));decoded+=length
  assert dec.eof and decoded==size and not pending
  d_wall=time.perf_counter()-start;d_cpu=time.process_time()-cpu
  with last.open('rb') as f:expected=hashlib.file_digest(f,"sha256").hexdigest()
  assert crc.hexdigest()==expected
 return dict(prior2=a,base=b,target=c,bytes=size_enc,encode_s=enc,encode_cpu=enc_cpu,decode_s=d_wall,decode_cpu=d_cpu,sha256=expected)
def main():
 cases=[(None,3535,3536),(3535,3536,3537),(3537,3538,3539),(3562,3563,3564),(3565,3566,3567),(3567,3568,3569),(3535,3544,3554),(3544,3554,3569),(None,3562,3569)]
 reports={}
 for m in ("xor","subtract","predict","predict-limited"):
  rows=[case(*q,m) for q in cases]
  reports[m]=dict(rows=rows,mean_mb=statistics.mean(r["bytes"] for r in rows)/1e6,
    mean_encode=statistics.mean(r["encode_s"] for r in rows),mean_decode=statistics.mean(r["decode_s"] for r in rows))
  print(m,reports[m]["mean_mb"],reports[m]["mean_encode"],reports[m]["mean_decode"],flush=True)
 result=dict(cases=len(cases),modes=reports,block_bytes=256<<10,all_sha_verified=True,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,time=time.time())
 temp=out/"word-delta-comparison.tmp";temp.write_text(json.dumps(result,indent=2));os.replace(temp,out/"word-delta-comparison.json")
if __name__=="__main__":main()
