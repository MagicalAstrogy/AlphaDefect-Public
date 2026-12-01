"""Resumable, checksummed uploads to a campaign-owned worker working directory."""
import hashlib,shlex,subprocess,time
from pathlib import Path
def sha(p):
 with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def transfer_file(member,src,*,call,code,connection):
 assert Path(member).name==member;h=sha(src);size=src.stat().st_size
 for i in range(4):
  x=call('''
p=w/file;s=p.with_name(p.name+".part")
print(json.dumps(dict(done=p.is_file() and p.stat().st_size==size and sha(p)==digest,have=s.stat().st_size if s.exists() else 0,hash=sha(s) if s.exists() else None)))
''',file=member,digest=h,size=size)
  if x["done"]:return
  offset=x["have"];left=offset
  check=hashlib.sha256()
  with src.open("rb") as f:
   if 0<offset<=size:
    while left:
     chunk=f.read(min(left,1<<20));check.update(chunk);left-=len(chunk)
   if offset>size or check.hexdigest()!=x["hash"]:offset=0
   f.seek(offset)
   text=code(r'''
p=w/file;s=p.with_name(p.name+".part")
if offset:assert s.stat().st_size==offset and sha(s)==prior
with s.open("ab" if offset else "wb") as f:shutil.copyfileobj(sys.stdin.buffer,f,1<<20)
assert s.stat().st_size==size and sha(s)==digest;os.replace(s,p)
''',file=member,digest=h,size=size,offset=offset,prior=x["hash"])
   try:
    proc=subprocess.run(connection+[shlex.join(["python3","-c",text])],stdin=f,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=550)
    if not proc.returncode:return
   except subprocess.TimeoutExpired:pass
  time.sleep(3)
 raise RuntimeError("Collector upload failed hash verification for "+member)
