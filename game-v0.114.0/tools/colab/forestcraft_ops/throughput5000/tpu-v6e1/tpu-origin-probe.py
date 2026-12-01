"""Verify one real G4 weight update through the existing two SSH forwards without modifying the active sampler."""
import hashlib,json,os,socket,sys,tempfile,time
from pathlib import Path
w=Path("/content/sv_rl/tpu-v6e1");b=w.parent
sys.path.insert(0,str(w/"release/game-v0.114.0/python"))
import torch
from sts2rl.bridge import _install_zstd_weights,_recv_exact
from sts2rl.weight_delta import MAX_SIZE,REQUEST,RESPONSE
def sha(path):
 with path.open("rb") as f:return hashlib.file_digest(f,"sha256")
def main():
 torch.set_num_threads(1);live=Path("/dev/shm/sts2rl_remote.pt")
 token=bytes.fromhex((b/".bridge-token").read_text().strip());rows=[]
 for port in (47326,47321,47326):
  with tempfile.TemporaryDirectory(dir=live.parent) as directory:
   file=Path(directory)/"copy.pt";os.link(live,file)
   saved=torch.load(file,map_location="cpu",weights_only=True,mmap=True);base=saved["version"];del saved
   h=sha(file).digest();start=time.time()
   with socket.create_connection(("127.0.0.1",port),timeout=12) as conn:
    conn.settimeout(60);conn.sendall(token+b"Z"+REQUEST.pack(base,h));v,delta,size,n,digest=RESPONSE.unpack(_recv_exact(conn,RESPONSE.size))
    assert v>=0 and 0<size<=MAX_SIZE and 0<n<=MAX_SIZE;header=time.time()
    _install_zstd_weights(conn,file,size,n,digest,delta)
   finish=time.time();ck=torch.load(file,map_location="cpu",weights_only=True,mmap=True)
   assert ck["version"]==v and "state" in ck and sha(file).digest()==digest
   rows.append(dict(port=port,base=base,version=v,sha256=digest.hex(),delta=bool(delta),wire=n,size=size,start=start,header=header,finish=finish))
 (w/"origin-body-canary.json").write_text(json.dumps(rows,indent=2))
if __name__=="__main__":main()
