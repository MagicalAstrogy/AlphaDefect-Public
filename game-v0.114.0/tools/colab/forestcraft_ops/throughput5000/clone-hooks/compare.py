from probe_root import *
from sts2env.env import _Process
import numpy as np
def arrays(frame):
 return {k:v for k,v in vars(frame).items() if isinstance(v,np.ndarray)}
def diff(a,b):
 d={}
 for k,aa in arrays(a).items():
  bb=getattr(b,k)
  if aa.shape!=bb.shape:d[k]=[list(aa.shape),list(bb.shape)];continue
  idxs=np.argwhere(aa!=bb)
  if len(idxs): d[k]=[[*pos.tolist(),aa[tuple(pos)].item(),bb[tuple(pos)].item()] for pos in idxs[:12]]
 if a.extra!=b.extra:d['extra']=[str(a.extra)[:800],str(b.extra)[:800]]
 if a.labels!=b.labels:d['labels']=[a.labels,b.labels]
 return d
def compare():
 refs=[];r_={};full=[]
 for action in range(3):
  with (here/f'fresh-{action}.log').open('wb') as s:
   p=_Process(dll,s)
   try:y,h=request(p,{**base,'replay':hist,**branch,'first':action});refs.append(y);full.append(h)
   finally:p.close()
 with (here/'cloned-diff.log').open('wb') as s:
  p=_Process(dll,s)
  try:
   rr,_=request(p,{**base,'replay':hist,'snapshot':0})
   for j in range(6):
    act=j%3;y,h=request(p,{'op':'restore','slot':0,**branch,'first':act})
    r_[j]=dict(action=act,frame=h,fresh=full[act],difference=diff(refs[act],y),stuck=y.stuck)
    print(r_[j],flush=True)
  finally:p.close()
 (here/'matched-clone-frames.json').write_text(json.dumps(r_,indent=2))
if __name__=='__main__':compare()
