"""Evaluate a small combat-policy update from real paired action outcomes on independent native games."""
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tarfile
import time

here=Path(__file__).resolve().parent
t=here.parent
sys.path.insert(0,str(t/"arrow-release"))
from package_arrow import run,read,save,sha,tree
lab=here/"preference-fit";lab.mkdir(exist_ok=True)
out=run/"performance_5000/learning-diagnostics/witness-preference";out.mkdir(exist_ok=True)
spec=read(t/"arrow-release/g4-release.json");image=tree("g4",spec);game=image/"game-v0.114.0"
dll=game/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
origin=read(t/"arrow-release/g4-cold-restore.json")
ck=dict(version=origin["version"],steps=origin["steps"],sha=origin["checkpoint"],runtime=origin["archive"])
assert ck["runtime"]==spec["bundle"] and sha(dll)==spec["native"]
split_path=out.parent/"solver-practice-chains/split.json"
corpus=t/"corpus/parity-corpus.pkl"


def plan():
    split=read(split_path)
    plan=dict(checkpoint=ck,native=spec["native"],ascension=10,archetypes=read(image/spec["config_member"])["active_archetypes"],
              weights="ema",corpus=sha(corpus),source_design=sha(out.parent/"witness-choices/design.json"),
              fit="All training-only matched actions with at least eight complete independently reseeded futures and at least one discordant win. Regress the paired log odds with one pseudo-win on each side. Change only the last combat scoring linear weight.",
              regularizer="Ridge scale equals the median squared pair feature difference. Limit mean forward KL to 0.005 on the first 512 variable-choice combat observations from the frozen actor corpus.",
              seeds=[f"FOREST-WITNESS-FIT-FULL-{k:03d}" for k in range(64)],boss_seeds={},
              eligible=sorted(split["reserved"]),pair_seeds={k:[f"FOREST-WITNESS-FIT-{k}-{i}" for i in range(3)] for k in sorted(split["reserved"])},
              split=sha(split_path),comparison="Both arms use the same checkpoint and native simulator. Hold all 18 reserved decks outside fitting and test the full policy with merged greedy choices.")
    f=out/"design.json"
    if f.exists():assert read(f)==plan
    else:save(f,plan)
    for arm in ("base","fit"):
        dst=lab/(arm+".pt")
        if not dst.exists():
            if (lab/"base.pt").exists():os.link(lab/"base.pt",dst)
            else:
                raw=t/"arrow-release/restore-kit/state.tar";assert sha(raw)==origin["state_sha256"]
                tmp=dst.with_suffix(".new")
                with tarfile.open(raw) as a,a.extractfile("runs/forestcraft/latest.pt") as src,tmp.open("wb") as f:
                    shutil.copyfileobj(src,f,4<<20)
                assert sha(tmp)==ck["sha"];tmp.replace(dst)
        assert sha(dst)==ck["sha"]
        save(lab/(arm+".json"),ck)
    return plan


def environment():
    os.environ.update(STS2_DOTNET=str(image/"dotnet/dotnet"),STS2_DLL=str(dll),STS2_GAME_DIR=str(game/"game/v0.114.0"),
                      STS2_VOCAB=str(game/"engine/catalog/vocab.txt"),STS2_NO_DOWNSIDE_RELICS=str(game/"engine/catalog/no_downside_relics.txt"),
                      DOTNET_EnableWriteXorExecute="0",DOTNET_TieredPGO="1",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    sys.path.insert(0,str(game/"python"))


def fit():
    import numpy as np
    import torch
    from sts2env.protocol import parse
    from sts2rl.actor import MODE_COMBAT
    from sts2rl.config import TrainConfig
    from sts2rl.features import Ragged,collate_ragged,macro_rows
    from sts2rl.greedy import equivalence_classes
    from sts2rl.model import PolicyValueNet,load_state
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    cfg=TrainConfig.from_args(["--config",str(image/spec["config_member"])])
    net=PolicyValueNet(cfg.model).eval();params=torch.load(lab/"base.pt",mmap=True,map_location="cpu",weights_only=False)
    assert params["version"]==ck["version"] and len(params["ema"])==162 and not cfg.model.future_head and not cfg.model.recycle
    load_state(net,{k:params["ema"].get(k,v).to(v.dtype) for k,v in params["state"].items()});del params
    head=net.cand_mlp[-1];buf=[]
    handle=head.register_forward_pre_hook(lambda layer,args:buf.append(args[0].detach().numpy().copy()))
    def features(r):
        buf.clear()
        with torch.inference_mode():z=net(collate_ragged(r).to("cpu"))[0].numpy().copy()
        h=np.concatenate(buf);lo=0;rows=[]
        for i,length in enumerate(np.diff(r.cand_off)):
            v=h[lo:lo+length];lo+=length
            a=z[i,:length]
            assert np.allclose((v@head.weight.detach().numpy().T).ravel()+head.bias.item(),a,atol=.0001,rtol=.0001)
            rows.append((v.astype(np.float64),a.astype(np.float64)))
        assert lo==len(h)
        return rows
    def probs(x):
        v=np.exp(x-np.max(x));return v/v.sum()
    refs=read(out.parent/"witness-choices/result.json");cases=[]
    for k,hsh in sorted(refs["source_records"].items()):
        d=here/"witness-choices";source=d/(k+".json");assert sha(source)==hsh
        s=read(source)
        if "prefix" not in s:continue
        ab=[v["outcomes"] for v in s["new_futures"] if len(v["outcomes"])==2 and all(q["finished"] and not q["stuck"] for q in v["outcomes"])]
        gain=sum(b["win"] and not a["win"] for a,b in ab);loss=sum(a["win"] and not b["win"] for a,b in ab)
        if len(ab)<8 or gain+loss==0:continue
        path=d/(k+".frame");assert sha(path)==s["frame"]
        obs=parse(path.read_bytes());classes=np.array(equivalence_classes(obs))
        h,z=features(Ragged.from_obs([obs],np.array([MODE_COMBAT])))[0]
        a,b=map(lambda i:classes==classes[i],(s["reference_action"],s["witness_action"]))
        if np.array_equal(a,b):continue
        p=probs(z);margin=np.log(p[b].sum()/p[a].sum())
        delta=probs(z[b])@h[b]-probs(z[a])@h[a]
        cases.append((k,gain,loss,margin,delta))
    assert len(cases)>1
    x=np.stack([q[-1] for q in cases]);y=np.array([np.log((1+g)/(1+l))-m for _,g,l,m,_ in cases])
    gram=x@x.T;ridge=float(np.median(np.diag(gram)));assert ridge>0
    diff=x.T@np.linalg.solve(gram+ridge*np.eye(len(x)),y)
    with corpus.open("rb") as f:r=pickle.load(f)["data"]
    ids=np.flatnonzero((~macro_rows(r.header,r.modes()))&(np.diff(r.cand_off)>1))[:512]
    assert len(ids)==512
    ordin=[]
    for i in range(0,len(ids),16):ordin.extend(features(r.select(ids[i:i+16])))
    handle.remove()
    def measure(scale):
        vals=[];changed=0
        for h,z in ordin:
            a=probs(z);q=z+(h@diff)*scale;b=probs(q)
            vals.append(a@(np.log(a)-np.log(b)));changed+=int(z.argmax()!=q.argmax())
        return float(np.mean(vals)),changed
    lower,upper=0.,1.
    if measure(upper)[0]>.005:
        for _ in range(22):
            mid=(lower+upper)/2
            if measure(mid)[0]>.005:upper=mid
            else:lower=mid
        scale=lower
    else:scale=upper
    kl,changed=measure(scale);assert 0<=kl<=.005001
    # Verify the fitted parameter through the ordinary forward call on previously used native input.
    h,z=ordin[0];new=(diff*scale).astype(np.float32)
    with torch.no_grad():head.weight.add_(torch.from_numpy(new[None,:]))
    actual=net(collate_ragged(r.select(ids[:1])).to("cpu"))[0][0,:len(z)].detach().numpy()
    assert np.allclose(actual,z+h@new,atol=.0002,rtol=.0002)
    np.save(lab/"delta.npy",new,allow_pickle=False)
    save(out/"fit.json",dict(checkpoint=ck,native=spec["native"],source=sha(out.parent/"witness-choices/result.json"),
         fitted_parameter="cand_mlp.2.weight",coefficients=len(new),scale=scale,ridge=ridge,l2=float(np.linalg.norm(new)),
         anchor_rows=len(ordin),anchor_forward_kl=kl,anchor_changed_raw_argmax=changed,delta_sha=sha(lab/"delta.npy"),
         cases=[dict(id=k,gained=g,lost=l,initial_margin=m,linearized_change=float(v@new)) for k,g,l,m,v in cases]))


def exam(arm,task):
    import numpy as np
    import torch
    d=read(out/"design.json");assert sha(lab/(arm+".pt"))==ck["sha"]
    def update(model):
        delta=lab/"delta.npy";assert sha(delta)==read(out/"fit.json")["delta_sha"]
        with torch.no_grad():model.cand_mlp[-1].weight.add_(torch.from_numpy(np.load(delta,allow_pickle=False)[None,:]))
    prep=update if arm=="fit" else None
    folder=out/task;folder.mkdir(exist_ok=True);save(folder/"design.json",d)
    if task=="pairs":
        import heldout_pairs
        source=run/"solver/act3-chain-training-tickets.json.gz"
        assert sha(source)==read(split_path)["source"] and set(read(split_path)["training"]).isdisjoint(d["eligible"])
        bank={v["id"]:v["spec"] for v in json.loads(gzip.decompress(source.read_bytes())) if v["id"] in d["eligible"]}
        assert len(bank)==18 and not bank.keys()&{r["id"] for r in read(out/"fit.json")["cases"]}
        heldout_pairs.assess(arm,dict(d,seeds=d["pair_seeds"],versions={arm:ck}),bank,out=folder,quality=lab,img=image,release=spec,dll=dll,prepare_model=prep)
    else:
        sys.path.insert(0,str(t/"macro-cuts"));import quality
        quality.examine(arm,d,lab=lab,report=folder,spec=spec,prepare_model=prep)


def summary():
    import numpy as np
    results={}
    for task,kind,expected in (("pairs","fights",54),("runs","runs",64)):
        group=out/task
        l,r=[{z["seed"]:z for line in (group/(arm+"-"+kind+".jsonl")).open() if (z:=json.loads(line))} for arm in ("base","fit")]
        assert len(l)==expected and l.keys()==r.keys()
        roots={}
        for k in sorted(l):roots.setdefault(l[k].get("id",k),[]).append(int(r[k]["win"])-int(l[k]["win"]))
        vals=[np.mean(v) for v in roots.values()]
        boot=np.random.default_rng(731027).choice(vals,(5000,len(vals))).mean(1)
        results[task]=dict(count=len(l),source_worlds=len(vals),wins=[sum(v["win"] for v in z.values()) for z in (l,r)],
              gained=sum(r[k]["win"] and not l[k]["win"] for k in l),lost=sum(l[k]["win"] and not r[k]["win"] for k in l),
              stuck=[sum(v["stuck"] for v in z.values()) for z in (l,r)],change=float(np.mean(vals)),paired_root_bootstrap_95=np.quantile(boot,[.025,.975]).tolist())
    save(out/"result.json",dict(design=sha(out/"design.json"),fit=sha(out/"fit.json"),results=results,at=time.time()))


def main():
    if len(sys.argv)>1:
        environment()
        if len(sys.argv)==2 and sys.argv[1]=="fit":fit()
        else:exam(sys.argv[1],sys.argv[2])
        return
    plan()
    while not (out.parent/"witness-choices/result.json").exists():
        if read(run/"archetypes_state.json")["mastered"]:return
        time.sleep(18)
    with (here/"native-study-slot.lock").open("a") as slot:
        fcntl.flock(slot,fcntl.LOCK_EX)
        if not (out/"fit.json").exists():subprocess.run([sys.executable,"-u",__file__,"fit"],check=True)
        for task in ("pairs","runs"):
            for arm in ("base","fit"):
                if not (out/task/(arm+".json")).exists():subprocess.run([sys.executable,"-u",__file__,arm,task],check=True)
        summary()


if __name__=="__main__":main()
