"""Find a decisive choice in independently reproduced training wins, then test it on new futures."""
import collections
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from pair_bank import here,t,lab,base,read,save,sha,release,image,game,dll
out=base.reports/"witness-choices";out.mkdir(exist_ok=True)
work=here/"witness-choices";work.mkdir(exist_ok=True)
os.environ.update(STS2_DOTNET=str(image/"dotnet/dotnet"),STS2_DLL=str(dll),STS2_GAME_DIR=str(game/"game/v0.114.0"),
                  STS2_VOCAB=str(game/"engine/catalog/vocab.txt"),STS2_NO_DOWNSIDE_RELICS=str(game/"engine/catalog/no_downside_relics.txt"),
                  DOTNET_TieredPGO="1",DOTNET_EnableWriteXorExecute="0",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
sys.path.insert(0,str(game/"python"))


def sources():
    banks=(("solver-practice","boss3-verified-training.jsonl"),("solver-practice-donors","boss3-donor-verified-training.jsonl"),
           ("solver-practice-chains","boss3-chain-verified-training.jsonl"))
    items={}
    for group,filename in banks:
        report=read(base.reports/group/"result.json")
        path=base.run/"solver"/filename
        assert report["labels_sha256"]==sha(path)
        extra={r["id"] for r in report["per_ticket"] if r["replayed"] and not r["greedy"]}
        split=base.reports/group/"split.json"
        if split.exists():
            split=read(split);assert extra<=set(split["training"]) and extra.isdisjoint(split["reserved"])
        items.update({r["id"]:r for l in path.open() if (r:=json.loads(l))["id"] in extra})
    assert len(items)==41
    meta=read(lab/"policy.json")
    d=dict(policy=meta,native=release["native"],all_ids=sorted(items),new_futures=12,
           eligible="Every verified non-greedy extra win in the three existing training-only banks. Use the same v20335 EMA combat policy as the alternative at every subsequent move.",
           source_choice="If the reference loses on the witnessed combat seed, bracket a losing prefix and a winning prefix by replay. Locate adjacent prefixes, then check both single choices with the reference continuation on the original seed.",
           validation="Compare those fixed choices on 12 independently reseeded, paired hidden futures, preserving known deck tops. Record changed legal options or incomplete continuations. These source-seed improvements alone do not establish generalization.")
    if (out/"design.json").exists():assert read(out/"design.json")==d
    else:save(out/"design.json",d)
    return items,d


def run():
    import numpy as np
    import torch
    from sts2env import Sts2Env
    from sts2env.protocol import parse
    from sts2rl.actor import MODE_COMBAT
    from sts2rl.config import TrainConfig
    from sts2rl.features import Ragged,collate_ragged
    from sts2rl.greedy import merged_argmax
    from sts2rl.model import PolicyValueNet,load_state
    items,d=sources()
    assert sha(dll)==d["native"] and sha(lab/"ema.pt")==d["policy"]["policy"]
    cfg=TrainConfig.from_args(["--config",str(image/release["config_member"])])
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    net=PolicyValueNet(cfg.model).eval()
    ck=torch.load(lab/"ema.pt",mmap=True,weights_only=False,map_location="cpu");load_state(net,ck["state"]);del ck

    def greedy(o):
        if o.num_actions==1:return 0
        ragged=Ragged.from_obs([o],np.array([MODE_COMBAT]))
        logits=net(collate_ragged(ragged).to("cpu"))[0][0,:o.num_actions].float()
        return merged_argmax(o,torch.softmax(logits,-1).numpy())

    def suffix(env,o):
        second=int(o.header[23])>=1
        for steps in range(cfg.max_steps_combat+1):
            if o.done or o.stuck or not o.num_actions or steps==cfg.max_steps_combat:
                return dict(win=bool(o.done and o.victory and not o.stuck and o.hp>0),finished=bool(o.done and not o.stuck),
                            stuck=bool(o.stuck),hp=int(o.hp),second=second,steps=steps)
            o=env.step(greedy(o));second|=int(o.header[23])>=1

    def check(env,item,tag):
        cert=item["id"];sp=item["spec"];actions=item["proof"];chain=bool(sp.get("next_encounter"))
        wins_at_reset=None
        def prefix(n):
            nonlocal wins_at_reset
            req=dict(op="reset",mode="combat",spec=sp,labels=True,obs_format=30,privileged=False,**cfg.cut_flags())
            env._proc.send(req);raw=env._proc.recv();o=parse(raw)
            wins_at_reset=o.combats_won
            for action in actions[:n]:
                assert not o.done and not o.stuck and 0<=action<o.num_actions
                env._proc.send(dict(op="step",action=action));raw=env._proc.recv();o=parse(raw)
            return o,raw
        def key(o):
            return [(int(c[0]),int(c[3]),o.labels[i]) for i,c in enumerate(o.cand_ints)]
        def arrays(o):
            # Header[12] is explicitly a process-lifetime event count in UiFlows. Compare
            # the exact number of real victories since this combat reset, including boss one.
            header=o.header.copy()
            assert wins_at_reset is not None and int(header[12])>=wins_at_reset
            header[12]-=wins_at_reset
            return {"header":header,"tokens":o.tok_ints,"features":o.tok_feats,"privileged":o.tok_priv,
                    "candidates":o.cand_ints,"candidate_features":o.cand_feats}
        def digest_frame(o):
            return {k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in arrays(o).items()}
        def reset_at_prefix(n,seed=None):
            start,_=prefix(0)
            assert not start.done and not start.stuck and int(start.header[23])==0 and start.in_combat
            req=dict(op="reset",mode="combat",spec=sp,labels=True,obs_format=30,privileged=False,replay=actions[:n],**cfg.cut_flags())
            if seed is not None:req.update(reseed=seed,keep_top=True)
            env._proc.send(req)
            return parse(env._proc.recv())
        source,_=prefix(len(actions))
        assert source.done and source.victory and int(source.hp)==item["end_hp"] and not source.stuck
        ref=suffix(env,prefix(0)[0])
        info=dict(id=cert,encounter=sp["encounter"],chain=chain,reference=ref)
        if ref["win"] or not ref["finished"]:return info
        lo,hi=0,len(actions)
        while hi-lo>1:
            mid=(lo+hi)//2
            r=suffix(env,prefix(mid)[0])
            if not r["finished"]:return dict(info,incomplete_prefix=mid)
            if r["win"]:hi=mid
            else:lo=mid
        o,raw=prefix(lo);a=greedy(o);b=actions[lo];keys=key(o);assert a!=b
        initial_header=arrays(o)["header"].copy()
        original_count=o.combats_won
        fs=digest_frame(o)
        def act(env,o,index):
            assert key(o)==keys
            ans=suffix(env,env.step(index))
            assert not chain or not ans["win"] or ans["second"]
            return ans
        orig=[act(env,prefix(lo)[0],action) for action in (a,b)]
        assert all(r["finished"] for r in orig) and not orig[0]["win"] and orig[1]["win"]
        o,raw=prefix(lo)
        manual_header=arrays(o)["header"].copy()
        direct=reset_at_prefix(lo)
        if key(direct)!=keys or digest_frame(direct)!=fs:
            return dict(info,prefix_replay_mismatch=lo,candidate_order_equal=key(direct)==keys,
                        mismatched_fields=[k for k,v in digest_frame(direct).items() if v!=fs[k]],
                        header_differences=[[int(k),int(initial_header[k]),int(arrays(direct)["header"][k]),int(manual_header[k])]
                                            for k in np.flatnonzero((initial_header!=arrays(direct)["header"])|(initial_header!=manual_header))])
        # Each counterfactual starts from the original combat spec and tape.
        # Reusing a mutable heap after a different branch would invalidate this comparison.
        results=[]
        for i in range(d["new_futures"]):
            seed=int.from_bytes(hashlib.sha256(f"FOREST-ACTION-VALID-{tag}-{i}".encode()).digest()[:4],"little")
            trial=[]
            root_hash=None
            for a_ in (a,b):
                unseen=reset_at_prefix(lo,seed)
                if key(unseen)!=keys:
                    break
                if root_hash is None:root_hash=digest_frame(unseen)
                else:assert root_hash==digest_frame(unseen)
                trial.append(act(env,unseen,a_))
            results.append(dict(seed=seed,outcomes=trial))
        restored,raw=prefix(lo)
        assert key(restored)==keys and digest_frame(restored)==fs
        path=work/(cert+".frame");path.write_bytes(raw)
        return dict(info,prefix=lo,reference_action=a,witness_action=b,reference_label=keys[a],witness_label=keys[b],
                    frame=sha(path),source_lifetime_wins=original_count,source_episode_wins=int(initial_header[12]),
                    native_original=orig,new_futures=results)

    with torch.inference_mode():
        for tag,(cert,item) in enumerate(sorted(items.items())):
            dest=work/(cert+".json")
            if dest.exists():continue
            with Sts2Env(dll,labels=True) as env:rec=check(env,item,tag)
            save(dest,rec)
            if (tag+1)%8==0:print(tag+1,"of",len(items),"training cases",flush=True)
    cases=[read(work/(cert+".json")) for cert in sorted(items)]
    chosen=[r for r in cases if "prefix" in r]
    total=collections.Counter();root_delta=[]
    for case in chosen:
        valid=[]
        for trial in case["new_futures"]:
            rr=trial["outcomes"]
            if len(rr)!=2 or not all(r["finished"] for r in rr):
                total["incomplete"]+=1;continue
            x,y=map(lambda v:int(v["win"]),rr)
            total.update(dict(futures=1,reference=x,witness=y,gained=(1-x)*y,lost=x*(1-y)))
            valid.append(y-x)
        if len(valid)==d["new_futures"]:root_delta.append(float(np.mean(valid)))
    interval=None if not root_delta else np.quantile(np.random.default_rng(115033).choice(root_delta,(5000,len(root_delta))).mean(axis=1),[.025,.975]).tolist()
    save(out/"result.json",dict(design=sha(out/"design.json"),cases=len(cases),source_reference_wins=sum(x["reference"]["win"] for x in cases),
                               original_exact_one_choice_improvements=len(chosen),paired_new_futures=total,complete_roots=len(root_delta),
                               root_bootstrap_95=interval,source_records={r["id"]:sha(work/(r["id"]+".json")) for r in cases},at=time.time()))


if __name__=="__main__":
    sources()
    # Replace the finished single-world Act-start study in its desktop memory allowance.
    while not (base.reports/"act-training-starts/result.json").exists() or int(next(
        line for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:")).split()[1]) < 1800*1024:
        time.sleep(15)
    with (here/"native-study-slot.lock").open("a") as slot:
        fcntl.flock(slot,fcntl.LOCK_EX);run()
