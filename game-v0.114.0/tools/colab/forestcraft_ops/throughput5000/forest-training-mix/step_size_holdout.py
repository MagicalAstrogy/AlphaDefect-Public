"""Compare the same native PPO update against independent on-policy legal actions."""
import collections
import json
import math
import time
import numpy as np
from step_size import (study,out,initial,setup,read,save,sha,decode_frame,torch,TrainConfig,run,PolicyValueNet,load_state,
                       collate_ragged)
from sts2env import Obs
from sts2rl.greedy import merged_argmax


def outputs(checkpoint,cohort):
    cfg=TrainConfig.from_args(["--config",str(run/"config.json")])
    net=PolicyValueNet(cfg.model).eval()
    ck=torch.load(checkpoint,mmap=True,map_location="cpu",weights_only=False)
    load_state(net,ck["state"]);del ck
    predictions=[]
    with torch.inference_mode():
        for f in cohort["files"]:
            path=study/"holdout"/f["file"];body=path.read_bytes()
            assert sha(path)==f["sha"]
            _,_,traj=decode_frame(body);rg=traj["ragged"]
            for begin in range(0,len(rg),16):
                selected=np.arange(begin,min(begin+16,len(rg)))
                subset=rg.select(selected);logits,values=net(collate_ragged(subset).to("cpu"))
                lps=torch.log_softmax(logits.float(),-1).numpy()
                for j,i in enumerate(selected):
                    ta,tb=rg.tok_off[i:i+2];ca,cb=rg.cand_off[i:i+2]
                    obs=Obs(rg.header[i],rg.tok_ints[ta:tb],rg.tok_feats[ta:tb],rg.tok_priv[ta:tb],
                            rg.cand_ints[ca:cb],rg.cand_feats[ca:cb])
                    lp=lps[j,:cb-ca].copy()
                    assert np.isfinite(lp).all()
                    predictions.append((lp,merged_argmax(obs,np.exp(lp)),float(values[j]),bool(traj["macro"][i]),
                                        abs(float(lp[traj["actions"][i]])-float(traj["logp"][i]))))
    assert len(predictions)==cohort["rows"]
    return predictions


def metrics(old,new):
    groups=collections.defaultdict(list)
    for a,b in zip(old,new,strict=True):
        lp,chosen,value,macro,_=a;newlp,best,nextvalue,macro2,_=b
        assert lp.shape==newlp.shape and macro==macro2
        if len(lp)<2:continue
        groups["macro" if macro else "combat"].append((float(np.sum(np.exp(lp)*(lp-newlp))),
            chosen!=best,abs(value-nextvalue),float(.5*np.abs(np.exp(lp)-np.exp(newlp)).sum())))
    return {k:dict(decisions=len(v),reference_to_updated_kl=float(np.mean([z[0] for z in v])),
                   merged_greedy_change_fraction=float(np.mean([z[1] for z in v])),
                   mean_absolute_value_change=float(np.mean([z[2] for z in v])),
                   mean_total_variation=float(np.mean([z[3] for z in v]))) for k,v in groups.items()}


def main():
    design=setup();torch.set_num_threads(2);torch.set_num_interop_threads(1)
    cohort=read(study/"holdout/cohort.json")
    assert cohort["version"]==design["version"] and cohort["seed"]!=read(study/"train/cohort.json")["seed"]
    old=outputs(initial,cohort);errors=[x[-1] for x in old]
    assert np.quantile(errors,.999)<.002
    result={}
    for name in ("original","reduced"):
        proof=read(out/("step-size-"+name+".json"))
        checkpoint=study/(name+"-replay")/"latest.pt"
        assert proof["after"]==sha(checkpoint) and proof["before"]==design["sha"] and proof["cohort"]==sha(study/"train/cohort.json")
        new=outputs(checkpoint,cohort)
        result[name]=dict(used=proof["used"],epochs=proof["epochs"],learning_rate=proof["lr_now"],
                          training_kl=proof["approx_kl"],training_clip_fraction=proof["clip_frac"],heldout=metrics(old,new))
    assert result["original"]["used"]==result["reduced"]["used"]
    save(out/"step-size-comparison.json",dict(reference=design["sha"],cohort=sha(study/"train/cohort.json"),
         holdout=sha(study/"holdout/cohort.json"),holdout_rows=len(old),p999_collector_logp_error=float(np.quantile(errors,.999)),
         results=result,applied_to_online_learner=False,time=time.time()))


if __name__=="__main__":main()
