"""Compare host/device inference placement at the same total game concurrency."""
import importlib
import os
import sys
import time
from pathlib import Path

w=Path(__file__).resolve().parent
sys.path.insert(0,str(w))
scale=importlib.import_module("scale-learner")
combined=scale.combined
read, save=combined.read,combined.save

def main():
    import pynvml as nv
    assert Path("/proc/self/cgroup").read_text().strip()=="0::/"
    nv.nvmlInit()
    scale.wait_for_empty_gpu(nv.nvmlDeviceGetHandleByIndex(0))
    config=read(scale.b/"memory-update/train-config.json")
    profile=read(scale.b/"recovery/profile.json")
    meta=read(scale.b/"recovery/restored.json")["generation"]
    other=read(w/"scale-complete.json")["expanded"]
    shape=other["layout"]
    assert shape[0]==8 and shape[1]>=19
    env=dict(os.environ)
    env.update(profile["env"])
    env.update(TORCHINDUCTOR_CACHE_DIR=str(w/"inductor"),FORESTCRAFT_PILOT_CPU_RANKS="[6,7]",PYTHONUNBUFFERED="1")
    result=combined.point("hybrid",shape,600,config,meta,profile,env,minimum_warm_updates=16)
    bindings=[read(w/"hybrid/actor-devices"/f"rank-{r}.json") for r in range(8)]
    for r in bindings:
        expected = "cpu" if r["rank"] in (6,7) else "cuda"
        assert r["weight"] == r["tensor"] == r["requested"] == expected
        assert result["audited_valid_rows_by_rank"][str(r["rank"])] > 0
    save(w/"hybrid-complete.json",dict(point=result,devices=bindings,finished=time.time()))

if __name__=="__main__":
    try:
        main()
    except BaseException as exc:
        save(w/"hybrid-failure.json",dict(at=time.time(),error=type(exc).__name__,detail=str(exc)[-400:]))
        raise
