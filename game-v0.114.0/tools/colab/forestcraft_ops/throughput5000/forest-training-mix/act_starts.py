"""Exercise native Forestcraft ActStart training on held-out, unmodified player states."""
from late_fights import *
from sts2rl import evaluator
from sts2rl.archetypes import matching_snapshots
from sts2env import Sts2Env

def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    cfg=TrainConfig.from_args(["--config",str(run/"config.json")])
    ck=torch.load(work/"late-fights-weights.pt",mmap=True,weights_only=False,map_location="cpu")
    net=PolicyValueNet(cfg.model).eval()
    load_state(net,{n:ck["ema"].get(n,x).to(x.dtype) for n,x in ck["state"].items()});version=ck["version"];del ck
    arch=list(FORESTCRAFT_INITIAL_4);archive=work/"late-acts.json"
    caps={"run":cfg.max_steps_run}
    if cfg.max_steps_fight:caps["fight"]=cfg.max_steps_fight
    def request(seed,tag,ast=None):
        req=dict(mode="run",character=cfg.character,ascension=10,seed=seed,tag=tag,archetypes=arch,
                 snapshots=True,route_summary=cfg.route_summary,**cfg.cut_flags(evaluating=True))
        if ast:req["act_start"]=ast
        if cfg.manual_gold_start is not None and version>=cfg.manual_gold_start+cfg.manual_gold_span:req["auto_gold"]=False
        return req,MODE_RUN,"run"
    if not archive.exists():
        # Use known reachable states to test both act resets. This is a conditional practice sample.
        chosen=[r for r in rows(out/"late-fights-runs.jsonl") if "boss3" in r][:10]
        requests=[request(r["seed"],r["tag"]) for r in chosen];seeds={};stamps={}
        vector=evaluator.VecEnv
        class Capture(vector):
            def send(self,i,req):
                if req.get("op")=="reset":seeds[i]=req["seed"]
                return super().send(i,req)
            def recv_ready(self,timeout=None):
                replies=super().recv_ready(timeout)
                for i,o in replies:
                    extra=getattr(o,"extra",None) or {};ast=extra.get("act_start")
                    if ast and ast.get("Act") in (1,2):
                        assert set(snapshot_archetypes(ast["Player"]))==set(arch)
                        stamps[seeds[i],ast["Act"]]=ast
                return replies
        evaluator.VecEnv=Capture
        try:
            it=iter(requests)
            with torch.inference_mode():play(net,"cpu",lambda:next(it,None),2,threading.Event(),caps=caps,version=version,policy={"merge":True},time_cap=cfg.eval_time_cap)
        finally:evaluator.VecEnv=vector
        assert len(stamps)==2*len(chosen)
        save(archive,[dict(seed=s,act=a,state=ast) for (s,a),ast in sorted(stamps.items())])
    specs=load(archive);groups={}
    with Sts2Env() as e:
        for idx,row in enumerate(specs):
            ast=row["state"];raw=ast["Player"];raw=json.loads(raw) if isinstance(raw,str) else raw
            obs=e.reset_run(cfg.character,10,f"FOREST-LATE-RESTART-{idx:03d}",archetypes=arch,act_start=ast)
            actual=json.loads(e.player()["snapshot"]);field=actual["archetype_run_data"]
            assert field==raw["archetype_run_data"] and int(obs.act)==row["act"] and not obs.stuck and obs.num_actions>0
            groups.setdefault(row["act"],[]).append(dict(state=ast,_archetypes=snapshot_archetypes(actual)))
    assert all(len(matching_snapshots(items,arch,"_archetypes"))==len(items) for items in groups.values())
    record_file=out/"act-start-practice.jsonl";previous=rows(record_file);remaining={r["tag"] for r in previous}
    tasks=[request(f"FOREST-LATE-RESTART-{j:03d}",j,row["state"]) for j,row in enumerate(specs)]
    it=iter(x for x in tasks if x[0]["tag"] not in remaining)
    def receive(r):
        start=specs[r["tag"]]["act"]
        append(record_file,dict(tag=r["tag"],start_act=start,seed=r["seed"],floor=r["floor"],win=r["win"],stuck=r["stuck"],finished=r["finished"]))
    with torch.inference_mode():
        play(net,"cpu",lambda:next(it,None),1,threading.Event(),caps=caps,version=version,
             policy=dict(temp=1,explore=cfg.explore_probs,seed=153706),time_cap=cfg.eval_time_cap,on_result=receive)
    result=rows(record_file);assert len({r["tag"] for r in result})==len(specs)==len(result)
    stats={a:dict(starts=len(items),wins=sum(r["win"] for r in result if r["start_act"]==a),
              stuck=sum(r["stuck"] for r in result if r["start_act"]==a)) for a,items in groups.items()}
    save(out/"act-start-validation.json",dict(version=version,native=native["native"],resolved_pools_preserved=len(specs),by_act=stats,at=time.time()))
    print("Restored native act starts",stats,flush=True)
if __name__=="__main__":main()
