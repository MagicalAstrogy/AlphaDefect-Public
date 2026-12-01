"""Compare real actor lesson exposure at an equal decision count, using the same frozen weights and initial native snapshots."""
import collections,inspect,sys
from late_fights import *
from sts2rl import actor

BUDGET=32768
SEED=17073
LATE=dict(run_start_probs=[.7,.15,.15],boss_act_probs=[.3,.45,.25],second_boss_share=.3,boss_chain_share=.45)

class Intake:
    def __init__(self,stop,arm):
        self.stop=stop;self.arm=arm;self.received=0;self.events=collections.Counter();self.acts=collections.Counter();self.run_starts=collections.Counter();self.stuck=0
        self.began=time.monotonic();self.error=None
    def put(self,value,timeout=None):
        kind,_,q=value
        if kind=="error":
            self.error=str(q);self.stop.set();return
        if kind!="traj" or self.received>=BUDGET:return
        take=min(q["len"],BUDGET-self.received)
        hd=q["ragged"].header[:take];context="run" if q["mode"]==MODE_RUN else "practice"
        self.acts.update(f"{context}-act{int(a)+1}" for a in hd[:,6])
        assert all(v==8810 for v in q["vers"][:take])
        if context=="practice" and q.get("slot")=="boss" and int(q.get("act",-1))==2:
            self.events["final_boss_decisions"]+=take
            if q.get("chain"):self.events["chain_decisions"]+=take
            if q.get("second"):self.events["second_boss_decisions"]+=take
        self.received+=take
        if take==q["len"] and not q.get("segment"):
            self.stuck+=int(bool(q.get("stuck")))
            self.events[context+"_completed"]+=1;self.events[context+"_won"]+=int(q.get("win",False))
            if context=="run":self.run_starts[str(q.get("start_act",0))]+=1
            if q.get("chain"):
                self.events["chains_completed"]+=1;self.events["chains_reached_second"]+=int(q.get("chain_reached",False))
                self.events["chains_won"]+=int(q.get("win",False))
        if self.received==BUDGET:self.stop.set()
    def cancel_join_thread(self):pass

def one(arm):
    checkpoint=work/"late-fights-weights.pt";study=work/"lesson-intake";study.mkdir(exist_ok=True);folder=study/arm;folder.mkdir(exist_ok=True)
    target=out/("lesson-intake-"+arm+".json")
    if target.exists():return
    cfg=TrainConfig.from_args(["--config",str(run/"config.json")]);cfg.actor_device="cpu";cfg.actor_threads=2;cfg.actors=1;cfg.envs_per_actor=4
    cfg.actor_nice=0;cfg.run_dir=str(folder);cfg.bridge_port=0;cfg.seed=SEED;cfg.learner_device="cpu"
    if arm=="late":
        for key,v in LATE.items():setattr(cfg,key,v)
    assert cfg.run_fraction==.5 and cfg.nostalgic_cards and cfg.full_card_pool and cfg.rolling_archetypes
    course=load(run/"archetypes_state.json");assert course["epoch"]==0
    save(folder/"archetypes_state.json",course)
    pub=study/"frozen.pt"
    if not pub.exists():
        ck=torch.load(checkpoint,map_location="cpu",mmap=True,weights_only=False);assert ck["version"]==8810
        tmp=pub.with_suffix(".incoming")
        torch.save(dict(version=ck["version"],progress=ck["progress"],shaping=0.0,state=ck["state"]),tmp);tmp.replace(pub);del ck
    acts=load(work/"late-acts.json");bosses=[r["boss3"] for r in rows(out/"late-fights-runs.jsonl") if "boss3" in r]
    assert len(acts)==20 and len(bosses)==17
    source=inspect.getsource(actor._actor_loop)
    line=next(l for l in source.splitlines() if l.strip().startswith("act_pools = {1: deque"))
    insert="""
    for row in shared_acts:
        ast=dict(row["state"])
        ast["_archetypes"]=snapshot_archetypes(ast["Player"])
        act_pools[row["act"]].append(ast)
    for row in shared_bosses:
        pools.add({"act":2,"encounter":row["encounter"],"room":"Boss"},row["snap"],next_encounter=row["next_encounter"],archetypes=shared_arch)
"""
    namespace=dict(vars(actor),shared_acts=acts,shared_bosses=bosses,shared_arch=list(FORESTCRAFT_INITIAL_4))
    assert source.count(line)==1
    exec(compile(source.replace(line,line+insert),inspect.getsourcefile(actor),"exec"),namespace)
    actor._actor_loop=namespace["_actor_loop"]
    torch.manual_seed(SEED)
    stop=threading.Event();sink=Intake(stop,arm)
    actor.run_actor(0,cfg,str(pub),sink,stop)
    if sink.error:raise RuntimeError(sink.error)
    assert sink.received==BUDGET and sum(sink.acts.values())==BUDGET
    save(target,dict(arm=arm,decisions=sink.received,act_decisions=dict(sink.acts),completed_events=dict(sink.events),
        run_starts=dict(sink.run_starts),stuck=sink.stuck,version=8810,weights="raw frozen",native=native["native"],
        warmed_act_starts=len(acts),warmed_boss_pairs=len(bosses),config={k:getattr(cfg,k) for k in LATE},
        elapsed_s=time.monotonic()-sink.began,at=time.time()))
    print("Measured",arm,sink.received,sink.acts,sink.events,flush=True)
if __name__=="__main__":one(sys.argv[1])
