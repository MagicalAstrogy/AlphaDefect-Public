"""Serialize the repaired native regression suite and the unchanged paired tree-search experiment."""
import fcntl,json,os,subprocess,sys,time
from pathlib import Path
here=Path(__file__).resolve().parent;mix=here.parent/'forest-training-mix'
sys.path.insert(0,str(mix));import tactical_search as study
base=study.lab;original=study.out;study.lab=here/'tactical';study.out=original/'repaired';study.dll=here/'published/Sts2Headless.dll'
os.environ['STS2_DLL']=str(study.dll)
def prep():
    doc=study.read(here/'verified.json');prior=study.read(original/'design.json')
    assert study.sha(study.dll)==doc['candidate']
    study.lab.mkdir(exist_ok=True);study.out.mkdir(exist_ok=True)
    for file,key in [('forest-ema.pt','policy_sha'),('items.json','items_sha')]:
        assert study.sha(base/file)==prior[key]
        dest=study.lab/file
        if not dest.exists():os.link(base/file,dest)
        assert study.sha(dest)==prior[key]
    source={n:study.sha(study.root/n) for n in prior['source']}
    source['tools/sim_pimc.py']=study.sha(study.lab/'actual-source/sim_pimc.py')
    assert {n for n in source if source[n]!=prior['source'][n]}=={'tools/future/boss_pimc.py'}
    review=dict(prior,native=doc['candidate'],source=source,previous_design=study.sha(original/'design.json'),
                regression=study.sha(here/'verified.json'))
    target=study.out/'design.json'
    if target.exists():assert study.read(target)==review
    else:study.save(target,review)
def suite():
    test='python/tests/test_forestcraft.py::test_evaluator_commits_real_fixed_seed_results'
    def run(tag,args):
        result=here/(tag+'.log')
        with result.open('w') as s:subprocess.run([sys.executable,'-m','pytest','-q',*args],cwd=study.root,
            env=dict(os.environ,PYTHONPATH=str(study.root/'python')),stdout=s,stderr=subprocess.STDOUT,check=True,timeout=1200)
        return result.read_text().splitlines()[-1]
    paired=[run('full-evaluator',[test]),run('full-rest',['python/tests','tools/remote/test_collector_relay.py','tools/colab/test_sync_forestcraft.py','tools/test_value_probe.py','tools/test_sim_pimc.py','--deselect',test])]
    study.save(here/'full-suite.json',dict(native=study.sha(study.dll),summaries=paired,at=time.time()))
def main():
    if sys.argv[1] in ('forest','search'):
        sys.path.insert(0,str(study.root/'python'))
        sys.path.insert(0,str(study.lab/'actual-source'))
        import sim_pimc
        assert study.sha(Path(sim_pimc.__file__))==study.read(study.out/'design.json')['source']['tools/sim_pimc.py']
        study.arm(sys.argv[1]);return
    with (mix/'local-study-memory.lock').open('a') as slot:
        fcntl.flock(slot,fcntl.LOCK_EX)
        # The original-rate arm was already running when the shared memory slot was introduced.
        # If it exits early, let the other scheduler handle recovery before starting another large process.
        owner=int(sys.argv[2]);birth=Path(f'/proc/{owner}/stat').read_text().split(') ',1)[1].split()[19]
        while not (mix/'onpolicy-rate/original/short-training.json').is_file():
            proc=Path(f'/proc/{owner}/stat')
            if not proc.is_file() or proc.read_text().split(') ',1)[1].split()[19]!=birth:raise RuntimeError('Original-rate controller exited before final receipt')
            time.sleep(15)
        prep();suite()
        for label in ('forest','search'):
            with (study.lab/(label+'.log')).open('ab') as s:subprocess.run([sys.executable,'-u',__file__,label],check=True,stdout=s,stderr=subprocess.STDOUT,timeout=14000)
        study.summary()
        result=study.read(study.out/'result.json')
        result['simulation_failures_excluded']=True
        result['error_free']=all(not d['stuck'] and not d['simulation_errors'] for d in result['arms'].values())
        study.save(study.out/'result.json',result)
if __name__=='__main__':main()
