"""Launch the ordinary collector with the indicated native build for one spawned actor."""
import json
import multiprocessing.process
import os
from pathlib import Path
import runpy
import sys
import time

if __name__ == '__main__':
    entry=Path(sys.argv[1])
    assert entry.name=='remote_actors.py' and entry.is_file()
    treated=int(os.environ['FORESTCRAFT_PAIRED_ENGINE_RANK'])
    candidate=Path(os.environ['FORESTCRAFT_PAIRED_ENGINE_DLL'])
    trial=Path(os.environ['FORESTCRAFT_PAIRED_ENGINE_REPORT'])
    assert treated in (700,701) and candidate.is_file() and trial.is_dir()
    start=multiprocessing.process.BaseProcess.start
    def start_with_engine(process):
        target=process._target
        if target is None or target.__module__!='sts2rl.actor' or target.__name__!='run_actor':
            return start(process)
        rank=int(process._args[0]);assert rank in (700,701)
        previous=os.environ.get('STS2_DLL')
        try:
            if rank==treated:os.environ['STS2_DLL']=str(candidate)
            else:os.environ.pop('STS2_DLL',None)
            result=start(process)
            path=trial/f'actor-{rank}.json';tmp=path.with_suffix('.next')
            tmp.write_text(json.dumps(dict(rank=rank,pid=process.pid,trial_dll=os.environ.get('STS2_DLL'),time=time.time())));os.replace(tmp,path)
            return result
        finally:
            if previous is None:os.environ.pop('STS2_DLL',None)
            else:os.environ['STS2_DLL']=previous
    multiprocessing.process.BaseProcess.start=start_with_engine
    sys.argv=sys.argv[1:]
    runpy.run_path(str(entry),run_name='__main__')
