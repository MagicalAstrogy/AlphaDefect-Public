import runpy,sys
from pathlib import Path
if __name__=='__main__':
    root=Path(__file__).resolve().parent
    argv=sys.argv[1:];entry=next(Path(a) for a in argv if a.endswith('/remote_actors.py'))
    sys.path[:0]=[str(root),str(entry.parents[2]/'python')]
    import paired_actor
    import sts2rl.actor
    sts2rl.actor.run_actor=paired_actor.run_actor
    sys.argv=argv;runpy.run_path(argv[0],run_name='__main__')
