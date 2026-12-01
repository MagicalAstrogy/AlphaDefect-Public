import sys,time
from release_sparse import here,io_lab,record,run,read
sys.path.insert(0,str(io_lab))
import field,publication
if __name__=='__main__':
    ready='g4-guard.json' if sys.argv[1]=='checkpoints' else 'g4-started.json'
    while not (here/ready).is_file():
        if read(run/'archetypes_state.json')['mastered']:sys.exit()
        time.sleep(8)
    if sys.argv[1]=='field':field.main(here,record)
    elif sys.argv[1]=='checkpoints':publication.main(here,record)
    else:raise ValueError('Expected field or checkpoints')
