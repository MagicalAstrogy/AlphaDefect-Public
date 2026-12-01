import sys
from package_panel import here,record
from stage_course import stage

def preflight(role):
    return stage(role,directory=here,parents=here/"parents",write=record)

if __name__=="__main__":preflight(sys.argv[1])
