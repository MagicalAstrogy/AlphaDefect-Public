"""Carry the validated action fix over the admitted panel runtime at the following backup."""
import time
from package_action import here,panel,t,run,read,record
import roll_panel as rolling
from stage_course import m,stage


def preflight(role):
    return stage(role,directory=here,parents=here/"parents",write=record)


def main():
    def finished():return read(run/"archetypes_state.json")["mastered"]
    while not (panel/"online.json").is_file() or not all((here/(n+".json")).is_file() for n in
            ("g4-suite","tpu-suite","public-suite","ordinary-trajectories","policy-continuation")):
        if finished():return
        time.sleep(15)
    for role in ("gce","aws"):
        old=read(panel/(role+"-source.json"));process=read(panel/(role+"-process.json"));proof=read(panel/(role+"-admission.json"))
        assert proof["pid"]==process["pid"] and proof["native"]==read(panel/"g4-release.json")["native"]
        old.update(project=process["sampler_directory"],pid=process["pid"],
                   native_dir=read(panel/(role+"-preflight.json"))["directory"],native=proof["native"])
        record(role+"-source",old)
        record(role+"-code",dict(role=role,boot=old["boot"],native=read(here/"g4-release.json")["native"],changes={}))
    if not (here/"schedule.json").is_file():
        backup=read(run/".sync.json")["last_checkpoint"]
        fence_time=read(panel/"g4-started.json")["at"]
        # The panel handoff already backed up the fenced full state. A slightly newer routine
        # copy may also be available. Use that generation's own two-hour interval.
        base=max(backup,fence_time)
        interval=read(m.c/"traffic-policy.json")["routine_checkpoint_seconds"]
        gate=base+interval-600
        record("schedule",dict(last_full_backup=backup,panel_cut=fence_time,interval_seconds=interval,
               begin_after=gate-960,gate_after=gate,at=time.time()))
    while not (here/"backup-slot-grant.json").is_file():
        if finished():return
        time.sleep(2)
    grant=read(here/"backup-slot-grant.json")
    assert grant["g4"]==read(here/"g4-release.json")["bundle"] and grant["tpu"]==read(here/"tpu-release.json")["bundle"]
    rolling.here=here;rolling.record=record;rolling.preflight=preflight
    rolling.main(cpu_dropin="zzzzzzzzzzzz-forestcraft-alberta-action.conf")


if __name__=="__main__":main()
