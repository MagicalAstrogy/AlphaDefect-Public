"""Measure the first three uninterrupted ten-minute windows with the new lesson in active service."""
import itertools
import time
from lesson_field import checks, m, read, record, records, run, segment, wait_receipt, w


def main():
    if not wait_receipt(w/"active-field.json"):
        return
    checks()
    field=read(w/"active-field.json")
    cut=field["cut"]
    groups=[]
    cut_time=None
    while cut_time is None:
        if read(run/"archetypes_state.json")["mastered"]:
            return
        if read(run/"status.json")["version"]>=cut:
            cut_time=next((r["time"] for r in records(run/"log.jsonl") if r["version"]==cut),None)
        if cut_time is None:
            time.sleep(10)
    for index in itertools.count(1):
        name="lesson-window-"+str(index)
        target=w/(name+".json")
        if target.is_file():
            data=read(target)
        else:
            while True:
                status=read(run/"status.json")
                if read(run/"archetypes_state.json")["mastered"]:
                    return
                if status["pid"]!=field["learner"] and status["pid"]!=m.current_learner()["pid"]:
                    time.sleep(8);continue
                if status["time"]<cut_time+600:
                    time.sleep(14);continue
                lower=None;upper=None
                for r in records(run/"log.jsonl"):
                    if r["version"]==cut:
                        lower=r["time"]
                    if lower is not None and r["time"]>=lower+600:
                        upper=r["version"];break
                if upper is not None:
                    try:
                        data=segment(cut+1,upper)
                    except (OSError,KeyError,AssertionError):
                        time.sleep(10);continue
                    record(name,data)
                    break
                time.sleep(14)
        assert data["range"][0]==cut+1 and data["seconds"]>=600
        if groups:
            assert data["start"]==groups[-1]["end"]
        groups.append(data)
        cut=data["range"][-1]
        cut_time=data["end"]
        record("lesson-window-history",dict(rates=[g["valid_sps"] for g in groups],
               versions=[g["range"] for g in groups],since=groups[0]["start"],until=cut_time))
        if len(groups)<3:
            continue
        latest=groups[-3:]
        used=sum(x["used"] for x in latest)
        seconds=latest[-1]["end"]-latest[0]["start"]
        rates=[x["valid_sps"] for x in latest]
        outcome=dict(rates=rates,rate=used/seconds,rows=used,seconds=seconds,
                     first_version=latest[0]["range"][0],last_version=cut,all_over_5000=min(rates)>=5000,
                     skipped=[v for x in latest for v in x["skipped"]],
                     board_peak_gib=max(x["hardware"]["board_peak_gib"] for x in latest),
                     windows_observed=len(groups),time=time.time())
        if len(groups)==3:
            record("lesson-first-three",outcome)
        if outcome["all_over_5000"]:
            record("lesson-throughput",outcome)
            return


if __name__=="__main__":
    main()
