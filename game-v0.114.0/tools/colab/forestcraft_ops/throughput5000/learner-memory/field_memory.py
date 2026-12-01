"""Measure committed PPO throughput and the board and allocator high-water marks together."""
import sys
import time
from package_memory import here, record, read, run, t
sys.path.insert(0,str(t/"checkpoint-io"))
import field

limit = 19_000_000_000


def main():
    while not (here/"g4-started.json").exists():
        if read(run/"archetypes_state.json")["mastered"]:return
        time.sleep(12)
    start = read(here/"g4-started.json")

    def measured(name, value):
        if name.startswith("field-window-"):
            lo,hi = value["range"]
            rows=[r["learner_allocator"] for r in field.records(run/"log.jsonl") if lo<=r["version"]<=hi]
            assert len(rows)==hi-lo+1 and all(r["budget_bytes"]==8192*2**20 for r in rows)
            value["allocator"] = dict(rows=len(rows),first=rows[0],last=rows[-1])
            value["board_limit_bytes"] = limit
            value["observed_board_peak_bytes"] = round(value["hardware"]["board_peak_gib"]*2**30)
        record(name,value)
    field.main(here,measured,board_limit_bytes=limit)
    result = here/"field-throughput.json"
    if result.exists():
        q=read(result)
        assert q["pid"]==start["pid"] and q["gpu_nvml_v1_peak_gib"]*2**30<limit


if __name__ == "__main__":main()
