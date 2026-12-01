"""Compare the existing episode-boundary memory policy at two limits on completed A10 games."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from observe import here, t, record
sys.path.insert(0, str(t / "boss-panel-parity"))
from package_panel import package, read, run, sha

panel = t / "boss-panel-parity"
spec = read(panel / "tpu-release.json")
image = package.tree("tpu", spec)
game = image / "game-v0.114.0"
dll = game / "engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
os.environ.update(STS2_GAME_DIR=str(game / "game/v0.114.0"), STS2_DOTNET=str(image / "dotnet/dotnet"),
                  STS2_VOCAB=str(game / "engine/catalog/vocab.txt"), DOTNET_TieredPGO="1", DOTNET_EnableWriteXorExecute="0")
sys.path.insert(0, str(game / "python"))
from sts2env import VecEnv
from sts2rl.config import TrainConfig


def transcript():
    cfg = TrainConfig.from_args(["--config", str(image / spec["config_member"])])
    proofs = read(panel / "ordinary-trajectories.json")["runs"]
    cohort = run / "performance_5000/learning-diagnostics/current-temperature"
    selected = read(cohort / "design.json")["archetypes"]
    episodes = []
    for tape, prior in zip(sorted((cohort/"replays").glob("*.gz"))[::6], proofs, strict=True):
        assert sha(tape) == prior["source_tape_sha256"]
        with gzip.open(tape, "rt") as stream:
            head = json.loads(next(stream))
            actions = [json.loads(line)["a"] for line in stream]
        assert head["win"] and head["seed"] == prior["seed"] and len(actions) == prior["steps"]
        reset = dict(op="reset", mode="run", seed=head["seed"], ascension=10, character=cfg.character,
                     archetypes=selected, snapshots=True, privileged=True, obs_format=30,
                     future_content=cfg.model.future_content, oracle=cfg.model.oracle, route_summary=cfg.route_summary,
                     **cfg.cut_flags())
        episodes.append((reset, actions))
    return episodes


def counters(pid):
    proc = Path("/proc") / str(pid)
    status = (proc/"status").read_text().splitlines()
    anon = int(next(l for l in status if l.startswith("RssAnon:")).split()[1])/1024
    ticks = (proc/"stat").read_text().rsplit(")",1)[1].split()
    return anon, (int(ticks[11])+int(ticks[12]))/os.sysconf("SC_CLK_TCK")


def fingerprint(digest, obs, initial_wins):
    header = obs.header.copy()
    header[12] -= initial_wins
    assert header[12] >= 0
    for data in (header,obs.tok_ints,obs.tok_feats,obs.tok_priv,obs.cand_ints,obs.cand_feats):
        digest.update(data.tobytes())
    extra = dict(obs.extra or {})
    if "snapshot" in extra:
        extra["snapshot"] = json.loads(extra["snapshot"])
    if "act_start" in extra and isinstance(extra["act_start"].get("Player"),str):
        extra["act_start"] = dict(extra["act_start"], Player=json.loads(extra["act_start"]["Player"]))
    digest.update(json.dumps(extra, sort_keys=True, separators=(",",":")).encode())


def measure(limit, episodes, reference):
    begin=time.monotonic()
    hashes=[]
    mem=[]
    replacements=0
    retired_cpu=0.0
    with VecEnv(1,dll,recycle_anon_mib=limit) as worlds:
        for cycle in range(4):
            for req,actions in episodes:
                before=worlds.envs[0]._proc.p.pid
                anon,cpu=counters(before)
                mem.append(anon)
                worlds.send(0, req)
                if worlds.envs[0]._proc.p.pid!=before:
                    assert anon>=limit-1
                    retired_cpu+=cpu
                    replacements+=1
                [(slot,obs)]=worlds.recv_ready(timeout=90)
                assert slot==0
                initial=int(obs.header[12])
                digest=hashlib.sha256()
                for action in actions:
                    assert not obs.done and not obs.stuck and 0<=action<obs.num_actions
                    fingerprint(digest,obs,initial)
                    worlds.send_step(0,action)
                    [(slot,obs)]=worlds.recv_ready(timeout=30)
                    assert slot==0
                assert obs.done and obs.victory and not obs.stuck and obs.floor==49
                fingerprint(digest,obs,initial)
                hashes.append(digest.hexdigest())
                if reference:
                    assert hashes[-1]==reference[len(hashes)-1], (limit,cycle,req["seed"])
        anon,cpu=counters(worlds.envs[0]._proc.p.pid)
        mem.append(anon)
    wall=time.monotonic()-begin
    steps=4*sum(len(actions) for _,actions in episodes)
    return dict(limit_mib=limit, episodes=len(hashes), steps=steps, replacements=replacements,
                seconds=wall, steps_per_second=steps/wall, native_cpu_seconds=retired_cpu+cpu,
                max_boundary_anon_mib=max(mem), hashes=hashes)


def main():
    observed=read(here/"incumbent.json")
    assert observed["threshold"]==520 and observed["native_count"]==240 and observed["events"]>0
    alternate=600
    headroom=observed["recent_host"]["min_available_gib"]-(alternate-observed["threshold"])*observed["native_count"]/1024
    assert headroom>16
    assert sha(dll)==spec["native"]==read(panel/"ordinary-trajectories.json")["native"]
    episodes=transcript()
    limits=[520,alternate,alternate,520]
    reference=None
    runs=[]
    for index,limit in enumerate(limits):
        path=here/f"local-arm-{index}.json"
        if path.is_file():
            arm=read(path)
            assert arm["native"]==spec["native"] and arm["limit_mib"]==limit and (not reference or reference==arm["hashes"])
        else:
            arm=dict(measure(limit,episodes,reference),native=spec["native"])
            record(f"local-arm-{index}",arm)
        runs.append(arm)
        reference=runs[0]["hashes"]
        print(index,limit,round(arm["steps_per_second"],2),arm["replacements"],flush=True)
    record("local-comparison",dict(limits=limits,native=spec["native"],projected_host_headroom_gib=headroom,
           actions_per_arm=runs[0]["steps"],comparison="Training observation arrays, relative process combat counter, and snapshot metadata",
           arms=[{k:v for k,v in arm.items() if k!="hashes"} for arm in runs],
           cpu_seconds_saved=(sum(a["native_cpu_seconds"] for a in (runs[0],runs[3]))
                  -sum(a["native_cpu_seconds"] for a in (runs[1],runs[2])))))


if __name__=="__main__":
    main()
