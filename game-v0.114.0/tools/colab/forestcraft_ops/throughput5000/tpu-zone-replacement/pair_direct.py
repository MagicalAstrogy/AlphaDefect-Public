"""Verify the matched pair on the campaign direct route and measure its fresh optimizer intake."""
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from guest import c
from locate import here,t,read,save,record,ident,list_now,phase,run

def prepare():
    current=read(c/"campaign-ownership.json");source=current["learner_session"];peer=current["tpu_session"]
    names=list_now();assert source in names and peer in names and source!=peer
    s,p=ident(source),ident(peer)
    assert s["kind"]=="G4" and p["kind"]=="V6E1" and s["region"]==p["region"]
    accept=read(here/"tpu-promoted.json");h=read(here/"tpu-hardware.json")
    gpu=read(here/"g4-hardware.json") if (here/"g4-promoted.json").exists() else read(t/"g4-replacement/hardware.json")
    assert (accept["session"],h["boot"],h["endpoint_sha"])==(peer,current["colab"][peer]["boot"],p["endpoint_sha"])
    assert gpu["boot"]==current["colab"][source]["boot"] and gpu["endpoint_sha"]==s["endpoint_sha"]
    assigned_zone=gpu.get("metadata_zone") or s["zone_from_backend"]
    assert assigned_zone and assigned_zone==(h.get("metadata_zone") or p["zone_from_backend"])
    assert h["usable_vcpus"]>=40 and h["v6e_pci"]
    if h.get("metadata_zone") and gpu.get("metadata_zone"):assert h["metadata_zone"]==gpu["metadata_zone"]
    # The campaign connects across regions as well. Wait for the binding for these exact
    # assignments before attributing the zone measurement to the standing direct route.
    while True:
        binding=read(c/"active-direct-state.json")
        if (binding["source"],binding["collector"],binding["g4_boot"],binding["tpu_boot"])==(source,peer,gpu["boot"],h["boot"]):
            path=Path(binding["directory"])
            grant=read(path/"authorization.json")
            assert (grant["source_endpoint_sha256"],grant["collector_endpoint_sha256"])==(s["endpoint_sha"],p["endpoint_sha"])
            break
        time.sleep(5)
    record("matching-zones",dict(g4=s,tpu=p,g4_boot=gpu["boot"],tpu_boot=h["boot"],zone_from_backend=s["zone_from_backend"],effective_zone=assigned_zone,
           matching_location_codes=bool(s["backend_zone_code"] and s["backend_zone_code"]==p["backend_zone_code"]),metadata_zones=[gpu.get("metadata_zone"),h.get("metadata_zone")],at=time.time()))
    return path

def main():
    while phase()!="complete":
        if read(run/"archetypes_state.json")["mastered"]:return
        time.sleep(15)
    path=prepare()
    while not (path/"serving.json").exists():
        if (path/"assignment-ended.json").exists():raise RuntimeError("The approved matched assignment ended during direct admission")
        time.sleep(8)
    proof=read(path/"serving.json");row=proof["first_ppo"];tpu=proof["device"]
    assert row["ranks"]["900"][0]>0 and row["ranks"]["900"][1]>proof["cut"] and row["epochs"] and not row["skipped"]
    physical=read(here/"tpu-promoted.json")
    physical_receipt=read(here/"tpu-admitted-900.json")
    expected_pid,expected_release=physical["pid"],physical["release"]
    maps=physical_receipt["device"]["both_mapped"]
    updated=t/"saved-property-registration"
    if (updated/"tpu-admission.json").is_file():
        role=read(updated/"tpu-release.json");admission=read(updated/"tpu-admission.json")
        assert role["parent"]==expected_release and admission["boot"]==physical_receipt["boot"]
        assert admission["native_mappings"]["native"]==role["native"] and admission["libtpu_mapped"]
        expected_pid,expected_release=admission["ppid"],role["bundle"]
        maps=admission["native_mappings"]["both_mapped"]
    worlds=240
    capacity=t/"tpu-capacity/active.json"
    if capacity.is_file():
        latest=read(capacity)
        if latest["boot"]==physical_receipt["boot"] and latest["release"]==expected_release:
            assert latest["actual"]["libtpu_mapped"] and latest["actual"]["first_ppo"]["ranks"]["900"][1]>latest["cut"]
            assert latest["actual"]["ppid"]==latest["mappings"]["pid"]==latest["pid"]
            expected_pid=latest["pid"];worlds=latest["worlds"];maps=latest["mappings"]["both_mapped"]
    for course in (t/"shadowverse-bosses",t/"boss-panel-parity",t/"alberta-action",t/"alberta-additional-hooks",t/"fragrantwood-selection"):
        if not (course/"tpu-admission.json").is_file():continue
        role=read(course/"tpu-release.json");admission=read(course/"tpu-admission.json")
        assert role["parent"]==expected_release and admission["boot"]==physical_receipt["boot"]
        assert admission["native_mappings"]["native"]==role["native"] and admission["libtpu_mapped"]
        expected_pid,expected_release=admission["ppid"],role["bundle"]
        worlds=admission["shape"]["envs"];maps=admission["native_mappings"]["both_mapped"]
    assert (tpu["pid"],tpu["bundle"],tpu["worlds"],maps)==(expected_pid,expected_release,worlds,worlds)
    record("pair-accepted",dict(zone=read(here/"matching-zones.json"),grant=read(path/"authorization.json"),rank=900,
       commit=row["version"],used=row["ranks"]["900"][0],steps=row["steps"],device=tpu["bundle"],
       source_version_before_direct=proof["cut"],native_maps=maps,at=time.time()))
    # Compare contiguous completed updates using the same intake metric as the whole training campaign.
    sys.path.insert(0,str(t/"checkpoint-io"));import field
    start=row["version"]
    while True:
        stamps={r["version"]:r["time"] for r in field.records(run/"log.jsonl") if r["version"]>=start}
        ends=[v for v,now in stamps.items() if start in stamps and now>=stamps[start]+600]
        if ends:break
        if read(run/"archetypes_state.json")["mastered"]:return
        time.sleep(20)
    after=field.measure("same-zone-direct-window",start+1,min(ends),here,record)
    by_update={}
    for line in (path/"health.jsonl").open():
        q=json.loads(line);s=q.get("device",{}).get("status",{})
        if s.get("connected") and s.get("weight_transfer_s") is not None and s.get("weights_t") and after["start"]<=s["weights_t"]<=after["end"]:
            by_update[s["version"]]=s["weight_transfer_s"]
    comparisons={}
    managed_file=here/"new-tpu-managed.json"
    if managed_file.is_file():
        managed=read(managed_file)
        if managed["collector_pid"]==tpu["pid"] and managed["collector"]["endpoint_sha"]==read(here/"matching-zones.json")["tpu"]["endpoint_sha"]:
            comparisons["same_tpu_cross_region_managed"]=dict(versions=managed["range"],seconds=managed["seconds"],sps=managed["effective_sps"],
                tpu_sps=managed["sources"]["TPU"]["sps"],stale_fraction=managed["sources"]["TPU"]["stale_fraction"],
                median_weight_s=managed["telemetry"]["median_weight_s"],gpu_pid=managed["gpu_pid"],tpu_pid=managed["collector_pid"])
    standing_file=here/"standing-cross-region-comparison.json"
    if standing_file.is_file():
        earlier=read(standing_file)
        if earlier["tpu_boot"]==tpu["boot"]:
            comparisons["same_tpu_cross_region_direct"]=dict(earlier["through_colab"],source_boot=earlier["source_boot"],
                median_weight_s=earlier["installs"]["direct"]["body_s"],regions=earlier["regions"])
    previous_file=here/"cross-region-comparison.json"
    if previous_file.is_file():
        before=read(previous_file)["through_colab"]
        comparisons.update(previous_cross_region_window=before["effective_sps"],previous_cross_region_direct=before)
    record("same-zone-direct-measured",dict(rows=after["used"],seconds=after["seconds"],effective_sps=after["valid_sps"],
        tpu_effective_sps=after["valid_tpu_sps"],board_peak_bytes=round(after["hardware"]["board_peak_gib"]*2**30),
        transfer_observations=len(by_update),median_weight_transfer_s=statistics.median(by_update.values()) if by_update else None,
        at=time.time(),**comparisons))
if __name__=="__main__":main()
