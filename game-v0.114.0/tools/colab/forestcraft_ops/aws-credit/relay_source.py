"""Keep the existing campaign-owned SSH rule limited to the current relay IPv4."""
import os
import datetime
import fcntl
import ipaddress
import json
import subprocess
import time
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[4]
).expanduser().resolve()

d = Path(__file__).resolve().parent
out = PROJECT_ROOT / "python/runs/forestcraft_colab/collectors/aws-singapore"


def reconcile():
    owner = json.loads((d / "ownership.json").read_text())
    receipt = json.loads((out / "provision.json").read_text())
    if time.time() >= datetime.datetime.fromisoformat(owner["until"]).timestamp():
        return
    lock = (d / ".relay-source.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    aws = [str(Path.home() / ".local/bin/aws"), "--profile", "forestcraft-credit", "--region", owner["region"],
           "--no-cli-pager", "ec2"]

    def query(*args):
        return json.loads(subprocess.check_output(aws + list(args) + ["--output", "json"], timeout=35))

    current = ipaddress.IPv4Address(subprocess.check_output(["curl", "-4", "-fsS", "--max-time", "12",
                "https://checkip.amazonaws.com"], text=True).strip())
    peer = subprocess.check_output(["ssh", "-F", str(d.parent / "gce-credit/gce.conf"), "forestcraft-gce",
                                    "printenv SSH_CONNECTION"], text=True, timeout=18).split()[0]
    if not current.is_global or str(current) != peer:
        raise ValueError("Independent observations of the relay address differ")
    iid, sg = receipt["instance_id"], owner["group"]
    instances = query("describe-instances", "--filters", "Name=instance-id,Values=" + iid)["Reservations"]
    if not instances:
        return
    inst = instances[0]["Instances"][0]
    if inst["State"]["Name"] != "running":
        return
    tags = {x["Key"]: x["Value"] for x in inst["Tags"]}
    if tags["ForestcraftCampaign"] != "forestcraft-v30-20261127" or tags["Name"] != owner["name"] or (
        tags["aws:ec2:fleet-id"] != owner["fleet"] or [x["GroupId"] for x in inst["SecurityGroups"]] != [sg]
    ):
        raise ValueError("Collector identity changed")
    prior = json.loads((d / "relay-source-update.json").read_text())

    def rule():
        ingress = [r for r in query("describe-security-group-rules", "--filters",
                          "Name=group-id,Values=" + sg)["SecurityGroupRules"] if not r["IsEgress"]]
        if len(ingress) != 1:
            raise ValueError("Collector ingress changed")
        r = ingress[0]
        if (r["SecurityGroupRuleId"], r["IpProtocol"], r["FromPort"], r["ToPort"], r["Description"]) != (
                prior["verified_rule"], "tcp", 22, 22, "Forestcraft SSH relay"):
            raise ValueError("Collector SSH rule changed")
        return r

    actual = rule()
    pending = d / "relay-source-update.pending"
    history = out / "relay-source-changes.jsonl"

    def finish(record):
        tmp = d / "relay-source-update.tmp"
        tmp.write_text(json.dumps(record, indent=2))
        tmp.replace(d / "relay-source-update.json")
        if not history.exists() or not any(json.loads(line)["time"] == record["time"] for line in history.read_text().splitlines()):
            with history.open("a") as f:
                f.write(json.dumps(record) + "\n")
        pending.unlink(missing_ok=True)

    if pending.exists():
        waiting = json.loads(pending.read_text())
        if actual["CidrIpv4"] == waiting["after"]:
            finish(waiting)
            prior = waiting
        elif actual["CidrIpv4"] == waiting["before"]:
            pending.unlink()
        else:
            raise ValueError("Another owner edited the pending relay source")
    new = str(current) + "/32"
    if actual["CidrIpv4"] == new:
        return
    if actual["CidrIpv4"] != prior["after"]:
        raise ValueError("Another owner edited the relay source")
    value = {"IpProtocol": "tcp", "FromPort": 22, "ToPort": 22, "CidrIpv4": new, "Description": actual["Description"]}
    change = [{"SecurityGroupRuleId": prior["verified_rule"], "SecurityGroupRule": value}]
    record = dict(prior, time=time.time(), before=actual["CidrIpv4"], after=new)
    staged = d / "relay-source-update.tmp"
    staged.write_text(json.dumps(record, indent=2))
    staged.replace(pending)
    result = query("modify-security-group-rules", "--group-id", sg, "--security-group-rules", json.dumps(change))
    if not result["Return"] or rule()["CidrIpv4"] != new:
        raise RuntimeError("Relay source update needs reconciliation")
    finish(record)
    print("Verified current relay /32 on the existing SSH rule", flush=True)


if __name__ == "__main__":
    reconcile()
