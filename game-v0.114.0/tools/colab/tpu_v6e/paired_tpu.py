"""Qualify an assigned same-zone TPU and start the verified native collector."""
import os
from pathlib import Path
import sys
import time

from preflight_source import cache, here, read, save, sha, stage

sys.path.insert(0, str(stage))
import recover


def world_count(hardware):
    assert hardware["accelerator"] == "V6E1" and hardware["usable_vcpus"] >= 40
    return 240


def whole_run_config(spec):
    runtime = cache / spec["stage"]
    manifest = read(runtime / "manifest.json")
    config = runtime / "extracted/forestcraft-training.json"
    if manifest["bundle"] != spec["bundle"] or sha(config) != spec["config"]:
        raise ValueError("The learner's native whole-run configuration changed")
    return config


def pinned_course(scope, desired):
    path = scope / "native-qualification-course.json"
    if path.is_symlink():
        raise ValueError("The TPU qualification course must be a regular file")
    if not path.is_file():
        temporary = path.with_suffix(".next")
        temporary.write_bytes(desired.read_bytes())
        os.replace(temporary, path)
    trained, current = read(path), read(desired)
    # The qualification runs eight fixed native resets. A finite learner
    # sample limit does not enter those resets or the hardware inference.
    if (type(trained.get("total_steps")) is not int or type(current.get("total_steps")) is not int
            or min(trained["total_steps"], current["total_steps"]) <= 0
            or trained != dict(current, total_steps=trained["total_steps"])):
        raise ValueError("The cached TPU qualification belongs to a different whole-run course")
    return path


def setup_validation(native, boot, revision, course_sha):
    original = recover.setup_script
    marker = 'assert hardware["root_cgroup"]=="0::/" and len(hardware["tpu_v6e_pci"])==1\n'
    assert original.count(marker) == 1
    check = f"""assert hardware['root_cgroup']=='0::/' and hardware['boot']=={boot!r}
assert bundle['native']=={native!r}
assert bundle.get('trajectory_revision',bundle['native'])=={revision!r}
assert len(hardware['tpu_v6e_pci'])==1
import os,subprocess,tempfile
course=host.w/'native-qualification-course.json'
assert host.sha(course)=={course_sha!r}
with tempfile.TemporaryDirectory(prefix='qp-native-',dir=host.w) as temp:
 user=Path(temp)/'user';user.mkdir(mode=0o700)
 label=host.w/'native-qualification.json'
 argv=[str(runtime),'-I','-u',str(host.w/'tpu-native-probe.py'),str(host.game),str(cfg),str(course),str(label)]
 subprocess.run(argv,env=dict(host.env_base(),STS2_USER_DIR=str(user),DOTNET_PROCESSOR_COUNT='1'),
                check=True,timeout=280)
 native_probe=host.read(label)
 assert native_probe['native']==bundle['native'] and native_probe['trajectory_revision']=={revision!r}
 assert native_probe['course_config_sha256']=={course_sha!r} and native_probe['sampler_config_sha256']==host.sha(cfg)
 assert native_probe['frames']==8 and native_probe['real_device']
"""
    code = original.replace(marker, check)
    before = 'bundle=bundle["bundle"],config=host.sha(cfg),time=time.time()'
    assert code.count(before) == 1
    code = code.replace(before, 'bundle=bundle["bundle"],config=host.sha(cfg),native_inference=native_probe,time=time.time()')
    compile(code, "recovery-setup.py", "exec")
    return code


def scope_for(spec):
    revision = spec.get("trajectory_revision", spec["native"])
    path = here / ("tpu-" + spec["tpu_endpoint"][:12] + "-" + revision[:12])
    path.mkdir(mode=0o700, exist_ok=True)
    return path


def prepare(match, spec):
    assert match["tpu"]["endpoint_sha"] == spec["tpu_endpoint"]
    assert match["g4_zone"] == match["tpu_zone"] == spec["zone"]
    assert match["tpu"]["kind"] == spec["tpu_kind"] == "V6E1"
    revision = spec.get("trajectory_revision", spec["native"])
    recover.select_release(spec["native"], revision)
    scope = scope_for(spec)
    allocation = dict(assigned=match["tpu"], confirmed_zone=spec["zone"])
    learners = tuple(name for name in (spec.get("source"), spec["target"]) if name)
    hardware = recover.identify(allocation, workspace=scope, learners=learners, session=spec["tpu"])
    assert hardware["boot"] not in (spec["source_boot"], spec["target_boot"])
    kind = hardware["accelerator"]
    assert kind == spec["tpu_kind"]
    count = world_count(hardware)
    course = pinned_course(scope, whole_run_config(spec))
    qualification_sha = sha(course)
    ready_path = scope / "setup-ready.json"
    if ready_path.is_file():
        ready = read(ready_path)["ready"]
    else:
        supplemental = {"tpu-native-probe.py": here / "tpu_native_probe.py", "native-qualification-course.json": course}
        setup = setup_validation(spec["native"], hardware["boot"], revision, qualification_sha)
        ready = recover.prepare(hardware, workspace=scope, supplemental=supplemental, setup_validation=setup)
    assert (ready["boot"], ready["native"], ready["bundle"], ready["config"]) == (
        hardware["boot"], spec["native"], recover.release["bundle"], recover.current["config_sha256"],
    )
    assert ready["native_inference"]["native"] == spec["native"] and ready["native_inference"]["real_device"]
    assert ready["native_inference"]["course_config_sha256"] == qualification_sha
    assert ready["native_inference"]["sampler_config_sha256"] == ready["config"]
    if "trajectory_revision" in spec:
        assert ready["native_inference"]["trajectory_revision"] == revision
    proof = dict(boot=hardware["boot"], zone=spec["zone"], endpoint=spec["tpu_endpoint"],
                 collector=spec["tpu"], accelerator=kind, worlds=count, bundle=ready["bundle"],
                 config=ready["config"], native=spec["native"], native_inference=ready["native_inference"],
                 qualified_course_config_sha256=spec["config"])
    save(scope / "paired-tpu-ready.json", proof)
    return proof


def launch_sampler(spec, proof, *, refresh=False):
    assert (proof["zone"], proof["collector"], proof["endpoint"], proof["native"]) == (
        spec["zone"], spec["tpu"], spec["tpu_endpoint"], spec["native"],
    )
    assert spec["tpu_kind"] == proof["accelerator"] == "V6E1"
    revision = spec.get("trajectory_revision", spec["native"])
    recover.select_release(spec["native"], revision)
    scope = scope_for(spec)
    identity = recover.ident(spec["tpu"], require_region=False)
    assert identity["endpoint_sha"] == proof["endpoint"] and identity["kind"] == proof["accelerator"]
    hardware = read(scope / "hardware.json")
    assert hardware["boot"] == proof["boot"] and world_count(hardware) == proof["worlds"]
    receipt = scope / "sampler-started.json"
    sampler = read(receipt) if receipt.is_file() else None
    if sampler is None or refresh:
        sampler = recover.launch(hardware, learner=spec["target"], workspace=scope, worlds=proof["worlds"])
    assert (sampler["boot"], sampler["release"], sampler["config_sha256"], sampler["rank"], sampler["envs"]) == (
        hardware["boot"], proof["bundle"], proof["config"], 900, proof["worlds"],
    )
    return sampler


def start(spec, proof):
    sampler = launch_sampler(spec, proof)
    owner_path = cache / "campaign-ownership.json"
    owner = read(owner_path)
    assert owner["learner_session"] == spec["target"] and owner["tpu_session"] == spec["tpu"]
    prior = owner["colab"][spec["tpu"]]
    value = dict(role="tpu_collector", rank=900, boot=proof["boot"], endpoint_sha=proof["endpoint"],
                 release=proof["bundle"], accelerator=proof["accelerator"], worlds=proof["worlds"], zone=proof["zone"],
                 registered_at=sampler["time"])
    if prior != value:
        assert prior["boot"] != value["boot"] and prior["endpoint_sha"] != value["endpoint_sha"]
        history = owner.setdefault("released_colab_assignments", [])
        if not any(entry["boot"] == prior["boot"] for entry in history):
            history.append(dict(name=spec["tpu"], boot=prior["boot"], endpoint_sha=prior["endpoint_sha"],
                                disposition="released by provider", at=time.time()))
        owner["colab"][spec["tpu"]] = value
        save(owner_path, owner)
    return sampler
