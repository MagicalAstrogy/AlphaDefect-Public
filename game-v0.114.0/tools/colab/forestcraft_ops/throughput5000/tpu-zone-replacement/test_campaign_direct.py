import contextlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import campaign_direct as route
import sys
sys.path.insert(0,str(route.c))
from direct_routing import collector_is_warm, direct_collector_sample, direct_data_only, direct_has_slot


class DirectRoute(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.cache = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.hardware = {}
        self.owner = dict(tag="test-training", learner_session="g4", tpu_session="tpu", colab={})
        self.add("g4", "G4", "asia-south1", "a")
        self.add("tpu", "V6E1", "europe-west4", "b")
        for name, path in (("t", self.cache / "throughput5000"), ("policy_file", self.cache / "campaign-direct-policy.json"),
                           ("owner_file", self.cache / "campaign-ownership.json"), ("binding_file", self.cache / "active-direct-state.json")):
            self.stack.enter_context(patch.object(route, name, path))
        route.t.mkdir()
        route.save(route.policy_file, dict(mode="direct", campaign="test-training", authorized_at="now", authorization_reference="user"))
        route.save(route.owner_file, self.owner)
        self.units = self.stack.enter_context(patch.object(route, "ensure_units"))
        self.drain = self.stack.enter_context(patch.object(route, "drain", return_value=True))
        self.stack.enter_context(patch.object(route, "ident", side_effect=lambda name, **kwargs:self.hardware[name]))
        self.stack.enter_context(patch.object(route, "list_now", side_effect=lambda:list(self.hardware)))

    def add(self, name, kind, region, char):
        self.hardware[name] = dict(kind=kind, endpoint_sha=char*64, region=region)
        self.owner["colab"][name] = dict(boot="boot-"+char, endpoint_sha=char*64,
                                         role="learner" if kind=="G4" else "tpu_collector", rank=900 if kind=="V6E1" else None)

    def test_cold_sampler_is_bound_to_current_launch_and_first_trajectory(self):
        old=dict(started=10,time=95,version=101,alive=1,sent=90)
        self.assertTrue(collector_is_warm(5,old,100))
        self.assertFalse(collector_is_warm(98,old,100))
        new=dict(old,started=99,time=100,version=110,sent=None)
        self.assertFalse(collector_is_warm(98,new,101))
        self.assertTrue(collector_is_warm(98,dict(new,sent=1),101))
        self.assertFalse(collector_is_warm(98,dict(new,sent=1),201))
        self.assertFalse(collector_is_warm(98,{},101))

    def test_collector_monitor_uses_the_current_pair_and_observation_time(self):
        route.reconcile()
        binding = route.read(route.binding_file)
        directory = Path(binding["directory"])
        route.save(directory/"active.json", {"pair": "current"})
        device = dict(role="tpu", boot="boot-b", pid=7, bundle="release", registered_at=50, at=99,
                      entrypoint="/role/tools/remote/remote_actors.py", actual_shape={"envs": "240"},
                      status=dict(started=55, time=95, version=123, sent=65),
                      measured=dict(pid=7, boot="boot-b", time=96, envs=238, cpu=65, available_gib=40),
                      read_method="official_kernel", resources={"mem_total_gb": 181})
        health = dict(device=device, at=100, pair="current")
        route.save(directory/"health.json", health)
        sample = direct_collector_sample(self.cache, "tpu", 110)
        self.assertEqual(sample["observed_at"], 99)
        self.assertEqual(sample["actual_shape"], {"envs": "240", "live_engines": 238})
        self.assertEqual((sample["resources"]["cpu_util"], sample["resources"]["mem_total_gb"]), (65, 181))
        self.assertEqual(sample["status"]["version"], 123)
        self.assertIsNone(direct_collector_sample(self.cache, "tpu", 225))
        device["status"]["started"] = 49
        device["measured"]["pid"] = 6
        route.save(directory/"health.json", health)
        sample = direct_collector_sample(self.cache, "tpu", 110)
        self.assertEqual(sample["status"], {})
        self.assertNotIn("live_engines", sample["actual_shape"])
        route.save(directory/"active.json", {"pair": "successor"})
        self.assertIsNone(direct_collector_sample(self.cache, "tpu", 110))
        route.save(directory/"health.json", dict(health, pair="successor"))
        self.owner["colab"]["tpu"]["boot"] = "replacement"
        route.save(route.owner_file, self.owner)
        self.assertIsNone(direct_collector_sample(self.cache, "tpu", 110))

    def test_cross_region_connection_and_management_only(self):
        route.reconcile()
        binding = route.read(route.binding_file)
        grant = route.read(Path(binding["directory"])/"authorization.json")
        self.assertEqual(grant["regions"], ["asia-south1", "europe-west4"])
        self.assertTrue(direct_data_only(self.cache, "tpu"))
        self.assertFalse(direct_data_only(self.cache, "unrelated-collector"))
        self.assertFalse(direct_has_slot(self.cache, "tpu"))
        (Path(binding["directory"])/"active.json").touch()
        self.assertTrue(direct_has_slot(self.cache, "tpu"))
        route.reconcile()
        self.drain.assert_not_called()
        self.assertEqual(route.read(route.binding_file), binding)

    def test_changed_assignment_requires_both_registration_and_live_digest(self):
        route.reconcile()
        old = route.read(route.binding_file)
        self.add("replacement", "G4", "europe-west4", "c")
        self.owner["learner_session"] = "replacement"
        route.save(route.owner_file, self.owner)
        self.hardware["replacement"]["endpoint_sha"] = "d"*64
        route.reconcile()
        self.assertEqual(route.read(route.binding_file), old)
        self.drain.assert_not_called()
        self.hardware["replacement"]["endpoint_sha"] = "c"*64
        self.drain.return_value = False
        route.reconcile()
        self.assertEqual(route.read(route.binding_file),old)
        self.drain.return_value = True
        route.reconcile()
        new = route.read(route.binding_file)
        self.assertNotEqual(old["directory"],new["directory"])
        self.assertEqual((new["source"],new["g4_boot"],new["collector"]),("replacement","boot-c","tpu"))
        self.assertEqual(route.read(Path(old["directory"])/"authorization.json")["source"], "g4")

    def test_same_name_new_hardware_gets_new_binding(self):
        route.reconcile()
        old = route.read(route.binding_file)
        self.add("tpu", "V6E1", "asia-south1", "e")
        route.save(route.owner_file, self.owner)
        route.reconcile()
        new = route.read(route.binding_file)
        self.assertNotEqual(new["directory"],old["directory"])
        self.assertEqual(new["tpu_boot"], "boot-e")
        self.assertEqual(route.read(Path(new["directory"])/"authorization.json")["collector_endpoint_sha256"],"e"*64)

    def test_reboot_behind_same_endpoint_requires_new_grant(self):
        route.reconcile()
        first = route.read(route.binding_file)
        self.owner["colab"]["tpu"]["boot"] = "rebooted"
        route.save(route.owner_file,self.owner)
        route.reconcile()
        second = route.read(route.binding_file)
        self.assertEqual(second["collector_digest"],first["collector_digest"])
        self.assertNotEqual(second["directory"],first["directory"])
        self.assertEqual(route.read(Path(second["directory"])/"authorization.json")["collector_boot"],"rebooted")

    def test_wrong_accelerator_or_campaign_does_not_open_a_connection(self):
        self.hardware["tpu"]["kind"] = "L4"
        route.reconcile()
        self.units.assert_not_called()
        self.owner["tag"] = "different-training"
        route.save(route.owner_file,self.owner)
        with self.assertRaises(ValueError):
            route.reconcile()
        self.assertFalse(direct_data_only(self.cache,"tpu"))

    def test_provider_omission_recovers_only_after_exact_pair_reappears(self):
        route.reconcile()
        path = Path(route.read(route.binding_file)["directory"])
        ended = path / "assignment-ended.json"
        route.save(ended, dict(reason="assignment absent"))
        gpu = self.hardware.pop("g4")
        route.reconcile()
        self.assertTrue(ended.is_file())
        self.hardware["g4"] = gpu
        route.reconcile()
        self.assertFalse(ended.exists())
        self.assertEqual(len(list(path.glob("ended-*.json"))),1)


if __name__=="__main__":
    unittest.main()
