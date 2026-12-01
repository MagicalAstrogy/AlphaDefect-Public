import importlib.util
import shutil
from types import SimpleNamespace
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock,patch

def load_manager(directory):
    source=Path(__file__).resolve().parent
    scripts=directory/"tpu-direct-serving"
    scripts.mkdir()
    local=scripts/"serving.py"
    shutil.copy2(source/"serving.py",local)
    (scripts/"authorization.json").write_text(json.dumps(dict(source="g4",collector="tpu",source_boot="test-source")))
    role=SimpleNamespace(c=source.parents[1],report=directory/"report")
    official=SimpleNamespace(leader="g4",peer="tpu",s=None,m=role)
    module_spec=importlib.util.spec_from_file_location("tested_serving",local)
    module=importlib.util.module_from_spec(module_spec)
    with patch.dict(sys.modules,{"official-trial":official}), patch.object(sys,"path",sys.path.copy()), patch.dict(os.environ,FORESTCRAFT_DIRECT_ASSIGNMENT_STATE=str(scripts)):
        module_spec.loader.exec_module(module)
    return module


class DirectAdmission(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.manager=load_manager(Path(folder.name))
        self.now=10.
        timer=Mock(time=lambda:self.now,monotonic=lambda:self.now,sleep=self.advance)
        self.info=Mock()
        self.fresh=Mock()
        self.observe=Mock()
        self.directory=Path(folder.name)
        self.config=dict(cold_start=False,deadline=723.)
        for k,v in dict(time=timer,d=self.directory,o=Mock(info=self.info),fresh=self.fresh,
                        monitor_status=self.observe,course_done=lambda:False,m=Mock()).items():
            self.enterContext(patch.object(self.manager,k,v))
        self.open=dict(live=True,ready=dict(trial_ends=200.),ack_count=4,roles=['T','Z'])

    def advance(self,delta):self.now+=delta

    def test_healthy_connection_keeps_its_ppo_proof_during_management_timeouts(self):
        self.info.side_effect=[subprocess.TimeoutExpired('read',10)]+[self.open]*4
        self.fresh.side_effect=[RuntimeError('temporary read'),{'version':54}]
        self.observe.side_effect=[subprocess.TimeoutExpired('device',20),{'pid':813}]
        actual=self.manager.confirm_intake('one',self.config,50)
        self.assertEqual(actual,(self.open,{'version':54},{'pid':813}))
        self.assertEqual(self.fresh.call_count,2)
        self.assertEqual(self.observe.call_count,2)
        self.assertEqual(self.config['deadline'],200.)

    def test_known_closed_data_path_ends_verification(self):
        self.info.side_effect=[self.open,dict(live=False)]
        self.fresh.return_value={'version':54}
        self.observe.side_effect=RuntimeError('temporary status')
        with self.assertRaisesRegex(RuntimeError,'closed'):
            self.manager.confirm_intake('one',self.config,50)
        self.assertEqual(self.info.call_count,2)

    def test_expiry_bounds_a_retry_and_an_identity_error_propagates(self):
        self.open['ready']['trial_ends']=17.
        self.info.return_value=self.open
        self.fresh.return_value={'version':54}
        self.observe.side_effect=RuntimeError('temporarily unavailable')
        with self.assertRaisesRegex(RuntimeError,'expiry'):
            self.manager.confirm_intake('one',self.config,50)
        self.assertEqual(self.now,14.)
        self.now=10.
        self.observe.side_effect=AssertionError('different assignment')
        with self.assertRaises(AssertionError):
            self.manager.confirm_intake('one',dict(deadline=200.),50)

    def test_maintenance_returns_to_owner_immediately(self):
        (self.directory/'maintenance').touch()
        self.assertIsNone(self.manager.confirm_intake('one',self.config,50))
        self.info.assert_not_called()

    def test_delayed_optimizer_journal_keeps_bidirectional_traffic_until_real_proof(self):
        self.open['ready']['trial_ends']=500.
        self.info.side_effect=lambda pair:dict(self.open,ack_count=int(self.now))
        self.fresh.side_effect=lambda cut: None if self.now<250 else {'version':128}
        self.observe.side_effect=lambda:dict(pid=813,status=dict(connected=True,version=80,sent=int(self.now)))
        with patch.object(self.manager,'assignments',return_value=True), patch.object(self.manager,'rec') as rec:
            broker,row,device=self.manager.confirm_intake('one',self.config,50)
        self.assertEqual(row,{'version':128})
        self.assertGreaterEqual(self.now,250)
        self.assertTrue(rec.called)
        self.assertEqual(self.config['deadline'],500.)

    def test_a_motionless_link_does_not_wait_indefinitely_for_the_optimizer(self):
        self.open['ready']['trial_ends']=900.
        self.info.return_value=self.open
        self.fresh.return_value=None
        self.observe.return_value=dict(pid=813,status=dict(connected=True,version=75,sent=10))
        with patch.object(self.manager,'assignments',return_value=True), patch.object(self.manager,'rec'):
            with self.assertRaisesRegex(RuntimeError,'expiry'):
                self.manager.confirm_intake('one',self.config,50)
        self.assertLess(self.now,310.)


    def test_recent_peer_weights_preserve_an_existing_link_until_expiry(self):
        self.info.side_effect=RuntimeError("workstation control unavailable")
        self.observe.side_effect=lambda:{"at":self.now,"status":{"weights_t":self.now-5}}
        with patch.object(self.manager,"assignments",return_value=True):
            result=self.manager.supervise("one",self.config,self.open)
        self.assertEqual(result,"renew")
        self.assertGreaterEqual(self.now,self.config["deadline"]-3)
        self.assertLess(self.observe.call_count,30)

    def test_stale_peer_weights_or_both_unavailable_end_the_wait(self):
        self.info.side_effect=RuntimeError("control unavailable")
        with patch.object(self.manager,"assignments",return_value=True):
            self.observe.side_effect=lambda:{"at":self.now,"status":{"weights_t":self.now-100}}
            self.assertIsNone(self.manager.supervise("one",self.config,self.open))
            self.assertLess(self.now,100)
            self.now=10
            self.observe.side_effect=RuntimeError("peer unavailable")
            self.assertIsNone(self.manager.supervise("one",self.config,self.open))
            self.assertTrue(160<self.now<175)

if __name__=='__main__':unittest.main()
