"""Allocation-state tests. The doubles never contact a cloud or operate on an active session."""
import contextlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import locate as m

class Matching(unittest.TestCase):
    def setUp(self):
        self.stack=contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        temp=Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.place={}
        self.order=[];self.offer=None;self.fail=None;self.maximum=0;self.released=[]
        def add(name,kind,zone):
            region,letter=zone.rsplit("-",1)
            self.order.append(name)
            data=dict(kind=kind,endpoint_sha=name+str(len(self.order)),region=region,backend_zone_code=zone,zone_from_backend=zone)
            self.place[name]=data
            self.maximum=max(self.maximum,len(self.place))
            return data
        self.add=add
        first=add(m.leader,"G4","asia-south1-c");peer=add(m.active,"V6E1","europe-west4-a")
        for key,val in (("t",temp/"cache"),("here",temp/"job"),("public",temp/"reports"),("run",temp/"run")):
            val.mkdir();self.stack.enter_context(patch.object(m,key,val))
        m.save(m.t/"g4-replacement/hardware.json",first)
        m.save(m.t/"tpu-v6e1/allocation.json",peer)
        m.save(m.run/"archetypes_state.json",{"mastered":False})
        m.save(m.here/"migration-authority.json",dict(max_extra_assignments=1,current_g4=first))
        m.save(m.here/"published-zones.json",dict(both=["europe-west4-a","asia-northeast1-b"]))
        for key,fn in (("ident",lambda n:self.place[n].copy()),("list_now",lambda:list(self.place)),
                       ("live_rates",lambda:dict(count=len(self.place),balance=500,rate=len(self.place)*6.)),("metadata_zone",lambda _:None)):
            self.stack.enter_context(patch.object(m,key,fn))
        def allocate(argv,**kw):
            node=argv[argv.index("-s")+1];kind=argv[-1]
            if self.fail:
                return SimpleNamespace(returncode=1,stdout="",stderr='FORESTCRAFT_PROVIDER {"http":412,"classes":["concurrent"]}')
            self.assertLessEqual(len(self.place),2);self.assertNotIn(node,self.place)
            self.add(node,kind,self.offer)
            return SimpleNamespace(returncode=0,stdout="",stderr="")
        def stop(argv,**kw):
            node=argv[-1];self.assertIn(node,(m.candidate,m.gpu_candidate))
            self.released.append(node);del self.place[node]
        self.stack.enter_context(patch.object(m.subprocess,"run",allocate))
        self.stack.enter_context(patch.object(m.provider,"official",stop))
        self.stack.enter_context(contextlib.redirect_stdout(io.StringIO()))

    def step(self,kind,zone):
        self.offer=zone
        # Advance the test fixture beyond the observed provider backoff.
        path=m.here/"last-request.json"
        if path.exists():m.save(path,dict(m.read(path),next_attempt=0))
        m.run_one(kind)
        self.assertLessEqual(self.maximum,3)

    def promote(self,kind):
        new,old=(m.candidate,m.active) if kind=="tpu" else (m.gpu_candidate,m.leader)
        self.place.pop(old)
        m.save(m.here/(kind+"-hardware.json"),self.place[new])
        m.save(m.here/(kind+"-promoted.json"),dict(session=new))

    def test_fresh_tpu_then_g4(self):
        self.step("V6E1","asia-northeast1-b");self.assertTrue((m.here/"anchor-tpu.json").is_file())
        self.assertEqual(m.phase(),"handoff");self.promote("tpu")
        self.step("V6E1","asia-northeast1-a");self.assertEqual(self.released,[m.gpu_candidate])
        self.step("G4","asia-northeast1-b");self.assertEqual(m.read(m.here/"matched-g4.json")["matched_collector"],m.candidate)
        self.promote("g4");self.assertEqual(m.phase(),"complete")

    def test_g4_then_replace_tpu(self):
        self.step("G4","europe-west4-a");self.promote("g4");self.assertEqual(m.phase(),"seek-tpu")
        self.step("G4","europe-west4-b");self.assertEqual(self.released,[m.candidate])
        self.step("V6E1","europe-west4-a");self.assertTrue((m.here/"matched.json").is_file())
        self.promote("tpu");self.assertEqual(m.phase(),"complete")

    def test_direct_match_without_moving_g4(self):
        self.step("V6E1","asia-south1-c");self.promote("tpu");self.assertEqual(m.phase(),"complete")
        self.assertEqual(self.released,[]);self.assertIn(m.leader,self.place)

    def test_original_tpu_expires_while_waiting(self):
        self.place.pop(m.active);self.step("G4","europe-west4-a");self.assertIn(m.candidate,self.place)
        self.assertTrue((m.here/"anchor-tpu.json").is_file())

    def test_account_limit_reconciles_after_old_tpu_leaves(self):
        self.fail=True;self.step("V6E1","europe-west4-a");self.assertTrue((m.here/"account-limit.json").is_file())
        self.fail=None;self.step("V6E1","europe-west4-a");self.assertNotIn(m.candidate,self.place)
        self.place.pop(m.active);self.step("V6E1","europe-west4-a");self.assertIn(m.candidate,self.place)

    def test_unrecognized_live_assignment_never_terminates(self):
        self.add("another-session","L4","us-central1-a")
        with self.assertRaises(RuntimeError):self.step("G4","asia-northeast1-b")
        self.assertEqual(self.released,[])

if __name__=="__main__":unittest.main()
