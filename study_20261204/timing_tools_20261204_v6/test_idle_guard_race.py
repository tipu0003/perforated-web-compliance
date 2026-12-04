import os,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import psutil
import benchmark_complete_workflows_v2 as timing

class GuardRace(unittest.TestCase):
    def run_guard(self,kind='solver',owned=True,cores='2',cwd='/tmp/locked-job/worker_00',owner_time=7.,parent_is_owner=True):
        owner=SimpleNamespace(pid=222,create_time=lambda:7.,children=lambda recursive=True:[])
        parent=SimpleNamespace(pid=222 if owned else 444,create_time=lambda:owner_time)
        worker=SimpleNamespace(pid=111,parents=lambda:[owner] if parent_is_owner else [],children=lambda recursive=True:[])
        other=SimpleNamespace(pid=333,info={'name':'ANSYS241.exe' if kind=='solver' else 'python.exe','cmdline':['ANSYS241.exe','-np',cores] if kind=='solver' else ['python','unrelated.py']},parents=lambda:[parent],create_time=lambda:9.,is_running=lambda:True,cwd=lambda:cwd)
        with patch.object(timing.v1,'hardware_metadata',return_value={'physical_cores':20}),patch.object(timing.os,'getpid',return_value=111),patch.object(psutil,'Process',side_effect=lambda pid:{111:worker,222:owner}[pid]),patch.object(psutil,'process_iter',return_value=[other]):
            return timing.preflight(4,owner_pid=222,destination='/tmp/locked-job')
    def test_solver_started_after_snapshot_is_allowed(self):self.assertEqual(self.run_guard()['physical_cores'],20)
    def test_unrelated_solver_same_directory_blocked(self):
        with self.assertRaisesRegex(RuntimeError,'Idle-workstation'):self.run_guard(owned=False)
    def test_owned_solver_wrong_cores_blocked(self):
        with self.assertRaisesRegex(RuntimeError,'core allocation'):self.run_guard(cores='8')
    def test_owned_solver_outside_job_blocked(self):
        with self.assertRaisesRegex(RuntimeError,'working directory'):self.run_guard(cwd='/tmp/different')
    def test_reused_owner_pid_blocked(self):
        with self.assertRaisesRegex(RuntimeError,'Idle-workstation'):self.run_guard(owner_time=8.)
    def test_unrelated_python_blocked(self):
        with self.assertRaisesRegex(RuntimeError,'Idle-workstation'):self.run_guard(kind='python',owned=False)
    def test_late_owned_python_worker_allowed(self):self.assertEqual(self.run_guard(kind='python')['physical_cores'],20)
    def test_owner_must_be_current_worker_ancestor(self):
        with self.assertRaisesRegex(RuntimeError,'ancestor'):self.run_guard(parent_is_owner=False)

if __name__=='__main__':unittest.main()
