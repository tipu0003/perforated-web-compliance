import unittest,ast
from pathlib import Path
import benchmark_complete_workflows_v2 as e
class LaunchOptions(unittest.TestCase):
 def test_apip_disabled_and_allocation_unchanged(self):self.assertEqual(e.SOLVER_OPTIONS,['-b','-smp','-np','2','-apip','off'])
 def test_original_failure_remains_rejected(self):
  log='NUMBER OF WARNING MESSAGES ENCOUNTERED= 0\nNUMBER OF ERROR MESSAGES ENCOUNTERED= 0\n*** ERROR ***\nSIG$SEGV collectAPIPdata\nRUN COMPLETED'
  self.assertFalse(e.inspect_solver_log(log,0)['passed'])
 def test_command_uses_options(self):
  t=ast.parse(Path(e.__file__).read_text());calls=[n for n in ast.walk(t) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='Popen'];self.assertEqual(len(calls),1)
  self.assertTrue(any(isinstance(n,ast.Starred) and isinstance(n.value,ast.Name) and n.value.id=='SOLVER_OPTIONS' for n in calls[0].args[0].elts))
if __name__=='__main__':unittest.main()
