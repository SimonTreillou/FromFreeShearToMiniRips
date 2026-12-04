"""Step 2b runner: the step-1 runner (templates, setup, scheduler) with the
step-2b cases and runs/ directory. Same commands as step 1:
  python3 run_cases.py list | setup <case> | run <case> --cores 4
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "step1_free_shear_2dv"))
import run_cases as rc           # noqa: E402  (step-1 runner)

spec = importlib.util.spec_from_file_location("cases2b", os.path.join(HERE, "cases.py"))
cases2b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cases2b)

if __name__ == "__main__":
    rc.CASES = cases2b.CASES
    rc.RUNS = os.path.join(HERE, "runs")
    rc.main()
