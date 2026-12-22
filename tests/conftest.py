"""Run from the repo root:  .venv\\Scripts\\python -m pytest tests

Tests marked xfail(strict) document known bugs: when the bug is fixed the test
"unexpectedly passes" and fails the suite, which is the cue to remove the mark.
"""
import os
import sys

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")  # must be set before numpy/torch are imported
_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.dirname(_here)]
