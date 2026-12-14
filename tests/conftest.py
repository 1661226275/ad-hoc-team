"""Single-threaded BLAS / OpenMP for the tests, as in scripts/run.py: the networks are tiny, and on
a many-core machine the default thread pools make every small matrix product far slower.
Must run before numpy / torch are imported, which is why it lives in conftest.py."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
