"""Versioned TR-C experiments. Import before numpy or the frozen engine."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'trc_runs'
threads = ['OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMBA_NUM_THREADS']
os.environ.update({k:'1' for k in threads}, QUICK='1', Q_VAC='1',
                  RCSR_REFERENCE=str(ROOT/'simulator'), NUMBA_CACHE_DIR=str(RUNS/'cache'))
sys.path[:0] = [str(ROOT/'engine'),str(ROOT/'engine'/'src')]
if not __debug__ or sys.version_info[:2] != (3,10):
    raise RuntimeError('Use CPython 3.10 with assertions on')
