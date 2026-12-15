"""Small deterministic checks using the bundled solver. No mission simulation."""
import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def urban_states():
    import numpy as np
    from scipy.ndimage import label
    from workload import MAPS, map_mask
    from structure import verify, district_fields

    rng = np.random.default_rng(270472)
    for mid in MAPS:
        mask = map_mask(mid)
        assert mask.shape == (60, 60)
        # Sample only the main connected component. Keep the complete mask.
        labels, _ = label(~mask)
        region = 1 + np.argmax(np.bincount(labels.ravel())[1:])
        cells = np.flatnonzero(labels.ravel() == region)
        width = mask.shape[1]
        sites = tuple((int(q % width), int(q // width))
                      for q in rng.choice(cells, 12, replace=False))
        adj, codes, dist, _, _ = district_fields(mask.shape, mask.tobytes(), sites)
        counts = np.zeros(4, dtype=np.int64)
        for trial in range(32):
            # A local sample stresses shared cells while retaining full-map distances.
            center = rng.choice(cells)
            radius = np.maximum(abs(cells % width - center % width),
                                abs(cells // width - center // width))
            local = cells[np.argsort(radius, kind='stable')[:12]]
            pos = rng.choice(local, 5, replace=False).astype(np.int32)
            goals = rng.integers(0, len(sites), len(pos), dtype=np.int32)
            if trial % 2 == 0:
                goals[:] = goals[0]
            weights = rng.integers(1, 6, len(pos)).astype(float)
            j, m, i, edges, _, size = verify((pos, adj, codes, width, dist, goals, weights))
            counts += [size, i > m, m > j, edges > 0]
        print(mid, '32 states, enumerations, I>M, M>J, extra-edge states:', *counts)


def main():
    if not __debug__:
        raise RuntimeError("Keep Python assertions enabled.")
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS',
                'NUMBA_NUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
    sys.dont_write_bytecode = True
    with tempfile.TemporaryDirectory(prefix='t4-structure-') as cache:
        os.environ['NUMBA_CACHE_DIR'] = cache
        import structure
        import test_recovery
        import test_affect
        import test_option
        import recovery, dispatch_rollout, recourse
        assert Path(recovery.__file__).resolve() == ROOT / 'recovery.py'
        for module in (dispatch_rollout, recourse):
            assert Path(module.__file__).resolve().parent == ROOT / 'src'
        tasks = {
            'structure': (structure.verify_geometry, structure.examples, structure.random_cases),
            'test_recovery': (test_recovery.test_examples, test_recovery.test_random),
            'structure_city': (urban_states,),
            'test_affect': (test_affect.test_search,),
            'test_option': (test_option.test_option,),
        }
        for name, checks in tasks.items():
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                for check in checks:
                    check()
                print('PASS', name)
            print(output.getvalue(), end='', flush=True)
            if '--save' in sys.argv:
                (ROOT / 'results').mkdir(exist_ok=True)
                (ROOT / 'results' / (name + '.txt')).write_text(output.getvalue(), encoding='utf8')


if __name__ == '__main__':
    main()
