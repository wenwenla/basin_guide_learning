"""C++ route recombination; candidates are [sample, augmentation, instance].

Build from the repository root (pybind11 and HiGHS SDK required):
  cmake -S paper/codes/cpp -B paper/codes/cpp/build -DCMAKE_PREFIX_PATH="$PWD/codes/third_party"
  cmake --build paper/codes/cpp/build -j2

Pool size counts unique customer sets,
not candidate solutions. A proof is only relative to the retained route pool.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / 'cpp' / 'build'))
try:
    from _basin_dfs import solve_route_pools_fused
except ImportError as error:
    raise ImportError('Build paper/codes/cpp with CMake and the HiGHS SDK before enabling --dfs') from error


def recombine(permutations, starts, costs, coordinates, augmentations,
              pool_size=3200, seconds=10., workers=16, node_limit=0,
              bound='lp', is_open=False):
    """All inputs are CPU arrays; use the same coordinates as GPU refinement."""
    instances = len(coordinates) // augmentations
    candidates = len(permutations) // instances
    order = np.argsort(np.asarray(costs).reshape(candidates, instances).T,
                       axis=1, kind='stable').astype(np.int64)
    result = solve_route_pools_fused(
        permutations, starts, coordinates, order, candidates, augmentations,
        workers, seconds, node_limit, bound, is_open, pool_size)
    if not result['highs_available'] or np.any(result['lp_fallback']):
        raise RuntimeError('HiGHS LP bound unavailable or failed; refusing weaker fallback')
    # Bounds and objectives use FP64 distances; GPU source scores may use FP32.
    if np.any(result['costs'] > result['source_costs'] + 1e-9):
        raise RuntimeError('DFS worsened the initial feasible solution')
    return {key: result[key] for key in (
        'costs', 'permutations', 'route_starts', 'source_costs',
        'bound_objectives', 'unique_counts', 'extracted_counts',
        'expanded_states', 'proven_optimal', 'lp_seconds', 'search_seconds')}
