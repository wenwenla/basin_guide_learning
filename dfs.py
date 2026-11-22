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
              bound='lp', is_open=False, *, route_costs=None):
    """Recombine CPU candidates, optionally using precomputed route-end costs.

    route_costs has shape [S*A*B,N], with each route's cost at its last customer
    position and zeros elsewhere. Supply it for integer/custom distance metrics;
    the native backend then uses those exact costs instead of Euclidean geometry.
    """
    instances = len(coordinates) // augmentations
    candidates = len(permutations) // instances
    geometry = coordinates
    if route_costs is not None:
        route_costs = np.asarray(route_costs)
        if route_costs.shape != np.shape(permutations):
            raise ValueError('route_costs must have the same shape as permutations')
        if not np.isfinite(route_costs).all() or (route_costs < 0).any():
            raise ValueError('route_costs must be finite and nonnegative')
        ends = np.concatenate([np.asarray(starts)[:,1:].astype(bool),
                               np.ones((len(starts),1),dtype=bool)],axis=1)
        if np.any(route_costs[~ends] != 0):
            raise ValueError('route_costs must be zero outside route ends')
        if not np.allclose(route_costs.sum(1), np.asarray(costs), rtol=1e-6, atol=1e-6):
            raise ValueError('route_costs do not sum to candidate costs')
        geometry = route_costs
    order = np.argsort(np.asarray(costs).reshape(candidates, instances).T,
                       axis=1, kind='stable').astype(np.int64)
    result = solve_route_pools_fused(
        permutations, starts, geometry, order, candidates, augmentations,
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
