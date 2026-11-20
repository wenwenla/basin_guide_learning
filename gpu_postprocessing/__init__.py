"""GPU Split and bounded refinement for the paper's sixteen VRP variants.

Data layout: [base_batch, customers + 1, 7], columns x/y/signed demand/
window start/window end/service duration/route-length limit. Permutations
contain customer indices 1..N, in sample-major order over the base batch.
The move budget counts accepted cross-route moves, excluding intra-route 2-opt.
DFS recombination is a separate CPU stage and is not part of this package.
"""
from .gpu_summary import gpu_optimized_unified
from .gpu_dp import gpu_dp_only, gpu_dp_split, gpu_dp_split_chunked
from .gpu_engine import gpu_unified_move
from .gpu_utils import GPUCrossResult, GPUPostprocessResult, GPUSplitResult, GPUTwoOptResult

# Flags: open routes, backhauls, length limits, time windows.
VARIANT_FLAGS = {
    'CVRP': (False, False, False, False),
    'OVRP': (True, False, False, False),
    'OVRPB': (True, True, False, False),
    'OVRPBL': (True, True, True, False),
    'OVRPBLTW': (True, True, True, True),
    'OVRPBTW': (True, True, False, True),
    'OVRPL': (True, False, True, False),
    'OVRPLTW': (True, False, True, True),
    'OVRPTW': (True, False, False, True),
    'VRPB': (False, True, False, False),
    'VRPBL': (False, True, True, False),
    'VRPBLTW': (False, True, True, True),
    'VRPBTW': (False, True, False, True),
    'VRPL': (False, False, True, False),
    'VRPLTW': (False, False, True, True),
    'VRPTW': (False, False, False, True),
}


def postprocess_variant(variant, data, permutations, **kwargs):
    """Apply the shared implementation specialized to the requested variant."""
    try:
        flags = VARIANT_FLAGS[variant.upper()]
    except KeyError as error:
        raise ValueError(f"unknown VRP variant: {variant!r}") from error
    return gpu_optimized_unified(data, permutations, flags, **kwargs)


__all__ = [
    "postprocess_variant", "VARIANT_FLAGS", "gpu_dp_only", "gpu_dp_split",
    "gpu_dp_split_chunked", "gpu_unified_move", "GPUCrossResult",
    "GPUPostprocessResult", "GPUSplitResult", "GPUTwoOptResult",
]
