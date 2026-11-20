"""GPU intra-route 2-opt kernels and deterministic descent."""

from __future__ import annotations

from typing import Sequence

import torch
import triton
import triton.language as tl

from .gpu_dp import gpu_dp_split
from .gpu_utils import (
    GPUSplitResult,
    GPUTwoOptResult,
    _euclidean_distance,
    _lookup_or_euclidean_distance,
)


@triton.jit
def _cvrp_two_opt_compact_tile_kernel(
    data_ptr,
    distance_matrix_ptr,
    permutation_ptr,
    route_id_ptr,
    route_begin_ptr,
    route_end_ptr,
    last_positive_ptr,
    first_negative_ptr,
    route_cost_ptr,
    tile_delta_ptr,
    tile_candidate_ptr,
    n_customers: tl.constexpr,
    data_batch_size: tl.constexpr,
    shared_static_data: tl.constexpr,
    max_span: tl.constexpr,
    tile_size: tl.constexpr,
    n_tiles: tl.constexpr,
    is_open: tl.constexpr,
    has_backhaul: tl.constexpr,
    has_length_limit: tl.constexpr,
    use_fp64: tl.constexpr,
    use_distance_matrix: tl.constexpr,
):
    """Compact O(1)-per-pair 2-opt for capacity/path-length variants."""
    batch_id = tl.program_id(0)
    tile_id = tl.program_id(1)
    lanes = tl.arange(0, tile_size)
    encoded = tile_id * tile_size + lanes
    left = encoded // max_span
    offset = encoded - left * max_span + 1
    right = left + offset
    valid = encoded < n_customers * max_span
    valid &= left < n_customers
    valid &= right < n_customers
    base = batch_id * n_customers
    data_batch_id = batch_id % data_batch_size if shared_static_data else batch_id
    data_base = data_batch_id * (n_customers + 1) * 7
    distance_base = data_batch_id * (n_customers + 1) * (n_customers + 1)
    route_begin = tl.load(
        route_begin_ptr + base + left,
        mask=valid,
        other=0,
    )
    route_end = tl.load(
        route_end_ptr + base + left,
        mask=valid,
        other=0,
    )
    valid &= right <= route_end
    if has_backhaul:
        route_id = tl.load(
            route_id_ptr + base + left,
            mask=valid,
            other=0,
        )
        phase_offset = base + route_id
        last_positive = tl.load(
            last_positive_ptr + phase_offset,
            mask=valid,
            other=-1,
        )
        first_negative = tl.load(
            first_negative_ptr + phase_offset,
            mask=valid,
            other=n_customers,
        )
        # A valid VRPB route has the form linehauls, optional zero-demand
        # customers, then backhauls.  Reversal breaks that order exactly when
        # its interval contains both signs.
        valid &= ~((left <= last_positive) & (right >= first_negative))
    if not is_open:
        # Reversing an entire closed symmetric route is cost-neutral.  In
        # float32 cancellation can look weakly improving and flip forever.
        valid &= ~((left == route_begin) & (right == route_end))
    previous = tl.load(
        permutation_ptr + base + left - 1,
        mask=valid & (left > route_begin),
        other=0,
    )
    left_node = tl.load(
        permutation_ptr + base + left,
        mask=valid,
        other=0,
    )
    right_node = tl.load(
        permutation_ptr + base + right,
        mask=valid,
        other=0,
    )
    next_node = tl.load(
        permutation_ptr + base + right + 1,
        mask=valid & (right < route_end),
        other=0,
    )
    delta = (
        _lookup_or_euclidean_distance(
            data_ptr, distance_matrix_ptr, data_base, distance_base,
            previous, right_node, valid, n_customers + 1,
            use_fp64, use_distance_matrix,
        )
        - _lookup_or_euclidean_distance(
            data_ptr, distance_matrix_ptr, data_base, distance_base,
            previous, left_node, valid, n_customers + 1,
            use_fp64, use_distance_matrix,
        )
    )
    has_next_edge = right < route_end
    if not is_open:
        has_next_edge = has_next_edge | True
    delta += tl.where(
        has_next_edge,
        _lookup_or_euclidean_distance(
            data_ptr, distance_matrix_ptr, data_base, distance_base,
            left_node, next_node, valid, n_customers + 1,
            use_fp64, use_distance_matrix,
        )
        - _lookup_or_euclidean_distance(
            data_ptr, distance_matrix_ptr, data_base, distance_base,
            right_node, next_node, valid, n_customers + 1,
            use_fp64, use_distance_matrix,
        ),
        0.0,
    )
    if has_length_limit:
        current_cost = tl.load(
            route_cost_ptr + base + route_end,
            mask=valid,
            other=float("inf"),
        )
        distance_limit = tl.load(data_ptr + data_base + 6)
        if use_fp64:
            distance_limit = distance_limit.to(tl.float64)
        valid &= current_cost + delta <= distance_limit + 1.0e-6
    score = tl.where(valid & (delta < -1.0e-7), delta, float("inf"))
    selected_delta = tl.min(score, axis=0)
    selected_lane = tl.argmin(score, axis=0, tie_break_left=True)
    selected_encoded = tile_id * tile_size + selected_lane
    selected_left = selected_encoded // max_span
    selected_right = (
        selected_left + selected_encoded - selected_left * max_span + 1
    )
    output_offset = batch_id * n_tiles + tile_id
    tl.store(tile_delta_ptr + output_offset, selected_delta)
    tl.store(
        tile_candidate_ptr + output_offset,
        selected_left * n_customers + selected_right,
    )

@triton.jit
def _vrpb_phase_extrema_kernel(
    data_ptr,
    permutation_ptr,
    route_id_ptr,
    last_positive_ptr,
    first_negative_ptr,
    n_customers: tl.constexpr,
    data_batch_size: tl.constexpr,
    shared_static_data: tl.constexpr,
    block_n: tl.constexpr,
    block_routes: tl.constexpr,
):
    """Build per-route VRPB phase boundaries with fixed-order reductions."""
    batch_id = tl.program_id(0)
    positions = tl.arange(0, block_n)
    valid = positions < n_customers
    base = batch_id * n_customers
    data_batch_id = batch_id % data_batch_size if shared_static_data else batch_id
    data_base = data_batch_id * (n_customers + 1) * 7
    nodes = tl.load(
        permutation_ptr + base + positions,
        mask=valid,
        other=0,
    )
    demands = tl.load(
        data_ptr + data_base + nodes * 7 + 2,
        mask=valid,
        other=0.0,
    )
    route_ids = tl.load(
        route_id_ptr + base + positions,
        mask=valid,
        other=-1,
    )
    routes = tl.arange(0, block_routes)
    belongs = route_ids[None, :] == routes[:, None]
    route_last_positive = tl.max(
        tl.where(
            valid[None, :]
            & belongs
            & (demands[None, :] > 1.0e-6),
            positions[None, :],
            -1,
        ),
        axis=1,
    )
    route_first_negative = tl.min(
        tl.where(
            valid[None, :]
            & belongs
            & (demands[None, :] < -1.0e-6),
            positions[None, :],
            n_customers,
        ),
        axis=1,
    )
    tl.store(
        last_positive_ptr + base + routes,
        route_last_positive,
        mask=routes < n_customers,
    )
    tl.store(
        first_negative_ptr + base + routes,
        route_first_negative,
        mask=routes < n_customers,
    )

@triton.jit
def _two_opt_reduce_kernel(
    tile_delta_ptr,
    tile_candidate_ptr,
    best_delta_ptr,
    best_left_ptr,
    best_right_ptr,
    n_customers: tl.constexpr,
    n_tiles: tl.constexpr,
    block_tiles: tl.constexpr,
):
    batch_id = tl.program_id(0)
    tiles = tl.arange(0, block_tiles)
    valid = tiles < n_tiles
    deltas = tl.load(
        tile_delta_ptr + batch_id * n_tiles + tiles,
        mask=valid,
        other=float("inf"),
    )
    selected_delta = tl.min(deltas, axis=0)
    selected_tile = tl.argmin(deltas, axis=0, tie_break_left=True)
    encoded = tl.load(
        tile_candidate_ptr + batch_id * n_tiles + selected_tile,
    )
    has_move = selected_delta < -1.0e-7
    tl.store(
        best_delta_ptr + batch_id,
        tl.where(has_move, selected_delta, 0.0),
    )
    tl.store(
        best_left_ptr + batch_id,
        tl.where(has_move, encoded // n_customers, -1),
    )
    tl.store(
        best_right_ptr + batch_id,
        tl.where(has_move, encoded % n_customers, -1),
    )

@triton.jit
def _apply_two_opt_kernel(
    input_permutation_ptr,
    output_permutation_ptr,
    best_left_ptr,
    best_right_ptr,
    n_customers: tl.constexpr,
    block_n: tl.constexpr,
):
    batch_id = tl.program_id(0)
    positions = tl.arange(0, block_n)
    valid_position = positions < n_customers
    base = batch_id * n_customers
    left = tl.load(best_left_ptr + batch_id)
    right = tl.load(best_right_ptr + batch_id)
    has_move = left >= 0
    mapped = tl.where(
        has_move & (positions >= left) & (positions <= right),
        left + right - positions,
        positions,
    )
    value = tl.load(
        input_permutation_ptr + base + mapped,
        mask=valid_position,
        other=0,
    )
    tl.store(
        output_permutation_ptr + base + positions,
        value,
        mask=valid_position,
    )

@triton.jit
def _apply_two_opt_cvrp_kernel(
    input_permutation_ptr,
    output_permutation_ptr,
    total_cost_ptr,
    move_count_ptr,
    best_delta_ptr,
    best_left_ptr,
    best_right_ptr,
    n_customers: tl.constexpr,
    block_n: tl.constexpr,
):
    """Apply a CVRP reversal and update scalar state in one launch."""
    batch_id = tl.program_id(0)
    positions = tl.arange(0, block_n)
    valid_position = positions < n_customers
    base = batch_id * n_customers
    left = tl.load(best_left_ptr + batch_id)
    right = tl.load(best_right_ptr + batch_id)
    has_move = left >= 0
    mapped = tl.where(
        has_move & (positions >= left) & (positions <= right),
        left + right - positions,
        positions,
    )
    value = tl.load(
        input_permutation_ptr + base + mapped,
        mask=valid_position,
        other=0,
    )
    tl.store(
        output_permutation_ptr + base + positions,
        value,
        mask=valid_position,
    )
    delta = tl.load(best_delta_ptr + batch_id)
    total_cost = tl.load(total_cost_ptr + batch_id)
    # Every program owns one solution but contains ``block_n`` lanes.  Only
    # lane zero may update scalar state; letting every lane write the same
    # address creates a read-modify-write race and can apply a delta more
    # than once on large inference batches.
    scalar_lane = positions == 0
    tl.store(
        total_cost_ptr + batch_id + positions * 0,
        total_cost + delta,
        mask=has_move & scalar_lane,
    )
    move_count = tl.load(move_count_ptr + batch_id)
    tl.store(
        move_count_ptr + batch_id + positions * 0,
        move_count + 1,
        mask=has_move & scalar_lane,
    )

@triton.jit
def _finalize_two_opt_kernel(
    route_end_ptr,
    route_cost_ptr,
    total_cost_ptr,
    move_count_ptr,
    best_delta_ptr,
    best_left_ptr,
    n_customers: tl.constexpr,
):
    batch_id = tl.program_id(0)
    base = batch_id * n_customers
    left = tl.load(best_left_ptr + batch_id)
    has_move = left >= 0
    delta = tl.load(best_delta_ptr + batch_id)
    route_end = tl.load(
        route_end_ptr + base + left,
        mask=has_move,
        other=0,
    )
    old_route_cost = tl.load(
        route_cost_ptr + base + route_end,
        mask=has_move,
        other=0.0,
    )
    tl.store(
        route_cost_ptr + base + route_end,
        old_route_cost + delta,
        mask=has_move,
    )
    total_cost = tl.load(total_cost_ptr + batch_id)
    tl.store(
        total_cost_ptr + batch_id,
        total_cost + delta,
        mask=has_move,
    )
    move_count = tl.load(move_count_ptr + batch_id)
    tl.store(
        move_count_ptr + batch_id,
        move_count + 1,
        mask=has_move,
    )

def gpu_two_opt_descent(
    data: torch.Tensor,
    permutations: torch.Tensor,
    flags: Sequence[bool],
    split: GPUSplitResult | None = None,
    precision: str = "float32",
    max_iterations: int = 4096,
    tile_size: int = 256,
    candidate_num_warps: int = 8,
    distance_matrix: torch.Tensor | None = None,
) -> GPUTwoOptResult:
    """Run exact best-improvement intra-route 2-opt on CUDA.

    The candidate matrix is never materialized.  Each tile evaluates a fixed
    subset of candidate pairs and emits one best move, followed by a second
    per-solution reduction.  The implementation is intentionally restricted
    to non-TW variants and scores each reversal from compact summaries.

    A host-side convergence check is retained in this implementation; a
    fixed-iteration CUDA graph is the later training-throughput variant.
    """
    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive")
    if tile_size <= 0 or tile_size & (tile_size - 1):
        raise ValueError("tile_size must be a positive power of two")
    if tile_size > 1024:
        raise ValueError("tile_size must not exceed 1024")
    if candidate_num_warps not in (1, 2, 4, 8):
        raise ValueError("candidate_num_warps must be 1, 2, 4, or 8")
    if precision not in ("float32", "float64"):
        raise ValueError("precision must be 'float32' or 'float64'")
    if bool(flags[3]):
        raise ValueError(
            "TW route-scanning 2-opt was removed; use gpu_optimized_unified"
        )
    data = data.contiguous()
    permutations = permutations.to(torch.int32).contiguous()
    batch, n_customers = permutations.shape
    if split is None:
        split = gpu_dp_split(
            data, permutations, flags, precision=precision
        )
    expected_dtype = (
        torch.float64 if precision == "float64" else torch.float32
    )
    if split.costs.dtype != expected_dtype:
        raise TypeError("split precision does not match requested precision")
    use_distance_matrix = distance_matrix is not None
    if use_distance_matrix:
        expected_shape = (
            data.shape[0], n_customers + 1, n_customers + 1
        )
        if distance_matrix.shape != expected_shape:
            raise ValueError(
                f"distance_matrix must have shape {expected_shape}"
            )
        if distance_matrix.dtype != expected_dtype:
            raise TypeError("distance_matrix precision does not match split")
        if distance_matrix.device != data.device:
            raise ValueError("distance_matrix must be on the data device")
        distance_matrix = distance_matrix.contiguous()
    else:
        distance_matrix = torch.empty(
            1, dtype=expected_dtype, device=data.device
        )

    use_vrpb_compact = bool(flags[1])
    use_vrpl_compact = bool(flags[2])
    max_route_length = int(
        (split.route_ends - split.route_begins + 1).max().item()
    )
    max_span = min(
        n_customers - 1,
        triton.next_power_of_2(max(1, max_route_length - 1)),
    )
    candidate_count = n_customers * max_span
    effective_tile_size = 512
    n_tiles = triton.cdiv(candidate_count, effective_tile_size)
    block_tiles = triton.next_power_of_2(n_tiles)
    block_n = triton.next_power_of_2(n_customers)
    current_permutations = permutations.clone()
    next_permutations = torch.empty_like(current_permutations)
    costs = split.costs.clone()
    route_costs_at_end = split.route_costs_at_end.clone()
    move_counts = torch.zeros(
        batch, dtype=torch.int32, device=data.device
    )
    tile_deltas = torch.empty(
        (batch, n_tiles), dtype=expected_dtype, device=data.device
    )
    tile_candidates = torch.empty(
        (batch, n_tiles), dtype=torch.int32, device=data.device
    )
    best_deltas = torch.empty(
        batch, dtype=expected_dtype, device=data.device
    )
    best_left = torch.empty(
        batch, dtype=torch.int32, device=data.device
    )
    best_right = torch.empty(
        batch, dtype=torch.int32, device=data.device
    )
    if use_vrpb_compact:
        # Route boundaries do not change during intra-route 2-opt.
        route_ids = (
            split.route_starts.to(torch.int32).cumsum(
                dim=1, dtype=torch.int32
            )
            - 1
        ).contiguous()
        last_positive = torch.empty(
            (batch, n_customers), dtype=torch.int32, device=data.device
        )
        first_negative = torch.empty_like(last_positive)
        phase_route_slots = triton.next_power_of_2(
            int(split.route_counts.max().item())
        )
    else:
        route_ids = torch.empty(1, dtype=torch.int32, device=data.device)
        last_positive = torch.empty(
            1, dtype=torch.int32, device=data.device
        )
        first_negative = torch.empty_like(last_positive)
        phase_route_slots = 1

    accepted_iterations = 0
    converged = False
    for _ in range(max_iterations):
        if use_vrpb_compact:
            _vrpb_phase_extrema_kernel[(batch,)](
                data,
                current_permutations,
                route_ids,
                last_positive,
                first_negative,
                n_customers=n_customers,
                data_batch_size=data.shape[0],
                shared_static_data=data.shape[0] != batch,
                block_n=block_n,
                block_routes=phase_route_slots,
                num_warps=4,
            )
        _cvrp_two_opt_compact_tile_kernel[(batch, n_tiles)](
            data,
            distance_matrix,
            current_permutations,
            route_ids,
            split.route_begins,
            split.route_ends,
            last_positive,
            first_negative,
            route_costs_at_end,
            tile_deltas,
            tile_candidates,
            n_customers=n_customers,
            data_batch_size=data.shape[0],
            shared_static_data=data.shape[0] != batch,
            max_span=max_span,
            tile_size=effective_tile_size,
            n_tiles=n_tiles,
            is_open=bool(flags[0]),
            has_backhaul=use_vrpb_compact,
            has_length_limit=use_vrpl_compact,
            use_fp64=precision == "float64",
            use_distance_matrix=use_distance_matrix,
            num_warps=candidate_num_warps,
        )
        _two_opt_reduce_kernel[(batch,)](
            tile_deltas,
            tile_candidates,
            best_deltas,
            best_left,
            best_right,
            n_customers=n_customers,
            n_tiles=n_tiles,
            block_tiles=block_tiles,
            num_warps=1,
        )
        if not bool((best_left >= 0).any().item()):
            converged = True
            break
        if (
            not bool(flags[0])
            and not use_vrpl_compact
        ):
            _apply_two_opt_cvrp_kernel[(batch,)](
                current_permutations,
                next_permutations,
                costs,
                move_counts,
                best_deltas,
                best_left,
                best_right,
                n_customers=n_customers,
                block_n=block_n,
                num_warps=1 if block_n <= 32 else 2,
            )
        else:
            _apply_two_opt_kernel[(batch,)](
                current_permutations,
                next_permutations,
                best_left,
                best_right,
                n_customers=n_customers,
                block_n=block_n,
                num_warps=1 if block_n <= 32 else 2,
            )
            _finalize_two_opt_kernel[(batch,)](
                split.route_ends,
                route_costs_at_end,
                costs,
                move_counts,
                best_deltas,
                best_left,
                n_customers=n_customers,
                num_warps=1,
            )
        current_permutations, next_permutations = (
            next_permutations,
            current_permutations,
        )
        accepted_iterations += 1
    if not converged:
        raise RuntimeError(
            f"2-opt descent did not converge in {max_iterations} iterations"
        )
    return GPUTwoOptResult(
        costs=costs,
        permutations=current_permutations,
        route_starts=split.route_starts,
        route_counts=split.route_counts,
        route_begins=split.route_begins,
        route_ends=split.route_ends,
        route_costs_at_end=route_costs_at_end,
        move_counts=move_counts,
        iterations=accepted_iterations,
    )
