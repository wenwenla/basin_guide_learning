"""GPU-native exact generalized DP Split.

The implementation keeps every candidate in a fixed-shape representation:

* ``permutations[B, N]`` stores the customer order;
* ``route_starts[B, N]`` marks the first customer of every route.

No candidate-level tensor is copied to CPU.  The initial implementation covers
the unconstrained route-count objective used by the formal 16-task evaluation.
Exact target-route-count and vehicle-first modes remain explicit future work.
"""

from __future__ import annotations

from typing import Sequence

import torch
import triton
import triton.language as tl

from .gpu_utils import (
    GPUPostprocessResult,
    GPUSplitResult,
    _lookup_or_euclidean_distance,
)


@triton.jit
def _segment_cost_kernel(
    data_ptr,
    distance_matrix_ptr,
    permutation_ptr,
    segment_ptr,
    n_customers: tl.constexpr,
    data_batch_size: tl.constexpr,
    candidate_offset: tl.constexpr,
    shared_static_data: tl.constexpr,
    block_n: tl.constexpr,
    is_open: tl.constexpr,
    has_backhaul: tl.constexpr,
    has_length_limit: tl.constexpr,
    has_time_windows: tl.constexpr,
    use_fp64: tl.constexpr,
    use_distance_matrix: tl.constexpr,
):
    """Compute every feasible contiguous-route cost for one candidate."""
    batch_id = tl.program_id(0)
    starts = tl.arange(0, block_n)
    valid_start = starts < n_customers
    data_stride = (n_customers + 1) * 7
    permutation_stride = n_customers
    segment_stride = n_customers * (n_customers + 1)
    if shared_static_data:
        data_batch_id = (batch_id + candidate_offset) % data_batch_size
    else:
        data_batch_id = batch_id + candidate_offset
    data_base = data_batch_id * data_stride
    distance_base = data_batch_id * (n_customers + 1) * (n_customers + 1)
    permutation_base = batch_id * permutation_stride
    segment_base = batch_id * segment_stride

    if use_fp64:
        linehaul = tl.zeros((block_n,), dtype=tl.float64)
        backhaul = tl.zeros((block_n,), dtype=tl.float64)
        travel = tl.zeros((block_n,), dtype=tl.float64)
        arrival = tl.zeros((block_n,), dtype=tl.float64)
    else:
        linehaul = tl.zeros((block_n,), dtype=tl.float32)
        backhaul = tl.zeros((block_n,), dtype=tl.float32)
        travel = tl.zeros((block_n,), dtype=tl.float32)
        arrival = tl.zeros((block_n,), dtype=tl.float32)
    backhaul_stage = tl.zeros((block_n,), dtype=tl.int1)
    alive = valid_start
    inf = float("inf")

    for end in range(n_customers):
        client = tl.load(permutation_ptr + permutation_base + end)
        demand = tl.load(data_ptr + data_base + client * 7 + 2)
        if use_fp64:
            demand = demand.to(tl.float64)
        active = alive & valid_start & (starts <= end)

        is_negative = demand < -1.0e-6
        is_positive = demand > 1.0e-6
        order_violation = (
            active & has_backhaul & backhaul_stage & is_positive
        )
        backhaul_stage = tl.where(
            active & is_negative, True, backhaul_stage
        )
        linehaul = tl.where(
            active & ~is_negative, linehaul + demand, linehaul
        )
        backhaul = tl.where(
            active & is_negative, backhaul - demand, backhaul
        )
        capacity_violation = active & (
            (linehaul > 1.0 + 1.0e-6)
            | (backhaul > 1.0 + 1.0e-6)
        )

        previous = tl.where(
            starts == end,
            0,
            tl.load(
                permutation_ptr + permutation_base + end - 1,
                mask=end > 0,
                other=0,
            ),
        )
        edge = _lookup_or_euclidean_distance(
            data_ptr, distance_matrix_ptr, data_base, distance_base,
            previous, client, active, n_customers + 1,
            use_fp64, use_distance_matrix,
        )
        travel = tl.where(active, travel + edge, travel)
        arrival = tl.where(active, arrival + edge, arrival)

        tw_violation = tl.zeros((block_n,), dtype=tl.int1)
        if has_time_windows:
            ready = tl.load(data_ptr + data_base + client * 7 + 3)
            due = tl.load(data_ptr + data_base + client * 7 + 4)
            service = tl.load(data_ptr + data_base + client * 7 + 5)
            if use_fp64:
                ready = ready.to(tl.float64)
                due = due.to(tl.float64)
                service = service.to(tl.float64)
            tw_violation = active & (arrival > due + 1.0e-6)
            departure = tl.maximum(arrival, ready) + service
            arrival = tl.where(active & ~tw_violation, departure, arrival)

        alive = alive & ~order_violation & ~capacity_violation & ~tw_violation
        route_cost = travel
        if not is_open:
            depot = tl.zeros((block_n,), dtype=tl.int32)
            route_cost += _lookup_or_euclidean_distance(
                data_ptr, distance_matrix_ptr, data_base, distance_base,
                client, depot, active, n_customers + 1,
                use_fp64, use_distance_matrix,
            )
        if has_length_limit:
            distance_limit = tl.load(data_ptr + data_base + 6)
            if use_fp64:
                distance_limit = distance_limit.to(tl.float64)
            alive = alive & ~(active & (route_cost > distance_limit + 1.0e-6))

        output_offset = (
            segment_base + starts * (n_customers + 1) + end + 1
        )
        value = tl.where(alive & valid_start & (starts <= end), route_cost, inf)
        tl.store(segment_ptr + output_offset, value, mask=valid_start)


@triton.jit
def _split_dp_kernel(
    segment_ptr,
    cost_ptr,
    predecessor_ptr,
    n_customers: tl.constexpr,
    block_np1: tl.constexpr,
    use_fp64: tl.constexpr,
):
    """Shortest path over the acyclic Split graph."""
    batch_id = tl.program_id(0)
    positions = tl.arange(0, block_np1)
    if use_fp64:
        best = tl.where(
            positions == 0,
            0.0,
            float("inf"),
        ).to(tl.float64)
    else:
        best = tl.where(
            positions == 0,
            0.0,
            float("inf"),
        ).to(tl.float32)
    segment_base = batch_id * n_customers * (n_customers + 1)
    predecessor_base = batch_id * (n_customers + 1)

    tl.store(predecessor_ptr + predecessor_base, 0)
    for end in range(1, n_customers + 1):
        valid = positions < end
        segment = tl.load(
            segment_ptr
            + segment_base
            + positions * (n_customers + 1)
            + end,
            mask=positions < n_customers,
            other=float("inf"),
        )
        candidate = tl.where(valid, best + segment, float("inf"))
        selected_cost = tl.min(candidate, axis=0)
        selected_start = tl.argmin(candidate, axis=0, tie_break_left=True)
        best = tl.where(positions == end, selected_cost, best)
        tl.store(
            predecessor_ptr + predecessor_base + end,
            selected_start,
        )

    tl.store(cost_ptr + batch_id, tl.sum(
        tl.where(positions == n_customers, best, 0.0), axis=0
    ))


@triton.jit
def _backtrack_kernel(
    predecessor_ptr,
    segment_ptr,
    route_start_ptr,
    route_count_ptr,
    route_cost_ptr,
    n_customers: tl.constexpr,
):
    """Backtrack Split predecessors without leaving the GPU."""
    batch_id = tl.program_id(0)
    predecessor_base = batch_id * (n_customers + 1)
    segment_base = batch_id * n_customers * (n_customers + 1)
    route_start_base = batch_id * n_customers
    end = n_customers
    count = 0
    for _ in range(n_customers):
        active = end > 0
        start = tl.load(
            predecessor_ptr + predecessor_base + end,
            mask=active,
            other=0,
        )
        tl.store(
            route_start_ptr + route_start_base + start,
            1,
            mask=active,
        )
        route_cost = tl.load(
            segment_ptr
            + segment_base
            + start * (n_customers + 1)
            + end,
            mask=active,
            other=0.0,
        )
        tl.store(
            route_cost_ptr + route_start_base + end - 1,
            route_cost,
            mask=active,
        )
        count += active.to(tl.int32)
        end = tl.where(active, start, 0)
    tl.store(route_count_ptr + batch_id, count)


@triton.jit
def _route_bounds_kernel(
    route_start_ptr,
    route_begin_ptr,
    route_end_ptr,
    n_customers: tl.constexpr,
):
    """Expand route-start markers to begin/end indices for every position."""
    batch_id = tl.program_id(0)
    base = batch_id * n_customers
    current_begin = 0
    for position in range(n_customers):
        is_start = tl.load(route_start_ptr + base + position) != 0
        current_begin = tl.where(is_start, position, current_begin)
        tl.store(route_begin_ptr + base + position, current_begin)
    current_end = n_customers - 1
    for reverse_position in range(n_customers):
        position = n_customers - 1 - reverse_position
        next_is_start = tl.load(
            route_start_ptr + base + position + 1,
            mask=position + 1 < n_customers,
            other=1,
        ) != 0
        current_end = tl.where(next_is_start, position, current_end)
        tl.store(route_end_ptr + base + position, current_end)


def gpu_dp_split(
    data: torch.Tensor,
    permutations: torch.Tensor,
    flags: Sequence[bool],
    precision: str = "float32",
    candidate_offset: int = 0,
    shared_static_data: bool | None = None,
    distance_matrix: torch.Tensor | None = None,
) -> GPUSplitResult:
    """Run generalized DP Split entirely on CUDA.

    Args:
        data: Contiguous ``float32[B, N+1, 7]`` tensor.
        permutations: Contiguous integer ``[B, N]`` customer permutations.
        flags: ``(open, backhaul, length_limit, time_window)``.
    """
    if not data.is_cuda or not permutations.is_cuda:
        raise ValueError("data and permutations must be CUDA tensors")
    if data.dtype != torch.float32:
        raise TypeError("data must use float32")
    if permutations.dtype not in (torch.int32, torch.int64):
        raise TypeError("permutations must use int32 or int64")
    if data.ndim != 3 or data.shape[-1] != 7:
        raise ValueError("data must have shape [B, N+1, 7]")
    if permutations.ndim != 2:
        raise ValueError("permutations must have shape [B, N]")
    if data.shape[1] != permutations.shape[1] + 1:
        raise ValueError("data must contain one depot plus N customers")
    if data.shape[0] <= 0:
        raise ValueError("data batch must be non-empty")
    if candidate_offset < 0:
        raise ValueError("candidate_offset must be non-negative")
    if shared_static_data is None:
        shared_static_data = data.shape[0] != permutations.shape[0]
    if len(flags) != 4:
        raise ValueError("flags must contain O, B, L and TW")
    if precision not in ("float32", "float64"):
        raise ValueError("precision must be 'float32' or 'float64'")

    data = data.contiguous()
    permutations = permutations.to(dtype=torch.int32).contiguous()
    batch, n_customers = permutations.shape
    block_n = triton.next_power_of_2(n_customers)
    block_np1 = triton.next_power_of_2(n_customers + 1)
    cost_dtype = torch.float64 if precision == "float64" else torch.float32
    use_distance_matrix = distance_matrix is not None
    if use_distance_matrix:
        expected_shape = (data.shape[0], n_customers + 1, n_customers + 1)
        if distance_matrix.shape != expected_shape:
            raise ValueError(f"distance_matrix must have shape {expected_shape}")
        if distance_matrix.dtype != cost_dtype:
            raise TypeError("distance_matrix precision does not match Split")
        if distance_matrix.device != data.device:
            raise ValueError("distance_matrix must be on the data device")
        distance_matrix = distance_matrix.contiguous()
    else:
        distance_matrix = torch.empty(
            1, dtype=cost_dtype, device=data.device
        )
    segment_costs = torch.full(
        (batch, n_customers, n_customers + 1),
        float("inf"),
        dtype=cost_dtype,
        device=data.device,
    )
    predecessors = torch.empty(
        (batch, n_customers + 1),
        dtype=torch.int32,
        device=data.device,
    )
    costs = torch.empty(batch, dtype=cost_dtype, device=data.device)
    route_starts = torch.zeros(
        (batch, n_customers), dtype=torch.uint8, device=data.device
    )
    route_counts = torch.empty(
        batch, dtype=torch.int32, device=data.device
    )
    route_begins = torch.empty(
        (batch, n_customers), dtype=torch.int32, device=data.device
    )
    route_ends = torch.empty(
        (batch, n_customers), dtype=torch.int32, device=data.device
    )
    route_costs_at_end = torch.zeros(
        (batch, n_customers), dtype=cost_dtype, device=data.device
    )

    _segment_cost_kernel[(batch,)](
        data,
        distance_matrix,
        permutations,
        segment_costs,
        n_customers=n_customers,
        data_batch_size=data.shape[0],
        candidate_offset=candidate_offset,
        shared_static_data=shared_static_data,
        block_n=block_n,
        is_open=bool(flags[0]),
        has_backhaul=bool(flags[1]),
        has_length_limit=bool(flags[2]),
        has_time_windows=bool(flags[3]),
        use_fp64=precision == "float64",
        use_distance_matrix=use_distance_matrix,
        num_warps=1 if block_n <= 32 else 2,
    )
    _split_dp_kernel[(batch,)](
        segment_costs,
        costs,
        predecessors,
        n_customers=n_customers,
        block_np1=block_np1,
        use_fp64=precision == "float64",
        num_warps=1 if block_np1 <= 32 else 2,
    )
    _backtrack_kernel[(batch,)](
        predecessors,
        segment_costs,
        route_starts,
        route_counts,
        route_costs_at_end,
        n_customers=n_customers,
        num_warps=1,
    )
    _route_bounds_kernel[(batch,)](
        route_starts,
        route_begins,
        route_ends,
        n_customers=n_customers,
        num_warps=1,
    )
    return GPUSplitResult(
        costs=costs,
        predecessors=predecessors,
        route_starts=route_starts,
        route_counts=route_counts,
        route_begins=route_begins,
        route_ends=route_ends,
        route_costs_at_end=route_costs_at_end,
    )


def gpu_dp_split_chunked(
    data: torch.Tensor,
    permutations: torch.Tensor,
    flags: Sequence[bool],
    chunk_size: int = 8192,
    precision: str = "float32",
    distance_matrix: torch.Tensor | None = None,
) -> GPUSplitResult:
    """Memory-bounded GPU Split for formal candidate pools.

    A full ``B x N x (N+1)`` segment tensor would consume about 4.08 GiB for
    ``B=400,000`` and ``N=50``.  Chunking keeps the temporary tensor below
    roughly 84 MiB at the default chunk size while all inputs and outputs stay
    on CUDA.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    batch, n_customers = permutations.shape
    if data.shape[0] <= 0 or batch % data.shape[0] != 0:
        raise ValueError(
            "candidate batch must be an integer multiple of data batch"
        )
    if precision not in ("float32", "float64"):
        raise ValueError("precision must be 'float32' or 'float64'")
    cost_dtype = torch.float64 if precision == "float64" else torch.float32
    costs = torch.empty(batch, dtype=cost_dtype, device=data.device)
    predecessors = torch.empty(
        (batch, n_customers + 1), dtype=torch.int32, device=data.device
    )
    route_starts = torch.empty(
        (batch, n_customers), dtype=torch.uint8, device=data.device
    )
    route_counts = torch.empty(
        batch, dtype=torch.int32, device=data.device
    )
    route_begins = torch.empty(
        (batch, n_customers), dtype=torch.int32, device=data.device
    )
    route_ends = torch.empty(
        (batch, n_customers), dtype=torch.int32, device=data.device
    )
    route_costs_at_end = torch.empty(
        (batch, n_customers), dtype=cost_dtype, device=data.device
    )
    for begin in range(0, batch, chunk_size):
        end = min(begin + chunk_size, batch)
        result = gpu_dp_split(
            data,
            permutations[begin:end],
            flags,
            precision=precision,
            candidate_offset=begin,
            shared_static_data=data.shape[0] != batch,
            distance_matrix=distance_matrix,
        )
        costs[begin:end].copy_(result.costs)
        predecessors[begin:end].copy_(result.predecessors)
        route_starts[begin:end].copy_(result.route_starts)
        route_counts[begin:end].copy_(result.route_counts)
        route_begins[begin:end].copy_(result.route_begins)
        route_ends[begin:end].copy_(result.route_ends)
        route_costs_at_end[begin:end].copy_(result.route_costs_at_end)
    return GPUSplitResult(
        costs=costs,
        predecessors=predecessors,
        route_starts=route_starts,
        route_counts=route_counts,
        route_begins=route_begins,
        route_ends=route_ends,
        route_costs_at_end=route_costs_at_end,
    )


def gpu_dp_only(
    data: torch.Tensor,
    permutations: torch.Tensor,
    flags: Sequence[bool],
    *,
    precision: str = "float32",
    split_chunk_size: int = 8192,
) -> GPUPostprocessResult:
    """Return the exact generalized DP Split endpoint without local search.

    This adapter returns the common ``GPUPostprocessResult`` shape so
    training can compute quality rewards and canonical basin IDs through the
    same code path as Move-5 and unified move.  No 2-opt, relocate, swap, OR-opt, or
    cross-route move is evaluated.  The output permutation is therefore the
    policy permutation and only the deterministic route partition changes.
    """
    permutation_tensor = permutations.to(dtype=torch.int32).contiguous()
    split = gpu_dp_split_chunked(
        data,
        permutation_tensor,
        flags,
        chunk_size=split_chunk_size,
        precision=precision,
    )
    zero_moves = torch.zeros(
        permutation_tensor.shape[0],
        dtype=torch.int32,
        device=permutation_tensor.device,
    )
    return GPUPostprocessResult(
        costs=split.costs,
        permutations=permutation_tensor,
        route_starts=split.route_starts,
        route_counts=split.route_counts,
        route_begins=split.route_begins,
        route_ends=split.route_ends,
        route_costs_at_end=split.route_costs_at_end,
        cross_move_counts=zero_moves,
        move_iterations=0,
        initial_costs=split.costs,
        initial_route_starts=split.route_starts,
        two_opt_move_counts=zero_moves.clone(),
    )
