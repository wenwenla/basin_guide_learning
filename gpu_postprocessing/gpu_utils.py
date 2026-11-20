"""Shared result types and variant metadata for GPU post-processing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import triton
import triton.language as tl


_OPERATOR_FAMILY_STREAMS: dict[int, torch.cuda.Stream] = {}


def operator_family_stream(device: torch.device) -> torch.cuda.Stream:
    """Return a persistent CUDA side stream for independent operator scoring."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    stream = _OPERATOR_FAMILY_STREAMS.get(index)
    if stream is None:
        stream = torch.cuda.Stream(device=index)
        _OPERATOR_FAMILY_STREAMS[index] = stream
    return stream


@dataclass(frozen=True)
class GPUSplitResult:
    costs: torch.Tensor
    predecessors: torch.Tensor
    route_starts: torch.Tensor
    route_counts: torch.Tensor
    route_begins: torch.Tensor
    route_ends: torch.Tensor
    route_costs_at_end: torch.Tensor


@dataclass(frozen=True)
class GPUTwoOptResult:
    costs: torch.Tensor
    permutations: torch.Tensor
    route_starts: torch.Tensor
    route_counts: torch.Tensor
    route_begins: torch.Tensor
    route_ends: torch.Tensor
    route_costs_at_end: torch.Tensor
    move_counts: torch.Tensor
    iterations: int


@dataclass(frozen=True)
class GPUCrossResult:
    costs: torch.Tensor
    permutations: torch.Tensor
    route_starts: torch.Tensor
    route_counts: torch.Tensor
    route_begins: torch.Tensor
    route_ends: torch.Tensor
    route_costs_at_end: torch.Tensor
    route_ids: torch.Tensor
    improved: torch.Tensor
    move_kinds: torch.Tensor
    move_lengths: torch.Tensor | None = None


@dataclass(frozen=True)
class GPUPostprocessResult:
    costs: torch.Tensor
    permutations: torch.Tensor
    route_starts: torch.Tensor
    route_counts: torch.Tensor
    route_begins: torch.Tensor
    route_ends: torch.Tensor
    route_costs_at_end: torch.Tensor
    cross_move_counts: torch.Tensor
    move_iterations: int
    initial_costs: torch.Tensor | None = None
    initial_route_starts: torch.Tensor | None = None
    two_opt_move_counts: torch.Tensor | None = None
    operator_move_counts: torch.Tensor | None = None
    initial_two_opt_move_counts: torch.Tensor | None = None
    post_cross_two_opt_move_counts: torch.Tensor | None = None


@triton.jit
def _euclidean_distance(
    data_ptr,
    data_base,
    first,
    second,
    valid,
    use_fp64: tl.constexpr,
):
    first_x = tl.load(
        data_ptr + data_base + first * 7,
        mask=valid,
        other=0.0,
    )
    first_y = tl.load(
        data_ptr + data_base + first * 7 + 1,
        mask=valid,
        other=0.0,
    )
    second_x = tl.load(
        data_ptr + data_base + second * 7,
        mask=valid,
        other=0.0,
    )
    second_y = tl.load(
        data_ptr + data_base + second * 7 + 1,
        mask=valid,
        other=0.0,
    )
    if use_fp64:
        first_x = first_x.to(tl.float64)
        first_y = first_y.to(tl.float64)
        second_x = second_x.to(tl.float64)
        second_y = second_y.to(tl.float64)
    dx = first_x - second_x
    dy = first_y - second_y
    return tl.sqrt(dx * dx + dy * dy)


@triton.jit
def _lookup_or_euclidean_distance(
    data_ptr,
    distance_matrix_ptr,
    data_base,
    distance_base,
    first,
    second,
    valid,
    n_nodes: tl.constexpr,
    use_fp64: tl.constexpr,
    use_distance_matrix: tl.constexpr,
):
    """Load a precomputed edge or evaluate it from coordinates."""
    # Explicitly broadcast scalar depot/current-node literals to candidate
    # lanes before applying a vector mask.
    first = first + second * 0
    second = second + first * 0
    if use_distance_matrix:
        return tl.load(
            distance_matrix_ptr + distance_base + first * n_nodes + second,
            mask=valid,
            other=0.0,
        )
    return _euclidean_distance(
        data_ptr, data_base, first, second, valid, use_fp64
    )


@triton.jit
def _euclidean_distance_matrix_kernel(
    data_ptr,
    distance_matrix_ptr,
    n_nodes: tl.constexpr,
    block_size: tl.constexpr,
    use_fp64: tl.constexpr,
):
    instance_id = tl.program_id(0)
    tile_id = tl.program_id(1)
    offsets = tile_id * block_size + tl.arange(0, block_size)
    total = n_nodes * n_nodes
    valid = offsets < total
    first = offsets // n_nodes
    second = offsets % n_nodes
    data_base = instance_id * n_nodes * 7
    distance_base = instance_id * total
    distance = _euclidean_distance(
        data_ptr, data_base, first, second, valid, use_fp64
    )
    tl.store(distance_matrix_ptr + distance_base + offsets, distance, mask=valid)


def build_euclidean_distance_matrix(
    data: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Precompute the static Euclidean edge matrix with kernel-identical math."""
    if data.ndim != 3 or data.shape[-1] != 7:
        raise ValueError("data must have shape [batch, nodes + 1, 7]")
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("dtype must be torch.float32 or torch.float64")
    data = data.contiguous()
    batch, n_nodes, _ = data.shape
    output = torch.empty(
        (batch, n_nodes, n_nodes), dtype=dtype, device=data.device
    )
    block_size = 256
    _euclidean_distance_matrix_kernel[
        (batch, triton.cdiv(n_nodes * n_nodes, block_size))
    ](
        data,
        output,
        n_nodes=n_nodes,
        block_size=block_size,
        use_fp64=dtype == torch.float64,
        num_warps=4,
    )
    return output

def _normalized_route_metadata(
    route_ids: torch.Tensor,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Normalize possibly gapped route labels and rebuild route metadata."""
    # Local import avoids a module cycle: exact Split owns this small kernel,
    # while Split itself returns the shared result records defined above.
    from .gpu_dp import _route_bounds_kernel

    batch, n_customers = route_ids.shape
    starts = torch.empty(
        (batch, n_customers), dtype=torch.uint8, device=route_ids.device
    )
    starts[:, 0] = 1
    starts[:, 1:] = (route_ids[:, 1:] != route_ids[:, :-1]).to(torch.uint8)
    normalized = starts.to(torch.int32).cumsum(
        dim=1, dtype=torch.int32
    ) - 1
    counts = starts.to(torch.int32).sum(dim=1, dtype=torch.int32)
    begins = torch.empty_like(normalized)
    ends = torch.empty_like(normalized)
    _route_bounds_kernel[(batch,)](
        starts,
        begins,
        ends,
        n_customers=n_customers,
        num_warps=1,
    )
    positions = torch.arange(
        n_customers, dtype=torch.int32, device=route_ids.device
    ).expand(batch, -1)
    end_mask = torch.empty(
        (batch, n_customers), dtype=torch.bool, device=route_ids.device
    )
    end_mask[:, -1] = True
    end_mask[:, :-1] = normalized[:, 1:] != normalized[:, :-1]
    end_candidates = torch.where(end_mask, positions, -1)
    end_by_id = torch.full_like(normalized, -1)
    end_by_id.scatter_reduce_(
        1,
        normalized.to(torch.int64),
        end_candidates,
        reduce="amax",
        include_self=True,
    )
    return normalized, starts, counts, begins, ends, end_by_id

def _route_end_by_id(
    route_ids: torch.Tensor,
    route_ends: torch.Tensor,
) -> torch.Tensor:
    """Compact per-position route ends into normalized route-id slots."""
    end_by_id = torch.full_like(route_ids, -1)
    end_by_id.scatter_reduce_(
        1,
        route_ids.to(torch.int64),
        route_ends,
        reduce="amax",
        include_self=True,
    )
    return end_by_id

@triton.jit
def _compact_load_metadata_kernel(
    data_ptr,
    permutation_ptr,
    route_id_ptr,
    route_linehaul_ptr,
    route_backhaul_ptr,
    linehaul_prefix_ptr,
    backhaul_prefix_ptr,
    n_customers: tl.constexpr,
    data_batch_size: tl.constexpr,
    shared_static_data: tl.constexpr,
    block_n: tl.constexpr,
    need_prefix: tl.constexpr,
    has_backhaul: tl.constexpr,
    deterministic_loads: tl.constexpr,
    use_fp64: tl.constexpr,
):
    """Gather demands and build all compact-route summaries in one launch."""
    batch_id = tl.program_id(0)
    positions = tl.arange(0, block_n)
    valid = positions < n_customers
    base = batch_id * n_customers
    prefix_base = batch_id * (n_customers + 1)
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
    if use_fp64:
        demands = demands.to(tl.float64)
    route_ids = tl.load(
        route_id_ptr + base + positions,
        mask=valid,
        other=0,
    )
    linehaul = tl.maximum(demands, 0.0) if has_backhaul else demands
    if not deterministic_loads:
        tl.atomic_add(
            route_linehaul_ptr + base + route_ids,
            linehaul,
            mask=valid,
        )
    if has_backhaul:
        # Route-level linehaul/backhaul totals and phase bounds are produced
        # by the fixed-order reduction below.  This launch only emits the
        # load prefixes needed by OR-opt and 2-opt* capacity checks.
        backhaul = tl.maximum(-demands, 0.0)
        if not deterministic_loads:
            tl.atomic_add(
                route_backhaul_ptr + base + route_ids,
                backhaul,
                mask=valid,
            )
    if need_prefix:
        linehaul_prefix = tl.cumsum(
            tl.where(valid, linehaul, 0.0),
            axis=0,
        )
        tl.store(
            linehaul_prefix_ptr + prefix_base + positions + 1,
            linehaul_prefix,
            mask=valid,
        )
        tl.store(
            linehaul_prefix_ptr + prefix_base + positions,
            0.0,
            mask=positions == 0,
        )
        if has_backhaul:
            backhaul_prefix = tl.cumsum(
                tl.where(valid, backhaul, 0.0),
                axis=0,
            )
            tl.store(
                backhaul_prefix_ptr + prefix_base + positions + 1,
                backhaul_prefix,
                mask=valid,
            )
            tl.store(
                backhaul_prefix_ptr + prefix_base + positions,
                0.0,
                mask=positions == 0,
            )

@triton.jit
def _deterministic_route_load_kernel(
    data_ptr,
    permutation_ptr,
    route_id_ptr,
    route_linehaul_ptr,
    route_backhaul_ptr,
    last_positive_ptr,
    first_negative_ptr,
    n_customers: tl.constexpr,
    data_batch_size: tl.constexpr,
    shared_static_data: tl.constexpr,
    block_n: tl.constexpr,
    block_routes: tl.constexpr,
    has_backhaul: tl.constexpr,
    use_fp64: tl.constexpr,
):
    """Overwrite route loads using one fixed reduction order."""
    batch_id = tl.program_id(0)
    positions = tl.arange(0, block_n)
    valid = positions < n_customers
    base = batch_id * n_customers
    data_batch_id = batch_id % data_batch_size if shared_static_data else batch_id
    data_base = data_batch_id * (n_customers + 1) * 7
    nodes = tl.load(
        permutation_ptr + base + positions, mask=valid, other=0
    )
    demands = tl.load(
        data_ptr + data_base + nodes * 7 + 2, mask=valid, other=0.0
    )
    if use_fp64:
        demands = demands.to(tl.float64)
    route_ids = tl.load(
        route_id_ptr + base + positions, mask=valid, other=-1
    )
    routes = tl.arange(0, block_routes)
    belongs = route_ids[None, :] == routes[:, None]
    linehaul = tl.maximum(demands, 0.0) if has_backhaul else demands
    loads = tl.sum(
        tl.where(valid[None, :] & belongs, linehaul[None, :], 0.0), axis=1
    )
    tl.store(
        route_linehaul_ptr + base + routes,
        loads,
        mask=routes < n_customers,
    )
    if has_backhaul:
        backhaul = tl.maximum(-demands, 0.0)
        backhaul_loads = tl.sum(
            tl.where(
                valid[None, :] & belongs,
                backhaul[None, :],
                0.0,
            ),
            axis=1,
        )
        tl.store(
            route_backhaul_ptr + base + routes,
            backhaul_loads,
            mask=routes < n_customers,
        )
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
def _compact_edge_prefix_kernel(
    data_ptr,
    distance_matrix_ptr,
    permutation_ptr,
    route_begin_ptr,
    edge_prefix_ptr,
    n_customers: tl.constexpr,
    data_batch_size: tl.constexpr,
    shared_static_data: tl.constexpr,
    block_n: tl.constexpr,
    use_fp64: tl.constexpr,
    use_distance_matrix: tl.constexpr,
):
    """Build a global prefix of route-respecting incoming edge distances."""
    batch_id = tl.program_id(0)
    positions = tl.arange(0, block_n)
    valid = positions < n_customers
    base = batch_id * n_customers
    prefix_base = batch_id * (n_customers + 1)
    data_batch_id = batch_id % data_batch_size if shared_static_data else batch_id
    data_base = data_batch_id * (n_customers + 1) * 7
    distance_base = data_batch_id * (n_customers + 1) * (n_customers + 1)
    route_begins = tl.load(
        route_begin_ptr + base + positions,
        mask=valid,
        other=0,
    )
    nodes = tl.load(
        permutation_ptr + base + positions,
        mask=valid,
        other=0,
    )
    previous = tl.load(
        permutation_ptr + base + positions - 1,
        mask=valid & (positions > route_begins),
        other=0,
    )
    edges = _lookup_or_euclidean_distance(
        data_ptr,
        distance_matrix_ptr,
        data_base,
        distance_base,
        previous,
        nodes,
        valid,
        n_customers + 1,
        use_fp64,
        use_distance_matrix,
    )
    prefix = tl.cumsum(tl.where(valid, edges, 0.0), axis=0)
    tl.store(
        edge_prefix_ptr + prefix_base + positions + 1,
        prefix,
        mask=valid,
    )
    tl.store(
        edge_prefix_ptr + prefix_base + positions,
        0.0,
        mask=positions == 0,
    )

def _compact_edge_prefix(
    data: torch.Tensor,
    permutations: torch.Tensor,
    route_begins: torch.Tensor,
    dtype: torch.dtype,
    distance_matrix: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return cumulative incoming-edge distances for compact length checks."""
    batch, n_customers = permutations.shape
    prefix = torch.empty(
        (batch, n_customers + 1), dtype=dtype, device=data.device
    )
    block_n = triton.next_power_of_2(n_customers)
    use_distance_matrix = distance_matrix is not None
    if use_distance_matrix:
        expected = (data.shape[0], n_customers + 1, n_customers + 1)
        if distance_matrix.shape != expected:
            raise ValueError(f"distance_matrix must have shape {expected}")
        if distance_matrix.dtype != dtype or distance_matrix.device != data.device:
            raise TypeError("distance_matrix must match data device and cost dtype")
        distance_matrix = distance_matrix.contiguous()
    else:
        distance_matrix = torch.empty(1, dtype=dtype, device=data.device)
    _compact_edge_prefix_kernel[(batch,)](
        data,
        distance_matrix,
        permutations,
        route_begins,
        prefix,
        n_customers=n_customers,
        data_batch_size=data.shape[0],
        shared_static_data=data.shape[0] != batch,
        block_n=block_n,
        use_fp64=dtype == torch.float64,
        use_distance_matrix=use_distance_matrix,
        num_warps=1 if block_n <= 32 else 2,
    )
    return prefix

@triton.jit
def _compact_route_cost_from_prefix_kernel(
    data_ptr,
    distance_matrix_ptr,
    permutation_ptr,
    route_begin_ptr,
    route_end_ptr,
    edge_prefix_ptr,
    route_cost_ptr,
    n_customers: tl.constexpr,
    data_batch_size: tl.constexpr,
    shared_static_data: tl.constexpr,
    block_n: tl.constexpr,
    is_open: tl.constexpr,
    use_fp64: tl.constexpr,
    use_distance_matrix: tl.constexpr,
):
    """Recover every open/closed route cost from one edge-prefix lookup."""
    batch_id = tl.program_id(0)
    positions = tl.arange(0, block_n)
    valid = positions < n_customers
    base = batch_id * n_customers
    prefix_base = batch_id * (n_customers + 1)
    route_begins = tl.load(
        route_begin_ptr + base + positions,
        mask=valid,
        other=0,
    )
    route_ends = tl.load(
        route_end_ptr + base + positions,
        mask=valid,
        other=-1,
    )
    is_end = valid & (route_ends == positions)
    path_cost = (
        tl.load(
            edge_prefix_ptr + prefix_base + positions + 1,
            mask=is_end,
            other=0.0,
        )
        - tl.load(
            edge_prefix_ptr + prefix_base + route_begins,
            mask=is_end,
            other=0.0,
        )
    )
    data_batch_id = batch_id % data_batch_size if shared_static_data else batch_id
    data_base = data_batch_id * (n_customers + 1) * 7
    distance_base = data_batch_id * (n_customers + 1) * (n_customers + 1)
    last_nodes = tl.load(
        permutation_ptr + base + positions,
        mask=is_end,
        other=0,
    )
    depot = tl.zeros(last_nodes.shape, dtype=tl.int32)
    return_cost = _lookup_or_euclidean_distance(
        data_ptr,
        distance_matrix_ptr,
        data_base,
        distance_base,
        last_nodes,
        depot,
        is_end,
        n_customers + 1,
        use_fp64,
        use_distance_matrix,
    )
    tl.store(
        route_cost_ptr + base + positions,
        tl.where(
            is_end,
            path_cost + (0.0 if is_open else return_cost),
            0.0,
        ),
        mask=valid,
    )

def _compact_route_costs(
    data: torch.Tensor,
    permutations: torch.Tensor,
    route_begins: torch.Tensor,
    route_ends: torch.Tensor,
    dtype: torch.dtype,
    *,
    is_open: bool = False,
    distance_matrix: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute all open/closed route costs in O(N) work per candidate."""
    batch, n_customers = permutations.shape
    use_distance_matrix = distance_matrix is not None
    if use_distance_matrix:
        expected = (data.shape[0], n_customers + 1, n_customers + 1)
        if distance_matrix.shape != expected:
            raise ValueError(f"distance_matrix must have shape {expected}")
        if distance_matrix.dtype != dtype or distance_matrix.device != data.device:
            raise TypeError("distance_matrix must match data device and cost dtype")
        distance_matrix = distance_matrix.contiguous()
    else:
        distance_matrix = torch.empty(1, dtype=dtype, device=data.device)
    prefix = _compact_edge_prefix(
        data,
        permutations,
        route_begins,
        dtype,
        distance_matrix if use_distance_matrix else None,
    )
    costs = torch.empty(
        (batch, n_customers), dtype=dtype, device=data.device
    )
    block_n = triton.next_power_of_2(n_customers)
    _compact_route_cost_from_prefix_kernel[(batch,)](
        data,
        distance_matrix,
        permutations,
        route_begins,
        route_ends,
        prefix,
        costs,
        n_customers=n_customers,
        data_batch_size=data.shape[0],
        shared_static_data=data.shape[0] != batch,
        block_n=block_n,
        is_open=is_open,
        use_fp64=dtype == torch.float64,
        use_distance_matrix=use_distance_matrix,
        num_warps=1 if block_n <= 32 else 2,
    )
    return costs

def _compact_load_metadata(
    data: torch.Tensor,
    permutations: torch.Tensor,
    route_ids: torch.Tensor,
    dtype: torch.dtype,
    need_prefix: bool,
    has_backhaul: bool,
    max_route_slots: int | None = None,
    deterministic_loads: bool = True,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Build compact load and phase metadata with one fused GPU pass."""
    batch, n_customers = permutations.shape
    if max_route_slots is None:
        max_route_slots = triton.next_power_of_2(
            max(1, int(route_ids.max().item()) + 1)
        )
    route_linehaul = torch.empty(
        route_ids.shape, dtype=dtype, device=data.device
    )
    if not deterministic_loads:
        route_linehaul.zero_()
    dummy_float = torch.empty(1, dtype=dtype, device=data.device)
    dummy_int = torch.empty(1, dtype=torch.int32, device=data.device)
    route_backhaul = dummy_float
    linehaul_prefix = dummy_float
    backhaul_prefix = dummy_float
    last_positive = dummy_int
    first_negative = dummy_int
    if has_backhaul:
        route_backhaul = torch.zeros(
            route_ids.shape, dtype=dtype, device=data.device
        )
        last_positive = torch.empty_like(route_ids)
        first_negative = torch.empty_like(route_ids)
    if need_prefix:
        linehaul_prefix = torch.empty(
            (batch, n_customers + 1), dtype=dtype, device=data.device
        )
        if has_backhaul:
            backhaul_prefix = torch.empty_like(linehaul_prefix)
    block_n = triton.next_power_of_2(n_customers)
    _compact_load_metadata_kernel[(batch,)](
        data,
        permutations,
        route_ids,
        route_linehaul,
        route_backhaul,
        linehaul_prefix,
        backhaul_prefix,
        n_customers=n_customers,
        data_batch_size=data.shape[0],
        shared_static_data=data.shape[0] != batch,
        block_n=block_n,
        need_prefix=need_prefix,
        has_backhaul=has_backhaul,
        deterministic_loads=deterministic_loads,
        use_fp64=dtype == torch.float64,
        num_warps=1 if block_n <= 32 else 2,
    )
    if deterministic_loads:
        _deterministic_route_load_kernel[(batch,)](
            data,
            permutations,
            route_ids,
            route_linehaul,
            route_backhaul,
            last_positive,
            first_negative,
            n_customers=n_customers,
            data_batch_size=data.shape[0],
            shared_static_data=data.shape[0] != batch,
            block_n=block_n,
            block_routes=triton.next_power_of_2(max_route_slots),
            has_backhaul=has_backhaul,
            use_fp64=dtype == torch.float64,
            num_warps=4,
        )
    return (
        route_linehaul,
        route_backhaul,
        linehaul_prefix,
        backhaul_prefix,
        last_positive,
        first_negative,
    )
