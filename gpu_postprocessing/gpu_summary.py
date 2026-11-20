"""Workload-aware runtime for unified GPU move semantics."""

from __future__ import annotations

from typing import Sequence

import torch
import triton

from .gpu_dp import gpu_dp_split
from .gpu_engine import gpu_unified_move
from .gpu_interval import (
    _cross_cache_tensors,
    _summary_relocate_swap_tile_kernel,
    _summary_segment_tile_kernel,
)
from .gpu_relocate_swap import _relocate_swap_reduce_kernel
from .gpu_full_neighborhood import _apply_full_neighborhood_kernel, _segment_reduce_kernel
from .gpu_utils import (
    GPUCrossResult, GPUPostprocessResult,
    _compact_route_costs, _normalized_route_metadata,
    build_euclidean_distance_matrix,
)
from .gpu_validation import validate_physical_solutions

def _gpu_summary_full_neighborhood_best(
    data: torch.Tensor,
    permutations: torch.Tensor,
    flags: Sequence[bool],
    state,
    *,
    precision: str = "float32",
    tile_size: int = 128,
    max_route_slots: int | None = None,
    candidate_offset: int = 0,
    enable_two_opt_star: bool = True,
    distance_matrix: torch.Tensor | None = None,
) -> GPUCrossResult:
    """Apply one exact best move from the complete unified move neighborhood."""
    permutations = permutations.to(torch.int32).contiguous()
    batch, n_customers = permutations.shape
    dtype = torch.float64 if precision == "float64" else torch.float32
    use_distance_matrix = distance_matrix is not None
    if use_distance_matrix:
        expected_shape = (data.shape[0], n_customers + 1, n_customers + 1)
        if distance_matrix.shape != expected_shape:
            raise ValueError(f"distance_matrix must have shape {expected_shape}")
        if distance_matrix.dtype != dtype:
            raise TypeError("distance_matrix precision does not match summaries")
        distance_matrix = distance_matrix.contiguous()
    else:
        distance_matrix = torch.empty(1, dtype=dtype, device=data.device)
    full_bltw = bool(flags[1]) and bool(flags[2]) and bool(flags[3])
    # Both full B+L+TW candidate families spill registers when carrying the
    # matrix path.  The capability remains available in DP, while both heavy
    # move scorers retain their faster coordinate implementation.
    use_relocate_swap_matrix = use_distance_matrix and not full_bltw
    use_segment_matrix = use_distance_matrix and not full_bltw
    route_ids = state.route_starts.to(torch.int32).cumsum(1) - 1
    route_ids, _, _, _, _, route_end_by_id = _normalized_route_metadata(
        route_ids
    )
    if max_route_slots is None:
        max_route_slots = int(state.route_counts.max().item())
    gap_count = n_customers + max_route_slots
    block_n = triton.next_power_of_2(n_customers)
    cache_tensors = _cross_cache_tensors(
        data,
        permutations,
        flags,
        state,
        precision,
        candidate_offset,
    )
    shared = data.shape[0] != batch or candidate_offset != 0

    relocate_swap_total = n_customers * gap_count + n_customers * n_customers
    relocate_swap_tiles = triton.cdiv(relocate_swap_total, tile_size)
    relocate_swap_block_tiles = triton.next_power_of_2(relocate_swap_tiles)
    relocate_swap_tile_deltas = torch.empty(
        (batch, relocate_swap_tiles), dtype=dtype, device=data.device
    )
    relocate_swap_tile_candidates = torch.empty(
        (batch, relocate_swap_tiles), dtype=torch.int32, device=data.device
    )
    relocate_swap_delta = torch.empty(batch, dtype=dtype, device=data.device)
    relocate_swap_kind = torch.empty(batch, dtype=torch.int32, device=data.device)
    relocate_swap_source = torch.empty_like(relocate_swap_kind)
    relocate_swap_target = torch.empty_like(relocate_swap_kind)
    relocate_swap_target_route = torch.empty_like(relocate_swap_kind)
    _summary_relocate_swap_tile_kernel[(batch, relocate_swap_tiles)](
        data, distance_matrix, permutations, route_ids, state.route_begins, state.route_ends,
        route_end_by_id, state.route_costs_at_end, state.route_counts,
        *cache_tensors,
        relocate_swap_tile_deltas, relocate_swap_tile_candidates,
        n_customers=n_customers, data_batch_size=data.shape[0],
        candidate_offset=candidate_offset, shared_static_data=shared,
        gap_count=gap_count, tile_size=tile_size, n_tiles=relocate_swap_tiles,
        is_open=bool(flags[0]), has_backhaul=bool(flags[1]),
        has_length_limit=bool(flags[2]),
        use_fp64=precision == "float64",
        use_distance_matrix=use_relocate_swap_matrix,
        num_warps=min(4, max(1, tile_size // 32)),
    )
    _relocate_swap_reduce_kernel[(batch,)](
        relocate_swap_tile_deltas, relocate_swap_tile_candidates, relocate_swap_tile_candidates,
        route_ids,
        route_end_by_id, state.route_counts, relocate_swap_delta, relocate_swap_kind,
        relocate_swap_source, relocate_swap_target, relocate_swap_target_route,
        n_customers=n_customers, gap_count=gap_count, n_tiles=relocate_swap_tiles,
        block_tiles=relocate_swap_block_tiles,
        cpp_tie_break=False,
        num_warps=min(8, max(1, relocate_swap_block_tiles // 32)),
    )

    extra_total = n_customers * 2 * gap_count * 2 + gap_count * gap_count
    extra_tiles = triton.cdiv(extra_total, tile_size)
    extra_block_tiles = triton.next_power_of_2(extra_tiles)
    extra_tile_deltas = torch.empty(
        (batch, extra_tiles), dtype=dtype, device=data.device
    )
    extra_tile_candidates = torch.empty(
        (batch, extra_tiles), dtype=torch.int32, device=data.device
    )
    extra_delta = torch.empty(batch, dtype=dtype, device=data.device)
    extra_kind = torch.empty(batch, dtype=torch.int32, device=data.device)
    extra_source = torch.empty_like(extra_kind)
    extra_target = torch.empty_like(extra_kind)
    extra_source_route = torch.empty_like(extra_kind)
    extra_target_route = torch.empty_like(extra_kind)
    extra_length = torch.empty_like(extra_kind)
    extra_reverse = torch.empty_like(extra_kind)
    _summary_segment_tile_kernel[(batch, extra_tiles)](
        data, distance_matrix, permutations, route_ids, state.route_begins, state.route_ends,
        route_end_by_id, state.route_costs_at_end, state.route_counts,
        *cache_tensors,
        extra_tile_deltas, extra_tile_candidates,
        n_customers=n_customers, data_batch_size=data.shape[0],
        candidate_offset=candidate_offset, shared_static_data=shared,
        gap_count=gap_count, tile_size=tile_size, n_tiles=extra_tiles,
        is_open=bool(flags[0]), has_backhaul=bool(flags[1]),
        has_length_limit=bool(flags[2]),
        enable_two_opt_star=enable_two_opt_star,
        use_fp64=precision == "float64",
        use_distance_matrix=use_segment_matrix,
        num_warps=min(4, max(1, tile_size // 32)),
    )
    _segment_reduce_kernel[(batch,)](
        extra_tile_deltas, extra_tile_candidates, extra_tile_candidates,
        route_ids, route_end_by_id,
        state.route_counts, extra_delta, extra_kind, extra_source,
        extra_target, extra_source_route, extra_target_route, extra_length,
        extra_reverse, n_customers=n_customers, gap_count=gap_count,
        n_tiles=extra_tiles, block_tiles=extra_block_tiles,
        cpp_tie_break=False,
        num_warps=min(8, max(1, extra_block_tiles // 32)),
    )

    safe_source = relocate_swap_source.clamp(min=0)
    relocate_swap_source_route = torch.gather(
        route_ids, 1, safe_source[:, None].to(torch.int64)
    ).squeeze(1)
    relocate_swap_source_route = torch.where(
        relocate_swap_kind != 0, relocate_swap_source_route, -1
    )
    relocate_swap_priority = torch.where(relocate_swap_kind == 1, 0, 3)
    extra_priority = torch.where(extra_kind == 3, 1, 2)
    extra_is_earlier = extra_priority < relocate_swap_priority
    choose_extra = (extra_kind != 0) & (
        (relocate_swap_kind == 0)
        | (
            extra_is_earlier
            & ~(relocate_swap_delta < extra_delta - 1.0e-7)
        )
        | (
            ~extra_is_earlier
            & (extra_delta < relocate_swap_delta - 1.0e-7)
        )
    )
    best_delta = torch.where(choose_extra, extra_delta, relocate_swap_delta)
    best_kind = torch.where(choose_extra, extra_kind, relocate_swap_kind)
    best_source = torch.where(choose_extra, extra_source, relocate_swap_source)
    best_target = torch.where(choose_extra, extra_target, relocate_swap_target)
    best_source_route = torch.where(
        choose_extra, extra_source_route, relocate_swap_source_route
    )
    best_target_route = torch.where(
        choose_extra, extra_target_route, relocate_swap_target_route
    )
    best_length = torch.where(
        choose_extra, extra_length, torch.zeros_like(extra_length)
    )
    best_reverse = torch.where(
        choose_extra, extra_reverse, torch.zeros_like(extra_reverse)
    )
    output_permutations = torch.empty_like(permutations)
    output_route_ids = torch.empty_like(route_ids)
    _apply_full_neighborhood_kernel[(batch,)](
        permutations, route_ids, state.route_begins, route_end_by_id,
        output_permutations, output_route_ids, best_kind, best_source,
        best_target, best_source_route, best_target_route, best_length,
        best_reverse, n_customers=n_customers, block_n=block_n,
        num_warps=1 if block_n <= 32 else 2,
    )
    (
        output_route_ids, route_starts, route_counts, route_begins,
        route_ends, _,
    ) = _normalized_route_metadata(output_route_ids)
    route_costs = _compact_route_costs(
        data,
        output_permutations,
        route_begins,
        route_ends,
        dtype,
        is_open=bool(flags[0]),
        distance_matrix=distance_matrix if use_distance_matrix else None,
    )
    return GPUCrossResult(
        costs=state.costs + best_delta,
        permutations=output_permutations,
        route_starts=route_starts,
        route_counts=route_counts,
        route_begins=route_begins,
        route_ends=route_ends,
        route_costs_at_end=route_costs,
        route_ids=output_route_ids,
        improved=best_kind != 0,
        move_kinds=best_kind,
    )

def _gpu_hybrid_summary_chunk(
    data: torch.Tensor,
    permutations: torch.Tensor,
    flags: Sequence[bool],
    *,
    max_moves: int,
    precision: str,
    tile_size: int,
    check_cross_convergence: bool,
    enable_two_opt_star: bool,
    distance_matrix: torch.Tensor | None,
) -> GPUPostprocessResult:
    """Run the compact TW summary path only."""
    n_customers = permutations.shape[1]
    split = gpu_dp_split(
        data,
        permutations,
        flags,
        precision=precision,
        distance_matrix=distance_matrix,
    )
    max_route_slots = min(
        n_customers,
        triton.next_power_of_2(int(split.route_counts.max().item())),
    )
    current = split
    current_permutations = permutations
    cross_move_counts = torch.zeros(
        permutations.shape[0], dtype=torch.int32, device=permutations.device
    )
    move_iterations = 0
    for _ in range(max_moves):
        cross = _gpu_summary_full_neighborhood_best(
            data,
            current_permutations,
            flags,
            current,
            precision=precision,
            tile_size=tile_size,
            max_route_slots=max_route_slots,
            enable_two_opt_star=enable_two_opt_star,
            distance_matrix=distance_matrix,
        )
        if check_cross_convergence and not bool(cross.improved.any().item()):
            break
        cross_move_counts += cross.improved.to(torch.int32)
        move_iterations += 1
        current = cross
        current_permutations = cross.permutations
    return GPUPostprocessResult(
        costs=current.costs,
        permutations=current_permutations,
        route_starts=current.route_starts,
        route_counts=current.route_counts,
        route_begins=current.route_begins,
        route_ends=current.route_ends,
        route_costs_at_end=current.route_costs_at_end,
        cross_move_counts=cross_move_counts,
        move_iterations=move_iterations,
        initial_costs=split.costs,
        initial_route_starts=split.route_starts,
        two_opt_move_counts=torch.zeros_like(split.route_counts),
    )

def _gpu_tw_full_neighborhood(
    data: torch.Tensor,
    permutations: torch.Tensor,
    flags: Sequence[bool],
    *,
    max_moves: int = 3,
    precision: str = "float32",
    tile_size: int = 256,
    solution_chunk_size: int | None = 8192,
    check_cross_convergence: bool = True,
    enable_two_opt_star: bool = True,
    distance_matrix: torch.Tensor | None = None,
) -> GPUPostprocessResult:
    """Run the exact compact-summary TW full-neighbourhood pipeline.

    The candidate pool is chunked only at complete static-data groups,
    preserving sample-major A8 x S50 mapping and the reference trajectory.
    """
    if max_moves < 0:
        raise ValueError("max_moves must be non-negative")
    if not data.is_cuda or not permutations.is_cuda:
        raise ValueError("data and permutations must be CUDA tensors")
    batch = permutations.shape[0]
    data_batch = data.shape[0]
    if batch % data_batch != 0 and batch != data_batch:
        raise ValueError(
            "candidate batch must be an integer multiple of data batch"
        )
    if solution_chunk_size is None or solution_chunk_size >= batch:
        return _gpu_hybrid_summary_chunk(
            data,
            permutations,
            flags,
            max_moves=max_moves,
            precision=precision,
            tile_size=tile_size,
            check_cross_convergence=check_cross_convergence,
            enable_two_opt_star=enable_two_opt_star,
            distance_matrix=distance_matrix,
        )
    # Slice matching data columns whenever the requested chunk is smaller
    # than one complete static-data group.
    results = []
    max_move_iterations = 0
    if solution_chunk_size < data_batch:
        samples = batch // data_batch
        ranges = (
            (
                sample * data_batch + data_begin,
                sample * data_batch + min(
                    data_begin + solution_chunk_size, data_batch
                ),
                data_begin,
                min(data_begin + solution_chunk_size, data_batch),
            )
            for sample in range(samples)
            for data_begin in range(0, data_batch, solution_chunk_size)
        )
    else:
        groups = max(1, solution_chunk_size // data_batch)
        chunk_size = groups * data_batch
        ranges = (
            (begin, min(begin + chunk_size, batch), 0, data_batch)
            for begin in range(0, batch, chunk_size)
        )
    for begin, end, data_begin, data_end in ranges:
        result = _gpu_hybrid_summary_chunk(
            data[data_begin:data_end],
            permutations[begin:end],
            flags,
            max_moves=max_moves,
            precision=precision,
            tile_size=tile_size,
            check_cross_convergence=check_cross_convergence,
            enable_two_opt_star=enable_two_opt_star,
            distance_matrix=(
                None
                if distance_matrix is None
                else distance_matrix[data_begin:data_end]
            ),
        )
        results.append(result)
        max_move_iterations = max(
            max_move_iterations, result.move_iterations
        )

    def concatenate(name: str) -> torch.Tensor:
        return torch.cat([getattr(result, name) for result in results], dim=0)

    return GPUPostprocessResult(
        costs=concatenate("costs"),
        permutations=concatenate("permutations"),
        route_starts=concatenate("route_starts"),
        route_counts=concatenate("route_counts"),
        route_begins=concatenate("route_begins"),
        route_ends=concatenate("route_ends"),
        route_costs_at_end=concatenate("route_costs_at_end"),
        cross_move_counts=concatenate("cross_move_counts"),
        move_iterations=max_move_iterations,
        initial_costs=concatenate("initial_costs"),
        initial_route_starts=concatenate("initial_route_starts"),
        two_opt_move_counts=concatenate("two_opt_move_counts"),
    )

def gpu_optimized_unified(
    data: torch.Tensor,
    permutations: torch.Tensor,
    flags: Sequence[bool],
    *,
    max_moves: int = 6,
    precision: str = "float32",
    solution_chunk_size: int | None = 8192,
    workload: str = "auto",
    validate_and_fallback: bool = True,
    move_solution_chunk_size: int | None = None,
    enable_two_opt_star: bool = True,
    precompute_distances: bool | None = None,
    distance_matrix: torch.Tensor | None = None,
) -> GPUPostprocessResult:
    """Run one exact level-free neighbourhood with workload-aware geometry.

    Every iteration selects the global best move over RELOCATE-1, SWAP-1-1,
    OR-OPT-2, OR-OPT-3, and 2-OPT*. Non-TW variants then perform a complete
    intra-route 2-opt descent; TW variants use only compact summary moves.
    ``workload`` changes only launch geometry.  It never
    changes the candidate set, feasibility checks, tie-breaking, or result.
    """
    normalized_flags = tuple(bool(flag) for flag in flags)
    if workload not in ("auto", "training", "inference"):
        raise ValueError("workload must be 'auto', 'training', or 'inference'")
    if max_moves < 0:
        raise ValueError("max_moves must be non-negative")
    if workload == "auto":
        # The formal training path is batch=128, sample=32 (4,096 solutions),
        # whereas the principal evaluation is 1,000 x A8 x S50 (400,000).
        # Total solution count captures both batch size and sampling budget.
        workload = "training" if permutations.shape[0] <= 16384 else "inference"
    supplied_distance_matrix = distance_matrix is not None
    if supplied_distance_matrix and precompute_distances is True:
        raise ValueError(
            "provide distance_matrix or request precomputation, not both"
        )
    if precompute_distances is None:
        # Small training batches do not amortize random matrix lookups.  For
        # pure CVRP, fewer than five move rounds are likewise approximately
        # break-even; all other inference signatures benefit or remain neutral.
        full_bltw = (
            normalized_flags[1]
            and normalized_flags[2]
            and normalized_flags[3]
        )
        # The compact-summary TW kernels already evaluate the few boundary
        # distances they need.  Materialising and reading an [B, N+1, N+1]
        # matrix is a regression on the calibrated N>=100 path (VRPTW M5,
        # 80k candidates: about 2.27 s with the matrix versus 1.27 s without
        # it).  Distance precomputation is only beneficial for the tensor
        # non-TW backend.
        precompute_distances = not supplied_distance_matrix and (
            workload == "inference"
            and not normalized_flags[3]
            and not full_bltw
            # The matrix is [static_data_batch, N+1, N+1].  Profiles with
            # 32--128 static instances benefit, whereas formal A8 evaluation
            # has 8,000 augmented instances (about 326 MiB at N=100) and is
            # substantially slower than direct coordinate loads.  Do not
            # extrapolate the small-batch profile to that regime.
            and data.shape[0] <= 1024
            and (any(normalized_flags) or max_moves >= 5)
        )
    if precompute_distances:
        dtype = torch.float64 if precision == "float64" else torch.float32
        # Euclidean geometry is static for every variant.  Build once per
        # public call and reuse it across all solution chunks and stages.
        distance_matrix = build_euclidean_distance_matrix(data, dtype)
    elif supplied_distance_matrix:
        dtype = torch.float64 if precision == "float64" else torch.float32
        expected = (
            data.shape[0], permutations.shape[1] + 1, permutations.shape[1] + 1
        )
        if distance_matrix.shape != expected:
            raise ValueError(f"distance_matrix must have shape {expected}")
        if distance_matrix.dtype != dtype or distance_matrix.device != data.device:
            raise TypeError(
                "distance_matrix must match data device and requested precision"
            )
        distance_matrix = distance_matrix.contiguous()

    if workload == "training":
        # Profiled on 4,096 CVRP50 solutions.  Small tiles and one warp expose
        # more independent programs and avoid over-provisioning each program.
        relocate_swap_geometry = (128, 1)
        extra_geometry = (64, 1)
    else:
        # Profiled on 400,000 CVRP50 solutions (1,000 x A8 x S50).  The larger
        # pool already saturates the GPU and benefits from four-warp tiles.
        relocate_swap_geometry = (256, 4)
        extra_geometry = (256, 4)

    if normalized_flags[3]:
        # Preserve the validated exact compact-TW backend.  N=50 retains its
        # constraint-specific tile choices; paired N=100 scans select 256
        # lanes for every TW signature.  TW variants omit the removed route-scanning
        # 2-opt; only scheduling changes from a cheap prefix plus full scans
        # to full scans from iteration 1.
        n_customers = permutations.shape[1]
        tw_tile_size = 256 if n_customers >= 100 else (
            256
            if normalized_flags == (False, False, False, True)
            or (normalized_flags[2] and not normalized_flags[1])
            else 512
        )
        tw_solution_chunk_size = solution_chunk_size
        if n_customers < 100 and solution_chunk_size is not None:
            tw_solution_chunk_size = max(solution_chunk_size, 32768)
        fast = _gpu_tw_full_neighborhood(
            data,
            permutations,
            normalized_flags,
            max_moves=max_moves,
            precision=precision,
            tile_size=tw_tile_size,
            solution_chunk_size=tw_solution_chunk_size,
            check_cross_convergence=False,
            enable_two_opt_star=enable_two_opt_star,
            distance_matrix=distance_matrix,
        )
        if not validate_and_fallback:
            return fast

        valid = validate_physical_solutions(
            data, fast.permutations, fast.route_starts, normalized_flags
        )
        invalid = torch.nonzero(~valid, as_tuple=False).flatten()
        if invalid.numel() == 0:
            return fast
        if precision == "float64":
            raise RuntimeError(
                "FP64 Unified fallback produced an infeasible solution"
            )

        # Compact TW summaries are evaluated in the requested training
        # precision.  On a route-length boundary, FP32 cancellation can make
        # a candidate appear feasible by a few ulps even though the
        # independent FP64 recurrence rejects it.  Re-run only those rare
        # candidates from their original permutations in FP64.  This retains
        # the complete neighbourhood and exact greedy tie-breaking instead
        # of merely discarding the selected move.
        fallback_data = data.index_select(0, invalid % data.shape[0])
        fallback = _gpu_tw_full_neighborhood(
            fallback_data,
            permutations.index_select(0, invalid),
            normalized_flags,
            max_moves=max_moves,
            precision="float64",
            tile_size=tw_tile_size,
            solution_chunk_size=None,
            check_cross_convergence=False,
            enable_two_opt_star=enable_two_opt_star,
            distance_matrix=(
                build_euclidean_distance_matrix(fallback_data, torch.float64)
                if precompute_distances
                else None
            ),
        )
        fallback_valid = validate_physical_solutions(
            fallback_data,
            fallback.permutations,
            fallback.route_starts,
            normalized_flags,
        )
        if not bool(fallback_valid.all().item()):
            raise RuntimeError(
                "FP64 Unified fallback produced an infeasible solution"
            )

        def replace(name: str) -> torch.Tensor | None:
            output = getattr(fast, name)
            source = getattr(fallback, name)
            if output is None:
                return None
            if source is None:
                raise RuntimeError(f"fallback omitted required field {name}")
            output = output.clone()
            output.index_copy_(
                0,
                invalid,
                source.to(device=output.device, dtype=output.dtype),
            )
            return output

        return GPUPostprocessResult(
            costs=replace("costs"),
            permutations=replace("permutations"),
            route_starts=replace("route_starts"),
            route_counts=replace("route_counts"),
            route_begins=replace("route_begins"),
            route_ends=replace("route_ends"),
            route_costs_at_end=replace("route_costs_at_end"),
            cross_move_counts=replace("cross_move_counts"),
            move_iterations=max(
                fast.move_iterations, fallback.move_iterations
            ),
            initial_costs=replace("initial_costs"),
            initial_route_starts=replace("initial_route_starts"),
            two_opt_move_counts=replace("two_opt_move_counts"),
        )

    from .gpu_engine import gpu_unified_move

    def run_non_tw_chunk(chunk_permutations: torch.Tensor) -> GPUPostprocessResult:
        return gpu_unified_move(
            data,
            chunk_permutations,
            normalized_flags,
            max_moves=max_moves,
            precision=precision,
            split_chunk_size=solution_chunk_size,
            two_opt_tile_size=256,
            two_opt_num_warps=1,
            cross_tile_size=256,
            cross_num_warps=4,
            relocate_swap_tile_size=relocate_swap_geometry[0],
            relocate_swap_num_warps=relocate_swap_geometry[1],
            segment_tile_size=extra_geometry[0],
            segment_num_warps=extra_geometry[1],
            # Direct stream overlap was profiled on both workloads and was
            # marginally slower because either family already exposes enough
            # grid parallelism.  Keep the exact kernels on one stream.
            parallel_operator_families=False,
            check_cross_convergence=False,
            operator_mask=(True, True, True, True, enable_two_opt_star),
            # Power-of-two padding is useful during training to bound compile
            # variants.  Formal N>=100 inference uses an 8-slot bucket: it
            # keeps a small, stable specialization set while avoiding OVRP's
            # 21-route batches being inflated to 32 route-end tokens.
            route_slot_multiple=(
                8
                if workload == "inference"
                and chunk_permutations.shape[1] >= 100
                else None
            ),
            distance_matrix=distance_matrix,
        )

    # N=100 A8xS100 exposes ample grid parallelism, but an unchunked scan also
    # materialises several GiB of per-tile reduction buffers.  Profiling on the
    # fixed pool selects four complete static-data groups (32k solutions) for
    # pure CVRP and two groups (16k) for the other non-TW signatures.  Route
    # loads use fixed-order reductions in the unified move engine, so chunk boundaries do
    # not change capacity decisions or greedy trajectories.
    if (
        move_solution_chunk_size is None
        and workload == "inference"
        and permutations.shape[1] >= 100
        and permutations.shape[0] >= 80000
    ):
        move_solution_chunk_size = (
            32000 if not any(normalized_flags) else 16000
        )
    data_batch = data.shape[0]
    use_move_chunks = (
        move_solution_chunk_size is not None
        and move_solution_chunk_size > 0
        and move_solution_chunk_size < permutations.shape[0]
        and permutations.shape[0] % data_batch == 0
    )
    if use_move_chunks:
        groups = max(1, move_solution_chunk_size // data_batch)
        move_chunk = groups * data_batch
        parts = [
            run_non_tw_chunk(permutations[begin:begin + move_chunk])
            for begin in range(0, permutations.shape[0], move_chunk)
        ]

        def concatenate(name: str) -> torch.Tensor | None:
            values = [getattr(part, name) for part in parts]
            if values[0] is None:
                if any(value is not None for value in values[1:]):
                    raise RuntimeError(f"inconsistent optional output {name}")
                return None
            if any(value is None for value in values[1:]):
                raise RuntimeError(f"inconsistent optional output {name}")
            return torch.cat(values, dim=0)

        fast = GPUPostprocessResult(
            costs=concatenate("costs"),
            permutations=concatenate("permutations"),
            route_starts=concatenate("route_starts"),
            route_counts=concatenate("route_counts"),
            route_begins=concatenate("route_begins"),
            route_ends=concatenate("route_ends"),
            route_costs_at_end=concatenate("route_costs_at_end"),
            cross_move_counts=concatenate("cross_move_counts"),
            move_iterations=max(part.move_iterations for part in parts),
            initial_costs=concatenate("initial_costs"),
            initial_route_starts=concatenate("initial_route_starts"),
            two_opt_move_counts=concatenate("two_opt_move_counts"),
            operator_move_counts=concatenate("operator_move_counts"),
            initial_two_opt_move_counts=concatenate(
                "initial_two_opt_move_counts"
            ),
            post_cross_two_opt_move_counts=concatenate(
                "post_cross_two_opt_move_counts"
            ),
        )
    else:
        fast = run_non_tw_chunk(permutations)
    if not validate_and_fallback:
        return fast

    # Length-constrained variants without time windows use the fast tensor
    # backend above.  Its FP32 prefix arithmetic can encounter the same rare
    # boundary-rounding failure as the compact-TW backend, especially after a
    # long M12 trajectory.  Validate every final endpoint with the independent
    # FP64 physical recurrence and recompute only invalid candidates from the
    # original permutation.  Replaying from the original input preserves the
    # complete neighbourhood and deterministic greedy ordering.
    valid = validate_physical_solutions(
        data, fast.permutations, fast.route_starts, normalized_flags
    )
    invalid = torch.nonzero(~valid, as_tuple=False).flatten()
    if invalid.numel() == 0:
        return fast
    if precision == "float64":
        raise RuntimeError("FP64 Unified fallback produced an infeasible solution")

    fallback_data = data.index_select(0, invalid % data.shape[0])
    fallback = gpu_unified_move(
        fallback_data,
        permutations.index_select(0, invalid),
        normalized_flags,
        max_moves=max_moves,
        precision="float64",
        split_chunk_size=None,
        two_opt_tile_size=256,
        two_opt_num_warps=1,
        cross_tile_size=256,
        cross_num_warps=4,
        relocate_swap_tile_size=relocate_swap_geometry[0],
        relocate_swap_num_warps=relocate_swap_geometry[1],
        segment_tile_size=extra_geometry[0],
        segment_num_warps=extra_geometry[1],
        parallel_operator_families=False,
        check_cross_convergence=False,
        operator_mask=(True, True, True, True, enable_two_opt_star),
        precompute_distance_matrix=precompute_distances,
    )
    fallback_valid = validate_physical_solutions(
        fallback_data,
        fallback.permutations,
        fallback.route_starts,
        normalized_flags,
    )
    if not bool(fallback_valid.all().item()):
        raise RuntimeError("FP64 Unified fallback produced an infeasible solution")

    def replace(name: str) -> torch.Tensor | None:
        output = getattr(fast, name)
        source = getattr(fallback, name)
        if output is None:
            return None
        if source is None:
            raise RuntimeError(f"fallback omitted required field {name}")
        output = output.clone()
        output.index_copy_(
            0,
            invalid,
            source.to(device=output.device, dtype=output.dtype),
        )
        return output

    return GPUPostprocessResult(
        costs=replace("costs"),
        permutations=replace("permutations"),
        route_starts=replace("route_starts"),
        route_counts=replace("route_counts"),
        route_begins=replace("route_begins"),
        route_ends=replace("route_ends"),
        route_costs_at_end=replace("route_costs_at_end"),
        cross_move_counts=replace("cross_move_counts"),
        move_iterations=max(fast.move_iterations, fallback.move_iterations),
        initial_costs=replace("initial_costs"),
        initial_route_starts=replace("initial_route_starts"),
        two_opt_move_counts=replace("two_opt_move_counts"),
    )
