"""Level-free unified move schedule shared by constraint-specific entries."""

from __future__ import annotations

from typing import Sequence

import torch
import triton

from .gpu_dp import gpu_dp_split, gpu_dp_split_chunked
from .gpu_full_neighborhood import gpu_full_neighborhood_best
from .gpu_two_opt import gpu_two_opt_descent
from .gpu_utils import (
    GPUPostprocessResult, GPUSplitResult, GPUTwoOptResult,
    _compact_route_costs, _normalized_route_metadata,
    build_euclidean_distance_matrix,
)

def gpu_unified_move(
    data: torch.Tensor,
    permutations: torch.Tensor,
    flags: Sequence[bool],
    max_moves: int = 3,
    precision: str = "float32",
    split_chunk_size: int | None = 8192,
    two_opt_tile_size: int = 256,
    cross_tile_size: int = 256,
    cross_num_warps: int = 4,
    two_opt_num_warps: int = 8,
    check_cross_convergence: bool = True,
    operator_mask: Sequence[bool] | None = None,
    enable_two_opt: bool = True,
    enable_initial_two_opt: bool | None = None,
    enable_post_cross_two_opt: bool | None = None,
    initial_route_starts: torch.Tensor | None = None,
    relocate_swap_tile_size: int | None = None,
    segment_tile_size: int | None = None,
    relocate_swap_num_warps: int | None = None,
    segment_num_warps: int | None = None,
    parallel_operator_families: bool = False,
    route_slot_multiple: int | None = None,
    precompute_distance_matrix: bool = False,
    distance_matrix: torch.Tensor | None = None,
    convergence_check_interval: int = 1,
) -> GPUPostprocessResult:
    """Run exact Split followed by repeated full-neighbourhood best moves.

    Every iteration compares RELOCATE-1, SWAP-1-1, OR-OPT-2, OR-OPT-3 and
    2-OPT* together.  The globally best improving candidate is accepted and
    followed by a complete intra-route 2-opt descent.
    """
    if max_moves < 0:
        raise ValueError("max_moves must be non-negative")
    if convergence_check_interval < 1:
        raise ValueError("convergence_check_interval must be positive")
    if route_slot_multiple is not None and route_slot_multiple <= 0:
        raise ValueError("route_slot_multiple must be positive")
    if operator_mask is None:
        operator_mask = (True, True, True, True, True)
    if len(operator_mask) != 5:
        raise ValueError(
            "operator_mask must contain RELOCATE-1, SWAP-1-1, "
            "OR-OPT-2, OR-OPT-3, and 2-OPT* booleans"
        )
    (
        enable_relocate,
        enable_swap,
        enable_or_opt_2,
        enable_or_opt_3,
        enable_two_opt_star,
    ) = (bool(value) for value in operator_mask)
    if enable_initial_two_opt is None:
        enable_initial_two_opt = enable_two_opt
    if enable_post_cross_two_opt is None:
        enable_post_cross_two_opt = enable_two_opt
    n_customers = permutations.shape[1]
    dtype = torch.float64 if precision == "float64" else torch.float32
    if precompute_distance_matrix and distance_matrix is not None:
        raise ValueError(
            "provide distance_matrix or request precomputation, not both"
        )
    if precompute_distance_matrix:
        distance_matrix = build_euclidean_distance_matrix(data, dtype)
    if initial_route_starts is not None:
        if initial_route_starts.shape != permutations.shape:
            raise ValueError(
                "initial_route_starts must have the same shape as permutations"
            )
        route_starts = initial_route_starts.to(
            device=permutations.device, dtype=torch.uint8
        ).contiguous()
        if not bool(torch.all(route_starts[:, 0] == 1).item()):
            raise ValueError("every fixed solution must start with a new route")
        route_ids = route_starts.to(torch.int32).cumsum(
            dim=1, dtype=torch.int32
        ) - 1
        (
            route_ids,
            route_starts,
            route_counts,
            route_begins,
            route_ends,
            _,
        ) = _normalized_route_metadata(route_ids)
        route_costs_at_end = _compact_route_costs(
            data,
            permutations,
            route_begins,
            route_ends,
            dtype,
            is_open=bool(flags[0]),
            distance_matrix=distance_matrix,
        )
        split = GPUSplitResult(
            costs=route_costs_at_end.sum(dim=1),
            # Local-search kernels consume the explicit route metadata.  A
            # predecessor table only belongs to the DP reconstruction path.
            predecessors=torch.zeros(
                (permutations.shape[0], n_customers + 1),
                dtype=torch.int32,
                device=permutations.device,
            ),
            route_starts=route_starts,
            route_counts=route_counts,
            route_begins=route_begins,
            route_ends=route_ends,
            route_costs_at_end=route_costs_at_end,
        )
    elif split_chunk_size is None:
        split = gpu_dp_split(
            data,
            permutations,
            flags,
            precision=precision,
            distance_matrix=distance_matrix,
        )
    else:
        split = gpu_dp_split_chunked(
            data,
            permutations,
            flags,
            chunk_size=split_chunk_size,
            precision=precision,
            distance_matrix=distance_matrix,
        )
    if enable_initial_two_opt:
        current = gpu_two_opt_descent(
            data,
            permutations,
            flags,
            split=split,
            precision=precision,
            tile_size=two_opt_tile_size,
            candidate_num_warps=two_opt_num_warps,
            distance_matrix=distance_matrix,
        )
        two_opt_move_counts = current.move_counts.clone()
        initial_two_opt_move_counts = current.move_counts.clone()
    else:
        current = GPUTwoOptResult(
            costs=split.costs,
            permutations=permutations,
            route_starts=split.route_starts,
            route_counts=split.route_counts,
            route_begins=split.route_begins,
            route_ends=split.route_ends,
            route_costs_at_end=split.route_costs_at_end,
            move_counts=torch.zeros_like(split.route_counts),
            iterations=0,
        )
        two_opt_move_counts = torch.zeros_like(split.route_counts)
        initial_two_opt_move_counts = torch.zeros_like(split.route_counts)
    post_cross_two_opt_move_counts = torch.zeros_like(split.route_counts)
    cross_move_counts = torch.zeros(
        permutations.shape[0], dtype=torch.int32, device=permutations.device
    )
    operator_move_counts = torch.zeros(
        (permutations.shape[0], 5),
        dtype=torch.int32,
        device=permutations.device,
    )
    # Keep the exact search while bounding data-dependent Triton
    # specializations to powers of two.
    observed_route_slots = int(split.route_counts.max().item())
    if route_slot_multiple is None:
        max_route_slots = triton.next_power_of_2(observed_route_slots)
    else:
        max_route_slots = (
            (observed_route_slots + route_slot_multiple - 1)
            // route_slot_multiple
            * route_slot_multiple
        )
    max_route_slots = min(n_customers, max_route_slots)
    move_iterations = 0
    for move_round in range(max_moves):
        cross = gpu_full_neighborhood_best(
            data,
            current.permutations,
            flags,
            current,
            precision=precision,
            tile_size=cross_tile_size,
            max_route_slots=max_route_slots,
            candidate_num_warps=cross_num_warps,
            enable_relocate=enable_relocate,
            enable_swap=enable_swap,
            enable_or_opt_2=enable_or_opt_2,
            enable_or_opt_3=enable_or_opt_3,
            enable_two_opt_star=enable_two_opt_star,
            relocate_swap_tile_size=relocate_swap_tile_size,
            segment_tile_size=segment_tile_size,
            relocate_swap_num_warps=relocate_swap_num_warps,
            segment_num_warps=segment_num_warps,
            parallel_operator_families=parallel_operator_families,
            distance_matrix=distance_matrix,
        )
        if (
            check_cross_convergence
            and (move_round + 1) % convergence_check_interval == 0
            and not bool(cross.improved.any().item())
        ):
            break
        cross_move_counts += cross.improved.to(torch.int32)
        operator_move_counts[:, 0] += (cross.move_kinds == 1).to(torch.int32)
        operator_move_counts[:, 1] += (cross.move_kinds == 2).to(torch.int32)
        operator_move_counts[:, 2] += (
            (cross.move_kinds == 3) & (cross.move_lengths == 2)
        ).to(torch.int32)
        operator_move_counts[:, 3] += (
            (cross.move_kinds == 3) & (cross.move_lengths == 3)
        ).to(torch.int32)
        operator_move_counts[:, 4] += (cross.move_kinds == 4).to(torch.int32)
        move_iterations += 1
        if enable_post_cross_two_opt:
            current = gpu_two_opt_descent(
                data,
                cross.permutations,
                flags,
                split=cross,
                precision=precision,
                tile_size=two_opt_tile_size,
                candidate_num_warps=two_opt_num_warps,
                distance_matrix=distance_matrix,
            )
            two_opt_move_counts += current.move_counts
            post_cross_two_opt_move_counts += current.move_counts
        else:
            current = cross
    return GPUPostprocessResult(
        costs=current.costs,
        permutations=current.permutations,
        route_starts=current.route_starts,
        route_counts=current.route_counts,
        route_begins=current.route_begins,
        route_ends=current.route_ends,
        route_costs_at_end=current.route_costs_at_end,
        cross_move_counts=cross_move_counts,
        move_iterations=move_iterations,
        initial_costs=split.costs,
        initial_route_starts=split.route_starts,
        two_opt_move_counts=two_opt_move_counts,
        operator_move_counts=operator_move_counts,
        initial_two_opt_move_counts=initial_two_opt_move_counts,
        post_cross_two_opt_move_counts=post_cross_two_opt_move_counts,
    )
