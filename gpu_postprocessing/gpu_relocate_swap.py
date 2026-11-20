"""GPU relocate/swap relocate/swap candidate search and application."""

from __future__ import annotations

import triton
import triton.language as tl

from .gpu_utils import (
    _euclidean_distance,
    _lookup_or_euclidean_distance,
)

@triton.jit
def _cvrp_relocate_swap_tile_kernel(
    data_ptr,
    distance_matrix_ptr,
    permutation_ptr,
    route_id_ptr,
    route_begin_ptr,
    route_end_ptr,
    route_end_by_id_ptr,
    route_linehaul_ptr,
    route_backhaul_ptr,
    last_positive_ptr,
    first_negative_ptr,
    route_cost_ptr,
    route_count_ptr,
    tile_delta_ptr,
    tile_candidate_ptr,
    tile_rank_ptr,
    n_customers: tl.constexpr,
    data_batch_size: tl.constexpr,
    shared_static_data: tl.constexpr,
    gap_count: tl.constexpr,
    tile_size: tl.constexpr,
    n_tiles: tl.constexpr,
    is_open: tl.constexpr,
    has_backhaul: tl.constexpr,
    has_length_limit: tl.constexpr,
    use_fp64: tl.constexpr,
    cpp_tie_break: tl.constexpr,
    enable_relocate,
    enable_swap,
    use_distance_matrix: tl.constexpr,
):
    """O(1)-per-candidate CVRP/OVRP RELOCATE-1 and SWAP-1-1."""
    batch_id = tl.program_id(0)
    tile_id = tl.program_id(1)
    lanes = tl.arange(0, tile_size)
    encoded = tile_id * tile_size + lanes
    relocate_count = n_customers * gap_count
    total_candidates = relocate_count + n_customers * n_customers
    valid = encoded < total_candidates
    is_relocate = encoded < relocate_count
    valid &= tl.where(is_relocate, enable_relocate, enable_swap)
    source_pos = tl.where(
        is_relocate,
        encoded // gap_count,
        (encoded - relocate_count) // n_customers,
    )
    target_token = tl.where(
        is_relocate,
        encoded - source_pos * gap_count,
        encoded - relocate_count - source_pos * n_customers,
    )
    base = batch_id * n_customers
    data_batch_id = batch_id % data_batch_size if shared_static_data else batch_id
    data_base = data_batch_id * (n_customers + 1) * 7
    distance_base = data_batch_id * (n_customers + 1) * (n_customers + 1)
    source_route = tl.load(
        route_id_ptr + base + source_pos,
        mask=valid,
        other=-1,
    )
    source_begin = tl.load(
        route_begin_ptr + base + source_pos,
        mask=valid,
        other=0,
    )
    source_end = tl.load(
        route_end_ptr + base + source_pos,
        mask=valid,
        other=0,
    )
    source_node = tl.load(
        permutation_ptr + base + source_pos,
        mask=valid,
        other=0,
    )
    source_previous = tl.load(
        permutation_ptr + base + source_pos - 1,
        mask=valid & (source_pos > source_begin),
        other=0,
    )
    source_next = tl.load(
        permutation_ptr + base + source_pos + 1,
        mask=valid & (source_pos < source_end),
        other=0,
    )

    target_is_customer_gap = target_token < n_customers
    target_route = tl.where(
        is_relocate & target_is_customer_gap,
        tl.load(
            route_id_ptr + base + target_token,
            mask=valid & is_relocate & target_is_customer_gap,
            other=-1,
        ),
        target_token - n_customers,
    )
    target_route = tl.where(
        is_relocate,
        target_route,
        tl.load(
            route_id_ptr + base + target_token,
            mask=valid & ~is_relocate,
            other=-1,
        ),
    )
    route_count = tl.load(route_count_ptr + batch_id)
    valid &= source_route >= 0
    valid &= target_route >= 0
    valid &= target_route < route_count
    valid &= source_route != target_route
    valid &= is_relocate | (source_route < target_route)
    target_end = tl.load(
        route_end_by_id_ptr + base + target_route,
        mask=valid,
        other=0,
    )
    target_begin = tl.load(
        route_begin_ptr + base + target_end,
        mask=valid,
        other=0,
    )
    target_position = target_token
    target_position = tl.where(
        is_relocate & ~target_is_customer_gap,
        target_end + 1,
        target_position,
    )

    # RELOCATE-1 boundary delta and capacity.
    target_previous = tl.load(
        permutation_ptr + base + target_position - 1,
        mask=valid & is_relocate & (target_position > target_begin),
        other=0,
    )
    target_next = tl.load(
        permutation_ptr + base + target_position,
        mask=valid & is_relocate & (target_position <= target_end),
        other=0,
    )
    source_has_out = source_pos < source_end
    target_has_out = target_position <= target_end
    if not is_open:
        source_has_out = source_has_out | True
        target_has_out = target_has_out | True
    remove_delta = -_lookup_or_euclidean_distance(
        data_ptr, distance_matrix_ptr, data_base, distance_base,
        source_previous, source_node, valid, n_customers + 1,
        use_fp64, use_distance_matrix,
    )
    remove_delta += tl.where(
        source_has_out,
        _lookup_or_euclidean_distance(
            data_ptr, distance_matrix_ptr, data_base, distance_base,
            source_previous, source_next, valid, n_customers + 1,
            use_fp64, use_distance_matrix,
        )
        - _lookup_or_euclidean_distance(
            data_ptr, distance_matrix_ptr, data_base, distance_base,
            source_node, source_next, valid, n_customers + 1,
            use_fp64, use_distance_matrix,
        ),
        0.0,
    )
    insert_delta = _lookup_or_euclidean_distance(
        data_ptr, distance_matrix_ptr, data_base, distance_base,
        target_previous, source_node, valid, n_customers + 1,
        use_fp64, use_distance_matrix,
    )
    insert_delta += tl.where(
        target_has_out,
        _lookup_or_euclidean_distance(
            data_ptr, distance_matrix_ptr, data_base, distance_base,
            source_node, target_next, valid, n_customers + 1,
            use_fp64, use_distance_matrix,
        )
        - _lookup_or_euclidean_distance(
            data_ptr, distance_matrix_ptr, data_base, distance_base,
            target_previous, target_next, valid, n_customers + 1,
            use_fp64, use_distance_matrix,
        ),
        0.0,
    )
    source_demand = tl.load(
        data_ptr + data_base + source_node * 7 + 2,
        mask=valid,
        other=0.0,
    )
    if use_fp64:
        source_demand = source_demand.to(tl.float64)
    target_linehaul = tl.load(
        route_linehaul_ptr + base + target_route,
        mask=valid,
        other=float("inf"),
    )
    source_linehaul = tl.maximum(source_demand, 0.0)
    source_backhaul = tl.maximum(-source_demand, 0.0)
    relocate_feasible = (
        target_linehaul + source_linehaul <= 1.0 + 1.0e-6
    )
    if has_backhaul:
        target_backhaul = tl.load(
            route_backhaul_ptr + base + target_route,
            mask=valid,
            other=float("inf"),
        )
        relocate_feasible &= (
            target_backhaul + source_backhaul <= 1.0 + 1.0e-6
        )
        target_phase_offset = base + target_route
        target_last_positive = tl.load(
            last_positive_ptr + target_phase_offset,
            mask=valid,
            other=-1,
        )
        target_first_negative = tl.load(
            first_negative_ptr + target_phase_offset,
            mask=valid,
            other=n_customers,
        )
        relocate_feasible &= ~(
            (
                (source_demand > 1.0e-6)
                & (target_position > target_first_negative)
            )
            | (
                (source_demand < -1.0e-6)
                & (target_position <= target_last_positive)
            )
        )
    relocate_delta = remove_delta + insert_delta
    if has_length_limit:
        distance_limit = tl.load(data_ptr + data_base + 6)
        source_current_cost = tl.load(
            route_cost_ptr + base + source_end,
            mask=valid,
            other=float("inf"),
        )
        target_current_cost = tl.load(
            route_cost_ptr + base + target_end,
            mask=valid,
            other=float("inf"),
        )
        if use_fp64:
            distance_limit = distance_limit.to(tl.float64)
        relocate_feasible &= (
            (source_current_cost + remove_delta
             <= distance_limit + 1.0e-6)
            & (target_current_cost + insert_delta
               <= distance_limit + 1.0e-6)
        )

    # SWAP-1-1 boundary delta and capacity.
    target_node = tl.load(
        permutation_ptr + base + target_position,
        mask=valid & ~is_relocate,
        other=0,
    )
    target_previous_swap = tl.load(
        permutation_ptr + base + target_position - 1,
        mask=valid & ~is_relocate & (target_position > target_begin),
        other=0,
    )
    target_next_swap = tl.load(
        permutation_ptr + base + target_position + 1,
        mask=valid & ~is_relocate & (target_position < target_end),
        other=0,
    )
    source_swap_delta = (
        _lookup_or_euclidean_distance(
            data_ptr, distance_matrix_ptr, data_base, distance_base,
            source_previous, target_node, valid, n_customers + 1,
            use_fp64, use_distance_matrix,
        )
        - _lookup_or_euclidean_distance(
            data_ptr, distance_matrix_ptr, data_base, distance_base,
            source_previous, source_node, valid, n_customers + 1,
            use_fp64, use_distance_matrix,
        )
    )
    source_swap_delta += tl.where(
        source_has_out,
        _lookup_or_euclidean_distance(
            data_ptr, distance_matrix_ptr, data_base, distance_base,
            target_node, source_next, valid, n_customers + 1,
            use_fp64, use_distance_matrix,
        )
        - _lookup_or_euclidean_distance(
            data_ptr, distance_matrix_ptr, data_base, distance_base,
            source_node, source_next, valid, n_customers + 1,
            use_fp64, use_distance_matrix,
        ),
        0.0,
    )
    target_swap_has_out = target_position < target_end
    if not is_open:
        target_swap_has_out = target_swap_has_out | True
    target_swap_delta = (
        _lookup_or_euclidean_distance(
            data_ptr, distance_matrix_ptr, data_base, distance_base,
            target_previous_swap, source_node, valid, n_customers + 1,
            use_fp64, use_distance_matrix,
        )
        - _lookup_or_euclidean_distance(
            data_ptr, distance_matrix_ptr, data_base, distance_base,
            target_previous_swap, target_node, valid, n_customers + 1,
            use_fp64, use_distance_matrix,
        )
    )
    target_swap_delta += tl.where(
        target_swap_has_out,
        _lookup_or_euclidean_distance(
            data_ptr, distance_matrix_ptr, data_base, distance_base,
            source_node, target_next_swap, valid, n_customers + 1,
            use_fp64, use_distance_matrix,
        )
        - _lookup_or_euclidean_distance(
            data_ptr, distance_matrix_ptr, data_base, distance_base,
            target_node, target_next_swap, valid, n_customers + 1,
            use_fp64, use_distance_matrix,
        ),
        0.0,
    )
    target_demand = tl.load(
        data_ptr + data_base + target_node * 7 + 2,
        mask=valid & ~is_relocate,
        other=0.0,
    )
    if use_fp64:
        target_demand = target_demand.to(tl.float64)
    source_route_linehaul = tl.load(
        route_linehaul_ptr + base + source_route,
        mask=valid,
        other=float("inf"),
    )
    target_node_linehaul = tl.maximum(target_demand, 0.0)
    target_node_backhaul = tl.maximum(-target_demand, 0.0)
    swap_feasible = (
        (
            source_route_linehaul - source_linehaul
            + target_node_linehaul <= 1.0 + 1.0e-6
        )
        & (
            target_linehaul - target_node_linehaul
            + source_linehaul <= 1.0 + 1.0e-6
        )
    )
    if has_backhaul:
        source_route_backhaul = tl.load(
            route_backhaul_ptr + base + source_route,
            mask=valid,
            other=float("inf"),
        )
        swap_feasible &= (
            source_route_backhaul - source_backhaul
            + target_node_backhaul <= 1.0 + 1.0e-6
        ) & (
            target_backhaul - target_node_backhaul
            + source_backhaul <= 1.0 + 1.0e-6
        )
        source_phase_offset = base + source_route
        source_last_positive = tl.load(
            last_positive_ptr + source_phase_offset,
            mask=valid,
            other=-1,
        )
        source_first_negative = tl.load(
            first_negative_ptr + source_phase_offset,
            mask=valid,
            other=n_customers,
        )
        source_order_ok = ~(
            (
                (target_demand > 1.0e-6)
                & (source_pos > source_first_negative)
            )
            | (
                (target_demand < -1.0e-6)
                & (source_pos < source_last_positive)
            )
        )
        target_order_ok = ~(
            (
                (source_demand > 1.0e-6)
                & (target_position > target_first_negative)
            )
            | (
                (source_demand < -1.0e-6)
                & (target_position < target_last_positive)
            )
        )
        swap_feasible &= source_order_ok & target_order_ok
    swap_delta = source_swap_delta + target_swap_delta
    if has_length_limit:
        swap_feasible &= (
            (source_current_cost + source_swap_delta
             <= distance_limit + 1.0e-6)
            & (target_current_cost + target_swap_delta
               <= distance_limit + 1.0e-6)
        )
    delta = tl.where(is_relocate, relocate_delta, swap_delta)
    feasible = tl.where(is_relocate, relocate_feasible, swap_feasible)
    score = tl.where(valid & feasible & (delta < -1.0e-7), delta, float("inf"))
    selected_delta = tl.min(score, axis=0)
    if cpp_tie_break:
        route_slots = gap_count - n_customers
        target_local = target_position - target_begin
        relocate_rank = (
            source_pos * route_slots * (n_customers + 1)
            + target_route * (n_customers + 1)
            + target_local
        )
        source_local = source_pos - source_begin
        target_local_swap = target_position - target_begin
        swap_rank = (
            n_customers * route_slots * (n_customers + 1)
            + (
                (
                    source_route * route_slots + target_route
                ) * n_customers + source_local
            ) * n_customers
            + target_local_swap
        )
        candidate_rank = tl.where(is_relocate, relocate_rank, swap_rank)
        tied_rank = tl.where(
            score <= selected_delta + 1.0e-7,
            candidate_rank,
            2147483647,
        )
        selected_rank = tl.min(tied_rank, axis=0)
        selected_lane = tl.argmin(tied_rank, axis=0, tie_break_left=True)
    else:
        selected_lane = tl.argmin(score, axis=0, tie_break_left=True)
        selected_rank = tile_id * tile_size + selected_lane
    output_offset = batch_id * n_tiles + tile_id
    tl.store(tile_delta_ptr + output_offset, selected_delta)
    if cpp_tie_break:
        tl.store(tile_rank_ptr + output_offset, selected_rank)
    tl.store(
        tile_candidate_ptr + output_offset,
        tile_id * tile_size + selected_lane,
    )


@triton.jit
def _relocate_swap_reduce_kernel(
    tile_delta_ptr,
    tile_candidate_ptr,
    tile_rank_ptr,
    route_id_ptr,
    route_end_by_id_ptr,
    route_count_ptr,
    best_delta_ptr,
    best_kind_ptr,
    best_source_ptr,
    best_target_ptr,
    best_target_route_ptr,
    n_customers: tl.constexpr,
    gap_count: tl.constexpr,
    n_tiles: tl.constexpr,
    block_tiles: tl.constexpr,
    cpp_tie_break: tl.constexpr,
):
    batch_id = tl.program_id(0)
    tiles = tl.arange(0, block_tiles)
    valid = tiles < n_tiles
    deltas = tl.load(
        tile_delta_ptr + batch_id * n_tiles + tiles,
        mask=valid,
        other=float("inf"),
    )
    minimum_delta = tl.min(deltas, axis=0)
    if cpp_tie_break:
        ranks = tl.load(
            tile_rank_ptr + batch_id * n_tiles + tiles,
            mask=valid & (deltas <= minimum_delta + 1.0e-7),
            other=2147483647,
        )
        selected_tile = tl.argmin(ranks, axis=0, tie_break_left=True)
        selected_delta = minimum_delta
    else:
        selected_tile = tl.argmin(deltas, axis=0, tie_break_left=True)
        selected_delta = minimum_delta
    encoded = tl.load(
        tile_candidate_ptr + batch_id * n_tiles + selected_tile
    )
    relocate_count = n_customers * gap_count
    is_relocate = encoded < relocate_count
    source = tl.where(
        is_relocate,
        encoded // gap_count,
        (encoded - relocate_count) // n_customers,
    )
    token = tl.where(
        is_relocate,
        encoded - source * gap_count,
        encoded - relocate_count - source * n_customers,
    )
    base = batch_id * n_customers
    gap_is_customer = token < n_customers
    target_route = tl.where(
        is_relocate & gap_is_customer,
        tl.load(
            route_id_ptr + base + token,
            mask=is_relocate & gap_is_customer,
            other=-1,
        ),
        token - n_customers,
    )
    target_route = tl.where(
        is_relocate,
        target_route,
        tl.load(
            route_id_ptr + base + token,
            mask=~is_relocate,
            other=-1,
        ),
    )
    route_count = tl.load(route_count_ptr + batch_id)
    target_end = tl.load(
        route_end_by_id_ptr + base + target_route,
        mask=(target_route >= 0) & (target_route < route_count),
        other=0,
    )
    target_position = tl.where(
        is_relocate & ~gap_is_customer,
        target_end + 1,
        token,
    )
    has_move = selected_delta < -1.0e-7
    tl.store(best_delta_ptr + batch_id, tl.where(has_move, selected_delta, 0.0))
    move_kind = tl.where(is_relocate, 1, 2)
    tl.store(best_kind_ptr + batch_id, tl.where(has_move, move_kind, 0))
    tl.store(best_source_ptr + batch_id, tl.where(has_move, source, -1))
    tl.store(
        best_target_ptr + batch_id,
        tl.where(has_move, target_position, -1),
    )
    tl.store(
        best_target_route_ptr + batch_id,
        tl.where(has_move, target_route, -1),
    )
