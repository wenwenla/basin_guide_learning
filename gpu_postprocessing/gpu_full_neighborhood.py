"""GPU full-neighbourhood bounded segment-exchange candidate search and application."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Sequence

import torch
import triton
import triton.language as tl

from .gpu_relocate_swap import (
    _cvrp_relocate_swap_tile_kernel,
    _relocate_swap_reduce_kernel,
)
from .gpu_utils import (
    GPUCrossResult, GPUSplitResult, GPUTwoOptResult,
    _compact_edge_prefix, _compact_load_metadata, _compact_route_costs,
    _euclidean_distance, _lookup_or_euclidean_distance,
    _normalized_route_metadata, operator_family_stream,
    _route_end_by_id,
)

_operator_family_stream = operator_family_stream


@triton.jit
def _cvrp_segment_capacity_compact_kernel(
    route_id_ptr,
    route_begin_ptr,
    route_end_by_id_ptr,
    route_linehaul_ptr,
    linehaul_prefix_ptr,
    route_count_ptr,
    tile_count_ptr,
    tile_offset_ptr,
    candidate_queue_ptr,
    candidate_count_ptr,
    n_customers: tl.constexpr,
    gap_count: tl.constexpr,
    tile_size: tl.constexpr,
    n_tiles: tl.constexpr,
    queue_stride: tl.constexpr,
    enable_or_opt_2,
    enable_or_opt_3,
    enable_two_opt_star,
    scatter: tl.constexpr,
    atomic_scatter: tl.constexpr,
):
    """Count or scatter structurally and capacity-feasible CVRP candidates.

    The queue stores the original dense candidate encoding.  Consequently,
    compacted evaluation preserves the production canonical rank and exact
    tie-breaking semantics even though invalid lanes disappear physically.
    """
    batch_id = tl.program_id(0)
    tile_id = tl.program_id(1)
    lanes = tl.arange(0, tile_size)
    encoded = tile_id * tile_size + lanes
    or_count = n_customers * 2 * gap_count * 2
    total_candidates = or_count + gap_count * gap_count
    valid = encoded < total_candidates
    is_or_opt = encoded < or_count

    or_value = encoded
    or_value //= 2  # Ignore orientation: capacity is orientation invariant.
    target_token = or_value % gap_count
    or_value //= gap_count
    segment_length = 2 + (or_value % 2)
    source_pos = or_value // 2
    enabled_or_opt = tl.where(
        segment_length == 2, enable_or_opt_2, enable_or_opt_3
    )
    valid &= tl.where(is_or_opt, enabled_or_opt, enable_two_opt_star)

    base = batch_id * n_customers
    prefix_base = batch_id * (n_customers + 1)
    route_count = tl.load(route_count_ptr + batch_id)

    source_route = tl.load(
        route_id_ptr + base + source_pos,
        mask=valid & is_or_opt,
        other=-1,
    )
    source_end = tl.load(
        route_end_by_id_ptr + base + source_route,
        mask=valid & is_or_opt & (source_route >= 0),
        other=0,
    )
    target_is_customer = target_token < n_customers
    target_route = tl.where(
        target_is_customer,
        tl.load(
            route_id_ptr + base + target_token,
            mask=valid & is_or_opt & target_is_customer,
            other=-1,
        ),
        target_token - n_customers,
    )
    valid_or = (
        is_or_opt
        & (source_route >= 0)
        & (target_route >= 0)
        & (target_route < route_count)
        & (source_route != target_route)
        & (source_pos + segment_length - 1 <= source_end)
    )
    segment_linehaul = (
        tl.load(
            linehaul_prefix_ptr + prefix_base + source_pos + segment_length,
            mask=valid & valid_or,
            other=0.0,
        )
        - tl.load(
            linehaul_prefix_ptr + prefix_base + source_pos,
            mask=valid & valid_or,
            other=0.0,
        )
    )
    target_linehaul = tl.load(
        route_linehaul_ptr + base + target_route,
        mask=valid & valid_or,
        other=float("inf"),
    )
    valid_or &= target_linehaul + segment_linehaul <= 1.0 + 1.0e-6

    star_value = encoded - or_count
    first_token = star_value // gap_count
    second_token = star_value % gap_count
    first_is_customer = first_token < n_customers
    second_is_customer = second_token < n_customers
    first_route = tl.where(
        first_is_customer,
        tl.load(
            route_id_ptr + base + first_token,
            mask=valid & ~is_or_opt & first_is_customer,
            other=-1,
        ),
        first_token - n_customers,
    )
    second_route = tl.where(
        second_is_customer,
        tl.load(
            route_id_ptr + base + second_token,
            mask=valid & ~is_or_opt & second_is_customer,
            other=-1,
        ),
        second_token - n_customers,
    )
    first_end = tl.load(
        route_end_by_id_ptr + base + first_route,
        mask=(valid & ~is_or_opt & (first_route >= 0)
              & (first_route < route_count)),
        other=0,
    )
    second_end = tl.load(
        route_end_by_id_ptr + base + second_route,
        mask=(valid & ~is_or_opt & (second_route >= 0)
              & (second_route < route_count)),
        other=0,
    )
    first_begin = tl.load(
        route_begin_ptr + base + first_end,
        mask=valid & ~is_or_opt,
        other=0,
    )
    second_begin = tl.load(
        route_begin_ptr + base + second_end,
        mask=valid & ~is_or_opt,
        other=0,
    )
    first_cut = tl.where(first_is_customer, first_token, first_end + 1)
    second_cut = tl.where(second_is_customer, second_token, second_end + 1)
    valid_star = (
        ~is_or_opt
        & (first_route >= 0)
        & (second_route >= 0)
        & (first_route < second_route)
        & (second_route < route_count)
        & ~((first_cut == first_begin) & (second_cut == second_begin))
        & ~((first_cut == first_end + 1) & (second_cut == second_end + 1))
    )
    first_prefix_linehaul = (
        tl.load(
            linehaul_prefix_ptr + prefix_base + first_cut,
            mask=valid & valid_star,
            other=0.0,
        )
        - tl.load(
            linehaul_prefix_ptr + prefix_base + first_begin,
            mask=valid & valid_star,
            other=0.0,
        )
    )
    second_prefix_linehaul = (
        tl.load(
            linehaul_prefix_ptr + prefix_base + second_cut,
            mask=valid & valid_star,
            other=0.0,
        )
        - tl.load(
            linehaul_prefix_ptr + prefix_base + second_begin,
            mask=valid & valid_star,
            other=0.0,
        )
    )
    first_linehaul = tl.load(
        route_linehaul_ptr + base + first_route,
        mask=valid & valid_star,
        other=float("inf"),
    )
    second_linehaul = tl.load(
        route_linehaul_ptr + base + second_route,
        mask=valid & valid_star,
        other=float("inf"),
    )
    first_new_linehaul = (
        first_prefix_linehaul + second_linehaul - second_prefix_linehaul
    )
    second_new_linehaul = (
        second_prefix_linehaul + first_linehaul - first_prefix_linehaul
    )
    valid_star &= (
        (first_new_linehaul <= 1.0 + 1.0e-6)
        & (second_new_linehaul <= 1.0 + 1.0e-6)
    )

    keep = valid & tl.where(is_or_opt, valid_or, valid_star)
    kept = keep.to(tl.int32)
    tile_count = tl.sum(kept, axis=0)
    count_offset = batch_id * n_tiles + tile_id
    if scatter:
        local_offset = tl.cumsum(kept, axis=0) - 1
        if atomic_scatter:
            tile_offset = tl.atomic_add(
                candidate_count_ptr + batch_id, tile_count
            )
        else:
            tile_offset = tl.load(tile_offset_ptr + count_offset)
        queue_offset = batch_id * queue_stride + tile_offset + local_offset
        tl.store(candidate_queue_ptr + queue_offset, encoded, mask=keep)
    else:
        tl.store(tile_count_ptr + count_offset, tile_count)


@triton.jit
def _cvrp_segment_tile_kernel(
    data_ptr,
    distance_matrix_ptr,
    permutation_ptr,
    route_id_ptr,
    route_begin_ptr,
    route_end_by_id_ptr,
    route_linehaul_ptr,
    route_backhaul_ptr,
    linehaul_prefix_ptr,
    backhaul_prefix_ptr,
    last_positive_ptr,
    first_negative_ptr,
    route_cost_ptr,
    edge_prefix_ptr,
    route_count_ptr,
    tile_delta_ptr,
    tile_candidate_ptr,
    tile_rank_ptr,
    candidate_queue_ptr,
    candidate_count_ptr,
    n_customers: tl.constexpr,
    data_batch_size: tl.constexpr,
    shared_static_data: tl.constexpr,
    gap_count: tl.constexpr,
    tile_size: tl.constexpr,
    n_tiles: tl.constexpr,
    tile_base,
    is_open: tl.constexpr,
    has_backhaul: tl.constexpr,
    has_length_limit: tl.constexpr,
    use_fp64: tl.constexpr,
    cpp_tie_break: tl.constexpr,
    enable_or_opt_2,
    enable_or_opt_3,
    enable_two_opt_star,
    candidate_mode: tl.constexpr,
    use_candidate_queue: tl.constexpr,
    queue_stride: tl.constexpr,
    use_distance_matrix: tl.constexpr,
):
    """O(1)-per-candidate CVRP/OVRP OR-OPT-2/3 and 2-OPT*."""
    batch_id = tl.program_id(0)
    # CUDA limits grid.y to 65,535 programs.  Large instances can require
    # more segment tiles, so the host launches consecutive grid-y chunks and
    # supplies the global tile offset explicitly.
    tile_id = tl.program_id(1) + tile_base
    lanes = tl.arange(0, tile_size)
    local_encoded = tile_id * tile_size + lanes
    or_count = n_customers * 2 * gap_count * 2
    total_candidates = or_count + gap_count * gap_count
    if use_candidate_queue:
        candidate_count = tl.load(candidate_count_ptr + batch_id)
        valid = local_encoded < candidate_count
        encoded = tl.load(
            candidate_queue_ptr + batch_id * queue_stride + local_encoded,
            mask=valid,
            other=0,
        ).to(tl.int32)
        local_total = candidate_count
    elif candidate_mode == 1:
        # Compact OR-OPT-2-only profile grid.  Map the compact local index
        # back to the production encoding consumed by the common reducer.
        per_source = gap_count * 2
        source_index = local_encoded // per_source
        encoded = source_index * (2 * per_source) + local_encoded % per_source
        local_total = n_customers * per_source
    elif candidate_mode == 2:
        # Compact OR-OPT-3-only profile grid.
        per_source = gap_count * 2
        source_index = local_encoded // per_source
        encoded = (
            source_index * (2 * per_source)
            + per_source
            + local_encoded % per_source
        )
        local_total = n_customers * per_source
    elif candidate_mode == 3:
        # Compact 2-OPT*-only profile grid.
        encoded = or_count + local_encoded
        local_total = gap_count * gap_count
    elif candidate_mode == 4:
        # One-tile empty grid used to measure non-Extended shared overhead.
        encoded = local_encoded
        local_total = 0
    else:
        encoded = local_encoded
        local_total = total_candidates
    if not use_candidate_queue:
        valid = local_encoded < local_total
    is_or_opt = encoded < or_count
    or_value = encoded
    reverse_segment = (or_value % 2) != 0
    or_value //= 2
    target_token = or_value % gap_count
    or_value //= gap_count
    segment_length = 2 + (or_value % 2)
    enabled_or_opt = tl.where(
        segment_length == 2, enable_or_opt_2, enable_or_opt_3
    )
    valid &= tl.where(is_or_opt, enabled_or_opt, enable_two_opt_star)
    source_pos = or_value // 2
    star_value = encoded - or_count
    first_token = star_value // gap_count
    second_token = star_value % gap_count
    base = batch_id * n_customers
    prefix_base = batch_id * (n_customers + 1)
    data_batch_id = batch_id % data_batch_size if shared_static_data else batch_id
    data_base = data_batch_id * (n_customers + 1) * 7
    distance_base = data_batch_id * (n_customers + 1) * (n_customers + 1)
    route_count = tl.load(route_count_ptr + batch_id)

    # OR-OPT metadata.
    source_route = tl.load(
        route_id_ptr + base + source_pos,
        mask=valid & is_or_opt,
        other=-1,
    )
    source_end = tl.load(
        route_end_by_id_ptr + base + source_route,
        mask=valid & is_or_opt & (source_route >= 0),
        other=0,
    )
    source_begin = tl.load(
        route_begin_ptr + base + source_end,
        mask=valid & is_or_opt,
        other=0,
    )
    target_is_customer = target_token < n_customers
    target_route = tl.where(
        target_is_customer,
        tl.load(
            route_id_ptr + base + target_token,
            mask=valid & is_or_opt & target_is_customer,
            other=-1,
        ),
        target_token - n_customers,
    )
    target_end = tl.load(
        route_end_by_id_ptr + base + target_route,
        mask=valid & is_or_opt & (target_route >= 0)
        & (target_route < route_count),
        other=0,
    )
    target_begin = tl.load(
        route_begin_ptr + base + target_end,
        mask=valid & is_or_opt,
        other=0,
    )
    target_cut = tl.where(
        target_is_customer, target_token, target_end + 1
    )
    valid_or = (
        is_or_opt
        & (source_route >= 0)
        & (target_route >= 0)
        & (target_route < route_count)
        & (source_route != target_route)
        & (source_pos + segment_length - 1 <= source_end)
    )
    # Capacity is invariant across all insertion gaps of one target route.
    # Reject an infeasible (segment, target-route) pair before loading any
    # boundary coordinates or evaluating its insertion delta.
    segment_linehaul = (
        tl.load(
            linehaul_prefix_ptr + prefix_base + source_pos + segment_length,
            mask=valid_or,
            other=0.0,
        )
        - tl.load(
            linehaul_prefix_ptr + prefix_base + source_pos,
            mask=valid_or,
            other=0.0,
        )
    )
    target_linehaul = tl.load(
        route_linehaul_ptr + base + target_route,
        mask=valid_or,
        other=float("inf"),
    )
    valid_or &= target_linehaul + segment_linehaul <= 1.0 + 1.0e-6
    if has_backhaul:
        segment_backhaul = (
            tl.load(
                backhaul_prefix_ptr
                + prefix_base + source_pos + segment_length,
                mask=valid_or,
                other=0.0,
            )
            - tl.load(
                backhaul_prefix_ptr + prefix_base + source_pos,
                mask=valid_or,
                other=0.0,
            )
        )
        target_backhaul = tl.load(
            route_backhaul_ptr + base + target_route,
            mask=valid_or,
            other=float("inf"),
        )
        valid_or &= target_backhaul + segment_backhaul <= 1.0 + 1.0e-6
    source_previous = tl.load(
        permutation_ptr + base + source_pos - 1,
        mask=valid_or & (source_pos > source_begin),
        other=0,
    )
    first_node = tl.load(
        permutation_ptr + base + source_pos,
        mask=valid_or,
        other=0,
    )
    last_node = tl.load(
        permutation_ptr + base + source_pos + segment_length - 1,
        mask=valid_or,
        other=0,
    )
    source_next = tl.load(
        permutation_ptr + base + source_pos + segment_length,
        mask=valid_or & (source_pos + segment_length <= source_end),
        other=0,
    )
    target_previous = tl.load(
        permutation_ptr + base + target_cut - 1,
        mask=valid_or & (target_cut > target_begin),
        other=0,
    )
    target_next = tl.load(
        permutation_ptr + base + target_cut,
        mask=valid_or & (target_cut <= target_end),
        other=0,
    )
    insert_first = tl.where(reverse_segment, last_node, first_node)
    insert_last = tl.where(reverse_segment, first_node, last_node)
    if has_backhaul:
        # The phase check is also independent of the geometric insertion
        # delta, so keep it ahead of all distance loads.
        target_last_positive = tl.load(
            last_positive_ptr + base + target_route,
            mask=valid_or,
            other=-1,
        )
        target_first_negative = tl.load(
            first_negative_ptr + base + target_route,
            mask=valid_or,
            other=n_customers,
        )
        middle_node = tl.load(
            permutation_ptr + base + source_pos + 1,
            mask=valid_or,
            other=0,
        )
        first_demand = tl.load(
            data_ptr + data_base + first_node * 7 + 2,
            mask=valid_or,
            other=0.0,
        )
        middle_demand = tl.load(
            data_ptr + data_base + middle_node * 7 + 2,
            mask=valid_or,
            other=0.0,
        )
        last_demand = tl.load(
            data_ptr + data_base + last_node * 7 + 2,
            mask=valid_or,
            other=0.0,
        )
        segment_positive = (
            (first_demand > 1.0e-6)
            | (middle_demand > 1.0e-6)
            | ((segment_length == 3) & (last_demand > 1.0e-6))
        )
        segment_negative = (
            (first_demand < -1.0e-6)
            | (middle_demand < -1.0e-6)
            | ((segment_length == 3) & (last_demand < -1.0e-6))
        )
        target_negative_before = target_cut > target_first_negative
        target_positive_after = target_cut <= target_last_positive
        reversed_mixed = reverse_segment & segment_positive & segment_negative
        valid_or &= ~(
            reversed_mixed
            | (target_negative_before & segment_positive)
            | (segment_negative & target_positive_after)
        )
    source_has_out = source_pos + segment_length <= source_end
    target_has_out = target_cut <= target_end
    if not is_open:
        source_has_out = source_has_out | True
        target_has_out = target_has_out | True
    or_source_delta = -_lookup_or_euclidean_distance(
        data_ptr, distance_matrix_ptr, data_base, distance_base,
        source_previous, first_node, valid_or, n_customers + 1,
        use_fp64, use_distance_matrix,
    )
    or_source_delta += tl.where(
        source_has_out,
        _lookup_or_euclidean_distance(
            data_ptr, distance_matrix_ptr, data_base, distance_base,
            source_previous, source_next, valid_or, n_customers + 1,
            use_fp64, use_distance_matrix,
        )
        - _lookup_or_euclidean_distance(
            data_ptr, distance_matrix_ptr, data_base, distance_base,
            last_node, source_next, valid_or, n_customers + 1,
            use_fp64, use_distance_matrix,
        ),
        0.0,
    )
    or_target_delta = _lookup_or_euclidean_distance(
        data_ptr, distance_matrix_ptr, data_base, distance_base,
        target_previous, insert_first, valid_or, n_customers + 1,
        use_fp64, use_distance_matrix,
    )
    or_target_delta += tl.where(
        target_has_out,
        _lookup_or_euclidean_distance(
            data_ptr, distance_matrix_ptr, data_base, distance_base,
            insert_last, target_next, valid_or, n_customers + 1,
            use_fp64, use_distance_matrix,
        )
        - _lookup_or_euclidean_distance(
            data_ptr, distance_matrix_ptr, data_base, distance_base,
            target_previous, target_next, valid_or, n_customers + 1,
            use_fp64, use_distance_matrix,
        ),
        0.0,
    )
    or_delta = or_source_delta + or_target_delta
    if has_length_limit:
        middle_node = tl.load(
            permutation_ptr + base + source_pos + 1,
            mask=valid_or,
            other=0,
        )
        segment_internal = _lookup_or_euclidean_distance(
            data_ptr, distance_matrix_ptr, data_base, distance_base,
            first_node, middle_node, valid_or, n_customers + 1,
            use_fp64, use_distance_matrix,
        )
        segment_internal += tl.where(
            segment_length == 3,
            _lookup_or_euclidean_distance(
                data_ptr, distance_matrix_ptr, data_base, distance_base,
                middle_node, last_node,
                valid_or & (segment_length == 3), n_customers + 1,
                use_fp64, use_distance_matrix,
            ),
            0.0,
        )
        or_source_length_delta = or_source_delta - segment_internal
        or_target_length_delta = or_target_delta + segment_internal
    if has_length_limit:
        distance_limit = tl.load(data_ptr + data_base + 6)
        source_current_cost = tl.load(
            route_cost_ptr + base + source_end,
            mask=valid_or,
            other=float("inf"),
        )
        target_current_cost = tl.load(
            route_cost_ptr + base + target_end,
            mask=valid_or,
            other=float("inf"),
        )
        if use_fp64:
            distance_limit = distance_limit.to(tl.float64)
        valid_or &= (
            (source_current_cost + or_source_length_delta
             <= distance_limit + 1.0e-6)
            & (target_current_cost + or_target_length_delta
               <= distance_limit + 1.0e-6)
        )

    # 2-OPT* metadata and boundary delta.
    first_is_customer = first_token < n_customers
    second_is_customer = second_token < n_customers
    first_route = tl.where(
        first_is_customer,
        tl.load(
            route_id_ptr + base + first_token,
            mask=valid & ~is_or_opt & first_is_customer,
            other=-1,
        ),
        first_token - n_customers,
    )
    second_route = tl.where(
        second_is_customer,
        tl.load(
            route_id_ptr + base + second_token,
            mask=valid & ~is_or_opt & second_is_customer,
            other=-1,
        ),
        second_token - n_customers,
    )
    first_end = tl.load(
        route_end_by_id_ptr + base + first_route,
        mask=valid & ~is_or_opt & (first_route >= 0)
        & (first_route < route_count),
        other=0,
    )
    second_end = tl.load(
        route_end_by_id_ptr + base + second_route,
        mask=valid & ~is_or_opt & (second_route >= 0)
        & (second_route < route_count),
        other=0,
    )
    first_begin = tl.load(
        route_begin_ptr + base + first_end,
        mask=valid & ~is_or_opt,
        other=0,
    )
    second_begin = tl.load(
        route_begin_ptr + base + second_end,
        mask=valid & ~is_or_opt,
        other=0,
    )
    first_cut = tl.where(
        first_is_customer, first_token, first_end + 1
    )
    second_cut = tl.where(
        second_is_customer, second_token, second_end + 1
    )
    valid_star = (
        ~is_or_opt
        & (first_route >= 0)
        & (second_route >= 0)
        & (first_route < second_route)
        & (second_route < route_count)
        & ~((first_cut == first_begin) & (second_cut == second_begin))
        & ~((first_cut == first_end + 1) & (second_cut == second_end + 1))
    )
    first_previous = tl.load(
        permutation_ptr + base + first_cut - 1,
        mask=valid_star & (first_cut > first_begin),
        other=0,
    )
    first_next = tl.load(
        permutation_ptr + base + first_cut,
        mask=valid_star & (first_cut <= first_end),
        other=0,
    )
    second_previous = tl.load(
        permutation_ptr + base + second_cut - 1,
        mask=valid_star & (second_cut > second_begin),
        other=0,
    )
    second_next = tl.load(
        permutation_ptr + base + second_cut,
        mask=valid_star & (second_cut <= second_end),
        other=0,
    )
    first_suffix_nonempty = first_cut <= first_end
    second_suffix_nonempty = second_cut <= second_end
    first_has_out = first_suffix_nonempty
    second_has_out = second_suffix_nonempty
    if not is_open:
        first_has_out = first_has_out | True
        second_has_out = second_has_out | True
    first_new_bridge = tl.where(
        second_has_out,
        _lookup_or_euclidean_distance(
            data_ptr, distance_matrix_ptr, data_base, distance_base,
            first_previous, second_next, valid_star, n_customers + 1,
            use_fp64, use_distance_matrix,
        ),
        0.0,
    )
    second_new_bridge = tl.where(
        first_has_out,
        _lookup_or_euclidean_distance(
            data_ptr, distance_matrix_ptr, data_base, distance_base,
            second_previous, first_next, valid_star, n_customers + 1,
            use_fp64, use_distance_matrix,
        ),
        0.0,
    )
    star_delta = first_new_bridge + second_new_bridge
    star_delta -= tl.where(
        first_has_out,
        _lookup_or_euclidean_distance(
            data_ptr, distance_matrix_ptr, data_base, distance_base,
            first_previous, first_next, valid_star, n_customers + 1,
            use_fp64, use_distance_matrix,
        ),
        0.0,
    )
    star_delta -= tl.where(
        second_has_out,
        _lookup_or_euclidean_distance(
            data_ptr, distance_matrix_ptr, data_base, distance_base,
            second_previous, second_next, valid_star, n_customers + 1,
            use_fp64, use_distance_matrix,
        ),
        0.0,
    )
    first_prefix_linehaul = (
        tl.load(
            linehaul_prefix_ptr + prefix_base + first_cut,
            mask=valid_star,
            other=0.0,
        )
        - tl.load(
            linehaul_prefix_ptr + prefix_base + first_begin,
            mask=valid_star,
            other=0.0,
        )
    )
    second_prefix_linehaul = (
        tl.load(
            linehaul_prefix_ptr + prefix_base + second_cut,
            mask=valid_star,
            other=0.0,
        )
        - tl.load(
            linehaul_prefix_ptr + prefix_base + second_begin,
            mask=valid_star,
            other=0.0,
        )
    )
    first_linehaul = tl.load(
        route_linehaul_ptr + base + first_route,
        mask=valid_star,
        other=float("inf"),
    )
    second_linehaul = tl.load(
        route_linehaul_ptr + base + second_route,
        mask=valid_star,
        other=float("inf"),
    )
    first_new_linehaul = (
        first_prefix_linehaul
        + second_linehaul - second_prefix_linehaul
    )
    second_new_linehaul = (
        second_prefix_linehaul
        + first_linehaul - first_prefix_linehaul
    )
    valid_star &= (
        (first_new_linehaul <= 1.0 + 1.0e-6)
        & (second_new_linehaul <= 1.0 + 1.0e-6)
    )
    if has_backhaul:
        first_prefix_backhaul = (
            tl.load(
                backhaul_prefix_ptr + prefix_base + first_cut,
                mask=valid_star,
                other=0.0,
            )
            - tl.load(
                backhaul_prefix_ptr + prefix_base + first_begin,
                mask=valid_star,
                other=0.0,
            )
        )
        second_prefix_backhaul = (
            tl.load(
                backhaul_prefix_ptr + prefix_base + second_cut,
                mask=valid_star,
                other=0.0,
            )
            - tl.load(
                backhaul_prefix_ptr + prefix_base + second_begin,
                mask=valid_star,
                other=0.0,
            )
        )
        first_backhaul = tl.load(
            route_backhaul_ptr + base + first_route,
            mask=valid_star,
            other=float("inf"),
        )
        second_backhaul = tl.load(
            route_backhaul_ptr + base + second_route,
            mask=valid_star,
            other=float("inf"),
        )
        first_new_backhaul = (
            first_prefix_backhaul
            + second_backhaul - second_prefix_backhaul
        )
        second_new_backhaul = (
            second_prefix_backhaul
            + first_backhaul - first_prefix_backhaul
        )
        valid_star &= (
            (first_new_backhaul <= 1.0 + 1.0e-6)
            & (second_new_backhaul <= 1.0 + 1.0e-6)
        )
        first_last_positive = tl.load(
            last_positive_ptr + base + first_route,
            mask=valid_star,
            other=-1,
        )
        first_first_negative = tl.load(
            first_negative_ptr + base + first_route,
            mask=valid_star,
            other=n_customers,
        )
        second_last_positive = tl.load(
            last_positive_ptr + base + second_route,
            mask=valid_star,
            other=-1,
        )
        second_first_negative = tl.load(
            first_negative_ptr + base + second_route,
            mask=valid_star,
            other=n_customers,
        )
        first_prefix_negative = first_cut > first_first_negative
        second_prefix_negative = second_cut > second_first_negative
        first_suffix_positive = first_cut <= first_last_positive
        second_suffix_positive = second_cut <= second_last_positive
        valid_star &= ~(
            (
                first_prefix_negative
                & second_suffix_positive
            )
            | (
                second_prefix_negative
                & first_suffix_positive
            )
        )
    if has_length_limit:
        first_prefix_cost = (
            tl.load(
                edge_prefix_ptr + prefix_base + first_cut,
                mask=valid_star,
                other=0.0,
            )
            - tl.load(
                edge_prefix_ptr + prefix_base + first_begin,
                mask=valid_star,
                other=0.0,
            )
        )
        second_prefix_cost = (
            tl.load(
                edge_prefix_ptr + prefix_base + second_cut,
                mask=valid_star,
                other=0.0,
            )
            - tl.load(
                edge_prefix_ptr + prefix_base + second_begin,
                mask=valid_star,
                other=0.0,
            )
        )
        first_suffix_internal = tl.where(
            first_suffix_nonempty,
            tl.load(
                edge_prefix_ptr + prefix_base + first_end + 1,
                mask=valid_star & first_suffix_nonempty,
                other=0.0,
            )
            - tl.load(
                edge_prefix_ptr + prefix_base + first_cut + 1,
                mask=valid_star & first_suffix_nonempty,
                other=0.0,
            ),
            0.0,
        )
        second_suffix_internal = tl.where(
            second_suffix_nonempty,
            tl.load(
                edge_prefix_ptr + prefix_base + second_end + 1,
                mask=valid_star & second_suffix_nonempty,
                other=0.0,
            )
            - tl.load(
                edge_prefix_ptr + prefix_base + second_cut + 1,
                mask=valid_star & second_suffix_nonempty,
                other=0.0,
            ),
            0.0,
        )
        first_last = tl.load(
            permutation_ptr + base + first_end,
            mask=valid_star & first_suffix_nonempty,
            other=0,
        )
        second_last = tl.load(
            permutation_ptr + base + second_end,
            mask=valid_star & second_suffix_nonempty,
            other=0,
        )
        depot = tl.zeros(first_last.shape, dtype=tl.int32)
        if not is_open:
            first_suffix_internal += tl.where(
                first_suffix_nonempty,
                _lookup_or_euclidean_distance(
                    data_ptr, distance_matrix_ptr, data_base, distance_base,
                    first_last, depot,
                    valid_star & first_suffix_nonempty, n_customers + 1,
                    use_fp64, use_distance_matrix,
                ),
                0.0,
            )
            second_suffix_internal += tl.where(
                second_suffix_nonempty,
                _lookup_or_euclidean_distance(
                    data_ptr, distance_matrix_ptr, data_base, distance_base,
                    second_last, depot,
                    valid_star & second_suffix_nonempty, n_customers + 1,
                    use_fp64, use_distance_matrix,
                ),
                0.0,
            )
        first_new_cost = (
            first_prefix_cost + first_new_bridge
            + second_suffix_internal
        )
        second_new_cost = (
            second_prefix_cost + second_new_bridge
            + first_suffix_internal
        )
        valid_star &= (
            (first_new_cost <= distance_limit + 1.0e-6)
            & (second_new_cost <= distance_limit + 1.0e-6)
        )
    delta = tl.where(is_or_opt, or_delta, star_delta)
    feasible = tl.where(is_or_opt, valid_or, valid_star)
    score = tl.where(valid & feasible & (delta < -1.0e-7), delta, float("inf"))
    selected_delta = tl.min(score, axis=0)
    if cpp_tie_break:
        route_slots = gap_count - n_customers
        source_local = source_pos - source_begin
        target_local = target_cut - target_begin
        or_rank = (
            (
                (
                    (
                        source_route * 2 + (segment_length - 2)
                    ) * n_customers + source_local
                ) * route_slots + target_route
            ) * (n_customers + 1) + target_local
        ) * 2 + reverse_segment.to(tl.int32)
        first_local = first_cut - first_begin
        second_local = second_cut - second_begin
        or_rank_space = (
            route_slots * 2 * n_customers * route_slots
            * (n_customers + 1) * 2
        )
        star_rank = or_rank_space + (
            (
                (
                    first_route * route_slots + second_route
                ) * (n_customers + 1) + first_local
            ) * (n_customers + 1) + second_local
        )
        candidate_rank = tl.where(is_or_opt, or_rank, star_rank)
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
    if candidate_mode == 0 and not use_candidate_queue:
        selected_candidate = tile_id * tile_size + selected_lane
    else:
        selected_candidate = tl.sum(
            tl.where(lanes == selected_lane, encoded, 0), axis=0
        )
    tl.store(tile_candidate_ptr + output_offset, selected_candidate)



@triton.jit
def _segment_reduce_kernel(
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
    best_source_route_ptr,
    best_target_route_ptr,
    best_length_ptr,
    best_reverse_ptr,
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
    or_count = n_customers * 2 * gap_count * 2
    is_or_opt = encoded < or_count
    or_value = encoded
    reverse_segment = (or_value % 2) != 0
    or_value //= 2
    target_token = or_value % gap_count
    or_value //= gap_count
    segment_length = 2 + (or_value % 2)
    source_pos = or_value // 2
    star_value = encoded - or_count
    first_token = star_value // gap_count
    second_token = star_value % gap_count
    first_token = tl.where(is_or_opt, source_pos, first_token)
    second_token = tl.where(is_or_opt, target_token, second_token)
    base = batch_id * n_customers
    route_count = tl.load(route_count_ptr + batch_id)

    first_is_customer = first_token < n_customers
    second_is_customer = second_token < n_customers
    first_route = tl.where(
        first_is_customer,
        tl.load(
            route_id_ptr + base + first_token,
            mask=first_is_customer,
            other=-1,
        ),
        first_token - n_customers,
    )
    second_route = tl.where(
        second_is_customer,
        tl.load(
            route_id_ptr + base + second_token,
            mask=second_is_customer,
            other=-1,
        ),
        second_token - n_customers,
    )
    first_end = tl.load(
        route_end_by_id_ptr + base + first_route,
        mask=(first_route >= 0) & (first_route < route_count),
        other=0,
    )
    second_end = tl.load(
        route_end_by_id_ptr + base + second_route,
        mask=(second_route >= 0) & (second_route < route_count),
        other=0,
    )
    first_position = tl.where(
        is_or_opt | first_is_customer,
        first_token,
        first_end + 1,
    )
    second_position = tl.where(
        second_is_customer, second_token, second_end + 1
    )
    has_move = selected_delta < -1.0e-7
    tl.store(best_delta_ptr + batch_id, tl.where(has_move, selected_delta, 0.0))
    tl.store(
        best_kind_ptr + batch_id,
        tl.where(has_move, tl.where(is_or_opt, 3, 4), 0),
    )
    tl.store(
        best_source_ptr + batch_id,
        tl.where(has_move, first_position, -1),
    )
    tl.store(
        best_target_ptr + batch_id,
        tl.where(has_move, second_position, -1),
    )
    tl.store(
        best_source_route_ptr + batch_id,
        tl.where(has_move, first_route, -1),
    )
    tl.store(
        best_target_route_ptr + batch_id,
        tl.where(has_move, second_route, -1),
    )
    tl.store(
        best_length_ptr + batch_id,
        tl.where(has_move & is_or_opt, segment_length, 0),
    )
    tl.store(
        best_reverse_ptr + batch_id,
        tl.where(has_move & is_or_opt & reverse_segment, 1, 0),
    )

@triton.jit
def _apply_full_neighborhood_kernel(
    input_permutation_ptr,
    input_route_id_ptr,
    route_begin_ptr,
    route_end_by_id_ptr,
    output_permutation_ptr,
    output_route_id_ptr,
    best_kind_ptr,
    best_source_ptr,
    best_target_ptr,
    best_source_route_ptr,
    best_target_route_ptr,
    best_length_ptr,
    best_reverse_ptr,
    n_customers: tl.constexpr,
    block_n: tl.constexpr,
):
    batch_id = tl.program_id(0)
    positions = tl.arange(0, block_n)
    valid = positions < n_customers
    base = batch_id * n_customers
    kind = tl.load(best_kind_ptr + batch_id)
    source = tl.load(best_source_ptr + batch_id)
    target = tl.load(best_target_ptr + batch_id)
    source_route = tl.load(best_source_route_ptr + batch_id)
    target_route = tl.load(best_target_route_ptr + batch_id)
    segment_length = tl.load(best_length_ptr + batch_id)
    reverse_segment = tl.load(best_reverse_ptr + batch_id) != 0
    is_relocate = kind == 1
    is_swap = kind == 2
    is_or_opt = kind == 3
    is_star = kind == 4

    mapped = positions
    output_route = tl.load(
        input_route_id_ptr + base + positions,
        mask=valid,
        other=0,
    )
    # RELOCATE-1.
    insertion = target - tl.where(source < target, 1, 0)
    mapped = tl.where(
        is_relocate & (insertion > source)
        & (positions >= source) & (positions < insertion),
        positions + 1,
        mapped,
    )
    mapped = tl.where(
        is_relocate & (insertion > source) & (positions == insertion),
        source,
        mapped,
    )
    mapped = tl.where(
        is_relocate & (insertion < source)
        & (positions > insertion) & (positions <= source),
        positions - 1,
        mapped,
    )
    mapped = tl.where(
        is_relocate & (insertion < source) & (positions == insertion),
        source,
        mapped,
    )
    output_route = tl.where(
        is_relocate & (mapped == source), target_route, output_route
    )
    # SWAP-1-1.
    mapped = tl.where(is_swap & (positions == source), target, mapped)
    mapped = tl.where(is_swap & (positions == target), source, mapped)

    # OR-OPT-2/3.
    or_insertion = target - tl.where(
        source < target, segment_length, 0
    )
    or_mapped = positions
    moving_later = or_insertion > source
    or_mapped = tl.where(
        moving_later
        & (positions >= source) & (positions < or_insertion),
        positions + segment_length,
        or_mapped,
    )
    in_later_insert = (
        moving_later
        & (positions >= or_insertion)
        & (positions < or_insertion + segment_length)
    )
    later_offset = positions - or_insertion
    later_offset = tl.where(
        reverse_segment,
        segment_length - 1 - later_offset,
        later_offset,
    )
    or_mapped = tl.where(
        in_later_insert, source + later_offset, or_mapped
    )
    moving_earlier = or_insertion < source
    in_earlier_insert = (
        moving_earlier
        & (positions >= or_insertion)
        & (positions < or_insertion + segment_length)
    )
    earlier_offset = positions - or_insertion
    earlier_offset = tl.where(
        reverse_segment,
        segment_length - 1 - earlier_offset,
        earlier_offset,
    )
    or_mapped = tl.where(
        in_earlier_insert, source + earlier_offset, or_mapped
    )
    or_mapped = tl.where(
        moving_earlier
        & (positions >= or_insertion + segment_length)
        & (positions < source + segment_length),
        positions - segment_length,
        or_mapped,
    )
    same_insertion = or_insertion == source
    in_same_insert = (
        same_insertion
        & (positions >= source)
        & (positions < source + segment_length)
    )
    same_offset = positions - source
    same_offset = tl.where(
        reverse_segment,
        segment_length - 1 - same_offset,
        same_offset,
    )
    or_mapped = tl.where(
        in_same_insert, source + same_offset, or_mapped
    )
    mapped = tl.where(is_or_opt, or_mapped, mapped)
    output_route = tl.where(
        is_or_opt
        & (or_mapped >= source)
        & (or_mapped < source + segment_length),
        target_route,
        output_route,
    )

    # 2-OPT*: A_prefix+B_suffix, middle routes, B_prefix+A_suffix.
    first_end = tl.load(
        route_end_by_id_ptr + base + source_route,
        mask=is_star,
        other=0,
    )
    second_end = tl.load(
        route_end_by_id_ptr + base + target_route,
        mask=is_star,
        other=0,
    )
    first_begin = tl.load(
        route_begin_ptr + base + first_end,
        mask=is_star,
        other=0,
    )
    second_begin = tl.load(
        route_begin_ptr + base + second_end,
        mask=is_star,
        other=0,
    )
    first_prefix = source - first_begin
    first_suffix = first_end + 1 - source
    second_prefix = target - second_begin
    second_suffix = second_end + 1 - target
    new_first_length = first_prefix + second_suffix
    middle_length = second_begin - first_end - 1
    relative = positions - first_begin
    in_first_block = (
        is_star & (positions >= first_begin) & (positions <= second_end)
    )
    in_new_first = relative < new_first_length
    first_from_original = relative < first_prefix
    star_mapped = tl.where(
        first_from_original,
        first_begin + relative,
        target + relative - first_prefix,
    )
    after_first = relative - new_first_length
    in_middle = after_first < middle_length
    star_mapped = tl.where(
        ~in_new_first & in_middle,
        first_end + 1 + after_first,
        star_mapped,
    )
    second_relative = after_first - middle_length
    second_from_original = second_relative < second_prefix
    second_mapped = tl.where(
        second_from_original,
        second_begin + second_relative,
        source + second_relative - second_prefix,
    )
    star_mapped = tl.where(
        ~in_new_first & ~in_middle, second_mapped, star_mapped
    )
    mapped = tl.where(in_first_block, star_mapped, mapped)
    middle_route = tl.load(
        input_route_id_ptr + base + star_mapped,
        mask=valid & in_first_block,
        other=0,
    )
    star_route = tl.where(
        in_new_first,
        source_route,
        tl.where(in_middle, middle_route, target_route),
    )
    output_route = tl.where(in_first_block, star_route, output_route)

    node = tl.load(
        input_permutation_ptr + base + mapped,
        mask=valid,
        other=0,
    )
    # For relocated/or-opt nodes route membership differs from mapped input.
    mapped_route = tl.load(
        input_route_id_ptr + base + mapped,
        mask=valid,
        other=0,
    )
    output_route = tl.where(
        (kind == 0), mapped_route, output_route
    )
    # Relocation shifts ordinary nodes; recover their mapped route labels.
    output_route = tl.where(
        is_relocate & (mapped != source), mapped_route, output_route
    )
    # OR-opt likewise shifts ordinary nodes outside the moved segment.
    output_route = tl.where(
        is_or_opt
        & ~((or_mapped >= source) & (or_mapped < source + segment_length)),
        mapped_route,
        output_route,
    )
    tl.store(output_permutation_ptr + base + positions, node, mask=valid)
    tl.store(output_route_id_ptr + base + positions, output_route, mask=valid)

def gpu_full_neighborhood_best(
    data: torch.Tensor,
    permutations: torch.Tensor,
    flags: Sequence[bool],
    state: GPUSplitResult | GPUTwoOptResult | GPUCrossResult,
    precision: str = "float32",
    tile_size: int = 64,
    max_route_slots: int | None = None,
    candidate_num_warps: int = 4,
    enable_relocate: bool = True,
    enable_swap: bool = True,
    enable_or_opt_2: bool = True,
    enable_or_opt_3: bool = True,
    enable_two_opt_star: bool = True,
    relocate_swap_tile_size: int | None = None,
    segment_tile_size: int | None = None,
    relocate_swap_num_warps: int | None = None,
    segment_num_warps: int | None = None,
    parallel_operator_families: bool = False,
    segment_profile_mode: int = 0,
    compact_capacity_candidates: bool = False,
    capacity_compact_tile_size: int = 512,
    capacity_compact_num_warps: int = 4,
    distance_matrix: torch.Tensor | None = None,
    return_candidate_tiles: bool = False,
) -> GPUCrossResult | dict:
    """Apply one best move from the complete extended unified move neighborhood."""
    if precision not in ("float32", "float64"):
        raise ValueError("precision must be 'float32' or 'float64'")
    if tile_size <= 0 or tile_size & (tile_size - 1):
        raise ValueError("tile_size must be a positive power of two")
    if candidate_num_warps not in (1, 2, 4, 8):
        raise ValueError("candidate_num_warps must be 1, 2, 4, or 8")
    relocate_swap_tile_size = tile_size if relocate_swap_tile_size is None else relocate_swap_tile_size
    segment_tile_size = tile_size if segment_tile_size is None else segment_tile_size
    relocate_swap_num_warps = (
        candidate_num_warps if relocate_swap_num_warps is None else relocate_swap_num_warps
    )
    segment_num_warps = (
        candidate_num_warps if segment_num_warps is None else segment_num_warps
    )
    for name, value in (
        ("relocate_swap_tile_size", relocate_swap_tile_size),
        ("segment_tile_size", segment_tile_size),
    ):
        if value <= 0 or value & (value - 1) or value > 1024:
            raise ValueError(f"{name} must be a power of two in [1, 1024]")
    for name, value in (
        ("relocate_swap_num_warps", relocate_swap_num_warps),
        ("segment_num_warps", segment_num_warps),
        ("capacity_compact_num_warps", capacity_compact_num_warps),
    ):
        if value not in (1, 2, 4, 8):
            raise ValueError(f"{name} must be 1, 2, 4, or 8")
    if (
        capacity_compact_tile_size <= 0
        or capacity_compact_tile_size & (capacity_compact_tile_size - 1)
        or capacity_compact_tile_size > 1024
    ):
        raise ValueError(
            "capacity_compact_tile_size must be a power of two in [1, 1024]"
        )
    data = data.contiguous()
    permutations = permutations.to(torch.int32).contiguous()
    batch, n_customers = permutations.shape
    expected_dtype = (
        torch.float64 if precision == "float64" else torch.float32
    )
    if state.costs.dtype != expected_dtype:
        raise TypeError("state precision does not match requested precision")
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
            raise TypeError("distance_matrix precision does not match state")
        if distance_matrix.device != data.device:
            raise ValueError("distance_matrix must be on the data device")
        distance_matrix = distance_matrix.contiguous()
    else:
        distance_matrix = torch.empty(
            1, dtype=expected_dtype, device=data.device
        )
    route_ids = state.route_starts.to(torch.int32).cumsum(
        dim=1, dtype=torch.int32
    ) - 1
    route_end_by_id = _route_end_by_id(route_ids, state.route_ends)
    if max_route_slots is None:
        max_route_slots = int(state.route_counts.max().item())
    if max_route_slots <= 0 or max_route_slots > n_customers:
        raise ValueError("max_route_slots must be in [1, N]")
    gap_count = n_customers + max_route_slots
    block_n = triton.next_power_of_2(n_customers)
    if bool(flags[3]):
        raise ValueError(
            "TW candidates use the compact prefix/suffix summary backend"
        )
    if segment_profile_mode not in (0, 1, 2, 3, 4):
        raise ValueError("segment_profile_mode must be 0, 1, 2, 3, or 4")
    pure_cvrp = not any(bool(flag) for flag in flags)
    if compact_capacity_candidates and not pure_cvrp:
        raise ValueError(
            "capacity candidate compaction is currently restricted to CVRP"
        )
    if compact_capacity_candidates and segment_profile_mode:
        raise ValueError(
            "capacity candidate compaction cannot be combined with profile modes"
        )
    cpp_tie_break = not bool(flags[3])
    (
        route_linehaul,
        route_backhaul,
        linehaul_prefix,
        backhaul_prefix,
        last_positive,
        first_negative,
    ) = _compact_load_metadata(
        data,
        permutations,
        route_ids,
        expected_dtype,
        True,
        bool(flags[1]),
        max_route_slots,
        True,
    )
    if bool(flags[2]):
        edge_prefix = _compact_edge_prefix(
            data,
            permutations,
            state.route_begins,
            expected_dtype,
        )
    else:
        edge_prefix = torch.empty(
            1, dtype=expected_dtype, device=data.device
        )

    # relocate/swap candidates: RELOCATE-1 and SWAP-1-1.
    relocate_swap_total = n_customers * gap_count + n_customers * n_customers
    relocate_swap_tiles = triton.cdiv(relocate_swap_total, relocate_swap_tile_size)
    relocate_swap_block_tiles = triton.next_power_of_2(relocate_swap_tiles)
    relocate_swap_tile_deltas = torch.empty(
        (batch, relocate_swap_tiles), dtype=expected_dtype, device=data.device
    )
    relocate_swap_tile_candidates = torch.empty(
        (batch, relocate_swap_tiles), dtype=torch.int32, device=data.device
    )
    relocate_swap_tile_ranks = torch.empty(
        (batch, relocate_swap_tiles), dtype=torch.int32, device=data.device
    )
    relocate_swap_delta = torch.empty(
        batch, dtype=expected_dtype, device=data.device
    )
    relocate_swap_kind = torch.empty(batch, dtype=torch.int32, device=data.device)
    relocate_swap_source = torch.empty(batch, dtype=torch.int32, device=data.device)
    relocate_swap_target = torch.empty(batch, dtype=torch.int32, device=data.device)
    relocate_swap_target_route = torch.empty(
        batch, dtype=torch.int32, device=data.device
    )
    current_stream = torch.cuda.current_stream(data.device)
    family_stream = (
        _operator_family_stream(data.device)
        if parallel_operator_families else None
    )
    if family_stream is not None:
        family_stream.wait_stream(current_stream)
    family_context = (
        torch.cuda.stream(family_stream)
        if family_stream is not None else nullcontext()
    )
    with family_context:
        _cvrp_relocate_swap_tile_kernel[(batch, relocate_swap_tiles)](
            data,
            distance_matrix,
            permutations,
            route_ids,
            state.route_begins,
            state.route_ends,
            route_end_by_id,
            route_linehaul,
            route_backhaul,
            last_positive,
            first_negative,
            state.route_costs_at_end,
            state.route_counts,
            relocate_swap_tile_deltas,
            relocate_swap_tile_candidates,
            relocate_swap_tile_ranks,
            n_customers=n_customers,
            data_batch_size=data.shape[0],
            shared_static_data=data.shape[0] != batch,
            gap_count=gap_count,
            tile_size=relocate_swap_tile_size,
            n_tiles=relocate_swap_tiles,
            is_open=bool(flags[0]),
            has_backhaul=bool(flags[1]),
            has_length_limit=bool(flags[2]),
            use_fp64=precision == "float64",
            cpp_tie_break=cpp_tie_break,
            enable_relocate=enable_relocate,
            enable_swap=enable_swap,
            use_distance_matrix=use_distance_matrix,
            num_warps=relocate_swap_num_warps,
        )
        _relocate_swap_reduce_kernel[(batch,)](
            relocate_swap_tile_deltas,
            relocate_swap_tile_candidates,
            relocate_swap_tile_ranks,
            route_ids,
            route_end_by_id,
            state.route_counts,
            relocate_swap_delta,
            relocate_swap_kind,
            relocate_swap_source,
            relocate_swap_target,
            relocate_swap_target_route,
            n_customers=n_customers,
            gap_count=gap_count,
            n_tiles=relocate_swap_tiles,
            block_tiles=relocate_swap_block_tiles,
            cpp_tie_break=cpp_tie_break,
            num_warps=min(8, max(1, relocate_swap_block_tiles // 32)),
        )

    # Extended candidates: OR-OPT-2/3 and 2-OPT*.
    if segment_profile_mode in (1, 2):
        extra_total = n_customers * gap_count * 2
    elif segment_profile_mode == 3:
        extra_total = gap_count * gap_count
    elif segment_profile_mode == 4:
        extra_total = 1
    else:
        extra_total = n_customers * 2 * gap_count * 2 + gap_count * gap_count
    candidate_queue = torch.empty(1, dtype=torch.int32, device=data.device)
    candidate_counts = torch.empty(1, dtype=torch.int32, device=data.device)
    candidate_queue_stride = 1
    use_candidate_queue = bool(compact_capacity_candidates)
    if use_candidate_queue:
        dense_extra_total = extra_total
        dense_extra_tiles = triton.cdiv(
            dense_extra_total, capacity_compact_tile_size
        )
        # One cheap dense pass compacts valid canonical candidate ranks into
        # a per-solution queue. Tile-level atomics make queue order arbitrary,
        # but the stored ranks retain exact reduction and tie-breaking.
        candidate_counts = torch.zeros(
            batch, dtype=torch.int32, device=data.device
        )
        candidate_queue_stride = dense_extra_total
        candidate_queue_dtype = (
            torch.uint16 if dense_extra_total <= 65535 else torch.int32
        )
        candidate_queue = torch.empty(
            (batch, candidate_queue_stride),
            dtype=candidate_queue_dtype,
            device=data.device,
        )
        compact_dummy = torch.empty(1, dtype=torch.int32, device=data.device)
        _cvrp_segment_capacity_compact_kernel[(batch, dense_extra_tiles)](
            route_ids,
            state.route_begins,
            route_end_by_id,
            route_linehaul,
            linehaul_prefix,
            state.route_counts,
            compact_dummy,
            compact_dummy,
            candidate_queue,
            candidate_counts,
            n_customers=n_customers,
            gap_count=gap_count,
            tile_size=capacity_compact_tile_size,
            n_tiles=dense_extra_tiles,
            queue_stride=candidate_queue_stride,
            enable_or_opt_2=enable_or_opt_2,
            enable_or_opt_3=enable_or_opt_3,
            enable_two_opt_star=enable_two_opt_star,
            scatter=True,
            atomic_scatter=True,
            num_warps=capacity_compact_num_warps,
        )
        extra_total = max(1, int(candidate_counts.max().item()))
    extra_tiles = triton.cdiv(extra_total, segment_tile_size)
    extra_block_tiles = triton.next_power_of_2(extra_tiles)
    extra_tile_deltas = torch.empty(
        (batch, extra_tiles), dtype=expected_dtype, device=data.device
    )
    extra_tile_candidates = torch.empty(
        (batch, extra_tiles), dtype=torch.int32, device=data.device
    )
    extra_tile_ranks = torch.empty(
        (batch, extra_tiles), dtype=torch.int32, device=data.device
    )
    extra_delta = torch.empty(
        batch, dtype=expected_dtype, device=data.device
    )
    extra_kind = torch.empty(batch, dtype=torch.int32, device=data.device)
    extra_source = torch.empty(batch, dtype=torch.int32, device=data.device)
    extra_target = torch.empty(batch, dtype=torch.int32, device=data.device)
    extra_source_route = torch.empty(
        batch, dtype=torch.int32, device=data.device
    )
    extra_target_route = torch.empty(
        batch, dtype=torch.int32, device=data.device
    )
    extra_length = torch.empty(batch, dtype=torch.int32, device=data.device)
    extra_reverse = torch.empty(batch, dtype=torch.int32, device=data.device)
    max_grid_y = 65535
    for tile_base in range(0, extra_tiles, max_grid_y):
        launch_tiles = min(max_grid_y, extra_tiles - tile_base)
        _cvrp_segment_tile_kernel[(batch, launch_tiles)](
            data,
            distance_matrix,
            permutations,
            route_ids,
            state.route_begins,
            route_end_by_id,
            route_linehaul,
            route_backhaul,
            linehaul_prefix,
            backhaul_prefix,
            last_positive,
            first_negative,
            state.route_costs_at_end,
            edge_prefix,
            state.route_counts,
            extra_tile_deltas,
            extra_tile_candidates,
            extra_tile_ranks,
            candidate_queue,
            candidate_counts,
            n_customers=n_customers,
            data_batch_size=data.shape[0],
            shared_static_data=data.shape[0] != batch,
            gap_count=gap_count,
            tile_size=segment_tile_size,
            n_tiles=extra_tiles,
            tile_base=tile_base,
            is_open=bool(flags[0]),
            has_backhaul=bool(flags[1]),
            has_length_limit=bool(flags[2]),
            use_fp64=precision == "float64",
            cpp_tie_break=cpp_tie_break,
            enable_or_opt_2=enable_or_opt_2,
            enable_or_opt_3=enable_or_opt_3,
            enable_two_opt_star=enable_two_opt_star,
            candidate_mode=segment_profile_mode,
            use_candidate_queue=use_candidate_queue,
            queue_stride=candidate_queue_stride,
            use_distance_matrix=use_distance_matrix,
            num_warps=segment_num_warps,
        )

    reduce_tile_deltas = extra_tile_deltas
    reduce_tile_candidates = extra_tile_candidates
    reduce_tile_ranks = extra_tile_ranks
    reduce_tiles = extra_tiles
    reduce_block_tiles = extra_block_tiles
    if extra_block_tiles > 65536:
        # Triton cannot form one reduction block with more than 65,536
        # elements.  Select the globally winning tile with torch operations,
        # then reuse the production one-tile decoder below.  Candidate ranks
        # retain the C++ tie-breaking semantics used by the Triton reducer.
        minimum_delta = extra_tile_deltas.min(dim=1).values
        if cpp_tie_break:
            maximum_rank = torch.iinfo(torch.int32).max
            eligible_ranks = torch.where(
                extra_tile_deltas <= minimum_delta[:, None] + 1.0e-7,
                extra_tile_ranks,
                maximum_rank,
            )
            selected_tile = eligible_ranks.argmin(dim=1)
        else:
            selected_tile = extra_tile_deltas.argmin(dim=1)
        gather_index = selected_tile[:, None]
        reduce_tile_deltas = torch.gather(
            extra_tile_deltas, 1, gather_index
        )
        reduce_tile_candidates = torch.gather(
            extra_tile_candidates, 1, gather_index
        )
        reduce_tile_ranks = torch.gather(
            extra_tile_ranks, 1, gather_index
        )
        reduce_tiles = 1
        reduce_block_tiles = 1

    _segment_reduce_kernel[(batch,)](
        reduce_tile_deltas,
        reduce_tile_candidates,
        reduce_tile_ranks,
        route_ids,
        route_end_by_id,
        state.route_counts,
        extra_delta,
        extra_kind,
        extra_source,
        extra_target,
        extra_source_route,
        extra_target_route,
        extra_length,
        extra_reverse,
        n_customers=n_customers,
        gap_count=gap_count,
        n_tiles=reduce_tiles,
        block_tiles=reduce_block_tiles,
        cpp_tie_break=cpp_tie_break,
        num_warps=min(8, max(1, extra_block_tiles // 32)),
    )

    if family_stream is not None:
        current_stream.wait_stream(family_stream)

    safe_relocate_swap_source = relocate_swap_source.clamp(min=0)
    relocate_swap_source_route = torch.gather(
        route_ids, 1, safe_relocate_swap_source[:, None].to(torch.int64)
    ).squeeze(1)
    relocate_swap_source_route = torch.where(
        relocate_swap_kind != 0, relocate_swap_source_route, -1
    )
    # C++ scan priority is relocate, or-opt, 2-opt*, swap. Exact equal deltas
    # are rare, but this preserves that order across the two reductions.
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
    best_source = torch.where(
        choose_extra, extra_source, relocate_swap_source
    )
    best_target = torch.where(
        choose_extra, extra_target, relocate_swap_target
    )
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

    if return_candidate_tiles:
        # Experimental route-disjoint batching reuses exactly these scorers.
        # The default production path below is unchanged.
        return dict(
            deltas=(relocate_swap_tile_deltas, extra_tile_deltas),
            candidates=(relocate_swap_tile_candidates, extra_tile_candidates),
            ranks=(relocate_swap_tile_ranks, extra_tile_ranks),
            route_ids=route_ids, route_end_by_id=route_end_by_id,
            gap_count=gap_count,
            best=torch.stack((best_kind, best_source, best_target,
                              best_source_route, best_target_route,
                              best_length, best_reverse), dim=1),
            best_delta=best_delta,
        )

    output_permutations = torch.empty_like(permutations)
    output_route_ids = torch.empty_like(route_ids)
    _apply_full_neighborhood_kernel[(batch,)](
        permutations,
        route_ids,
        state.route_begins,
        route_end_by_id,
        output_permutations,
        output_route_ids,
        best_kind,
        best_source,
        best_target,
        best_source_route,
        best_target_route,
        best_length,
        best_reverse,
        n_customers=n_customers,
        block_n=block_n,
        num_warps=1 if block_n <= 32 else 2,
    )
    (
        output_route_ids,
        route_starts,
        route_counts,
        route_begins,
        route_ends,
        _,
    ) = _normalized_route_metadata(output_route_ids)
    if not bool(flags[2]):
        route_costs_at_end = state.route_costs_at_end
    else:
        route_costs_at_end = _compact_route_costs(
            data,
            output_permutations,
            route_begins,
            route_ends,
            expected_dtype,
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
        route_costs_at_end=route_costs_at_end,
        route_ids=output_route_ids,
        improved=best_kind != 0,
        move_kinds=best_kind,
        move_lengths=best_length,
    )
