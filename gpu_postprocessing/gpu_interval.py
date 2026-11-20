"""Exact interval-summary caches and Triton scoring kernels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import triton
import triton.language as tl

from .gpu_utils import _lookup_or_euclidean_distance

_SUMMARY_CONFIGS = [
    triton.Config({"BLOCK_N": 64}, num_warps=1, num_stages=1),
    triton.Config({"BLOCK_N": 64}, num_warps=2, num_stages=1),
    triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=1),
    triton.Config({"BLOCK_N": 128}, num_warps=4, num_stages=1),
]

@dataclass(frozen=True)
class GPUVRPTWRouteSummaryCache:
    """Exact O(BN) route-prefix/suffix summaries for TW combinations."""

    prefix_floor: torch.Tensor
    prefix_latest: torch.Tensor
    prefix_feasible: torch.Tensor
    suffix_floor: torch.Tensor
    suffix_latest: torch.Tensor
    suffix_feasible: torch.Tensor
    edge_prefix: torch.Tensor
    service_prefix: torch.Tensor
    linehaul_prefix: torch.Tensor
    backhaul_prefix: torch.Tensor
    positive_prefix: torch.Tensor
    negative_prefix: torch.Tensor

    @property
    def bytes(self) -> int:
        return sum(
            tensor.numel() * tensor.element_size()
            for tensor in (
                self.prefix_floor,
                self.prefix_latest,
                self.prefix_feasible,
                self.suffix_floor,
                self.suffix_latest,
                self.suffix_feasible,
                self.edge_prefix,
                self.service_prefix,
                self.linehaul_prefix,
                self.backhaul_prefix,
                self.positive_prefix,
                self.negative_prefix,
            )
        )

@triton.jit
def _distance(
    data_ptr, data_base, first, second, mask, use_fp64: tl.constexpr
):
    # Broadcasting both indices explicitly also covers depot literals.
    first = first + second * 0
    second = second + first * 0
    fx = tl.load(data_ptr + data_base + first * 7, mask=mask, other=0.0)
    fy = tl.load(data_ptr + data_base + first * 7 + 1, mask=mask, other=0.0)
    sx = tl.load(data_ptr + data_base + second * 7, mask=mask, other=0.0)
    sy = tl.load(data_ptr + data_base + second * 7 + 1, mask=mask, other=0.0)
    if use_fp64:
        fx = fx.to(tl.float64)
        fy = fy.to(tl.float64)
        sx = sx.to(tl.float64)
        sy = sy.to(tl.float64)
    return tl.sqrt((fx - sx) * (fx - sx) + (fy - sy) * (fy - sy))

@triton.jit
def _concatenate(left, right, data_ptr, data_base, use_fp64: tl.constexpr):
    (
        le,
        lf,
        lo,
        lp,
        ln,
        lfirst,
        llast,
        ld,
        ll,
        lb,
        ls,
        lfloor,
        llatest,
    ) = left
    (
        re,
        rf,
        ro,
        rp,
        rn,
        rfirst,
        rlast,
        rd,
        rl,
        rb,
        rs,
        rfloor,
        rlatest,
    ) = right
    both = ~le & ~re
    bridge = _distance(
        data_ptr, data_base, llast, rfirst, both, use_fp64
    )
    result = (
        le & re,
        lf & rf & (~both | (lfloor + bridge <= rlatest)),
        lo & ro & ~(ln & rp),
        lp | rp,
        ln | rn,
        tl.where(le, rfirst, lfirst),
        tl.where(re, llast, rlast),
        ld + rd + tl.where(both, bridge, 0.0),
        ll + rl,
        lb + rb,
        ls + rs + tl.where(both, bridge, 0.0),
        tl.where(
            le,
            rfloor,
            tl.where(
                re,
                lfloor,
                tl.maximum(lfloor + bridge + rs, rfloor),
            ),
        ),
        tl.where(
            le,
            rlatest,
            tl.where(
                re,
                llatest,
                tl.minimum(llatest, rlatest - bridge - ls),
            ),
        ),
    )
    return result

@triton.jit
def _concatenate_cached(
    left,
    right,
    data_ptr,
    data_base,
    use_fp64: tl.constexpr,
    distance_matrix_ptr,
    distance_base,
    n_nodes: tl.constexpr,
    use_distance_matrix: tl.constexpr,
):
    (
        le,
        lf,
        lo,
        lp,
        ln,
        lfirst,
        llast,
        ld,
        ll,
        lb,
        ls,
        lfloor,
        llatest,
    ) = left
    (
        re,
        rf,
        ro,
        rp,
        rn,
        rfirst,
        rlast,
        rd,
        rl,
        rb,
        rs,
        rfloor,
        rlatest,
    ) = right
    both = ~le & ~re
    bridge = _lookup_or_euclidean_distance(
        data_ptr, distance_matrix_ptr, data_base, distance_base,
        llast, rfirst, both, n_nodes, use_fp64, use_distance_matrix,
    )
    result = (
        le & re,
        lf & rf & (~both | (lfloor + bridge <= rlatest)),
        lo & ro & ~(ln & rp),
        lp | rp,
        ln | rn,
        tl.where(le, rfirst, lfirst),
        tl.where(re, llast, rlast),
        ld + rd + tl.where(both, bridge, 0.0),
        ll + rl,
        lb + rb,
        ls + rs + tl.where(both, bridge, 0.0),
        tl.where(
            le,
            rfloor,
            tl.where(
                re,
                lfloor,
                tl.maximum(lfloor + bridge + rs, rfloor),
            ),
        ),
        tl.where(
            le,
            rlatest,
            tl.where(
                re,
                llatest,
                tl.minimum(llatest, rlatest - bridge - ls),
            ),
        ),
    )
    return result

@triton.jit
def _node_summary(
    data_ptr,
    permutation_ptr,
    data_base,
    permutation_base,
    position,
    active,
    n_customers: tl.constexpr,
    has_backhaul: tl.constexpr,
    use_fp64: tl.constexpr,
):
    safe_position = tl.maximum(0, tl.minimum(position, n_customers - 1))
    node = tl.load(
        permutation_ptr + permutation_base + safe_position,
        mask=active,
        other=0,
    )
    demand = tl.load(
        data_ptr + data_base + node * 7 + 2, mask=active, other=0.0
    )
    ready = tl.load(
        data_ptr + data_base + node * 7 + 3, mask=active, other=0.0
    )
    due = tl.load(
        data_ptr + data_base + node * 7 + 4, mask=active, other=0.0
    )
    service = tl.load(
        data_ptr + data_base + node * 7 + 5, mask=active, other=0.0
    )
    if use_fp64:
        demand = demand.to(tl.float64)
        ready = ready.to(tl.float64)
        due = due.to(tl.float64)
        service = service.to(tl.float64)
    zero = demand * 0.0
    linehaul = tl.maximum(demand, zero) if has_backhaul else demand
    backhaul = tl.maximum(-demand, zero) if has_backhaul else zero
    positive = active & (demand > 1.0e-6)
    negative = active & (demand < -1.0e-6)
    return (
        ~active,
        True,
        True,
        positive,
        negative,
        node,
        node,
        zero,
        tl.where(active, linehaul, zero),
        tl.where(active, backhaul, zero),
        tl.where(active, service, zero),
        tl.where(active, ready + service, -float("inf")),
        tl.where(active, due + 1.0e-6, float("inf")),
    )

@triton.jit
def _load_vrptw_route_interval(
    data_ptr,
    permutation_ptr,
    prefix_floor_ptr,
    prefix_latest_ptr,
    prefix_feasible_ptr,
    suffix_floor_ptr,
    suffix_latest_ptr,
    suffix_feasible_ptr,
    edge_prefix_ptr,
    service_prefix_ptr,
    linehaul_prefix_ptr,
    backhaul_prefix_ptr,
    positive_prefix_ptr,
    negative_prefix_ptr,
    data_base,
    permutation_base,
    prefix_base,
    summary_base,
    route_begin,
    route_end,
    left,
    right,
    reverse,
    n_customers: tl.constexpr,
    has_backhaul: tl.constexpr,
    use_fp64: tl.constexpr,
):
    """Load one exact piece used by VRPTW unified move.

    Every piece is a route prefix, a route suffix, or an OR segment of at
    most three customers.  The latter is reconstructed from singleton
    summaries, including the reversed ordering.
    """
    empty = (left >= right) | (left < 0) | (right > n_customers)
    reverse_bool = reverse != 0
    is_prefix = (~reverse_bool) & (left == route_begin) & ~empty
    is_suffix = (
        (~reverse_bool)
        & (right == route_end + 1)
        & ~empty
        & ~is_prefix
    )
    is_cached = is_prefix | is_suffix
    safe_left = tl.maximum(0, tl.minimum(left, n_customers - 1))
    safe_right = tl.maximum(1, tl.minimum(right, n_customers))
    prefix_index = summary_base + safe_right - 1
    suffix_index = summary_base + safe_left
    floor = tl.where(
        is_prefix,
        tl.load(prefix_floor_ptr + prefix_index, mask=is_prefix, other=0.0),
        tl.load(suffix_floor_ptr + suffix_index, mask=is_suffix, other=0.0),
    )
    latest = tl.where(
        is_prefix,
        tl.load(prefix_latest_ptr + prefix_index, mask=is_prefix, other=0.0),
        tl.load(suffix_latest_ptr + suffix_index, mask=is_suffix, other=0.0),
    )
    feasible = tl.where(
        is_prefix,
        tl.load(
            prefix_feasible_ptr + prefix_index,
            mask=is_prefix,
            other=1,
        ) != 0,
        tl.load(
            suffix_feasible_ptr + suffix_index,
            mask=is_suffix,
            other=1,
        ) != 0,
    )
    first = tl.load(
        permutation_ptr + permutation_base + safe_left,
        mask=is_cached,
        other=0,
    )
    last = tl.load(
        permutation_ptr + permutation_base + safe_right - 1,
        mask=is_cached,
        other=0,
    )
    internal = tl.load(edge_prefix_ptr + prefix_base + safe_right)
    internal -= tl.load(edge_prefix_ptr + prefix_base + safe_left + 1)
    service = tl.load(service_prefix_ptr + prefix_base + safe_right)
    service -= tl.load(service_prefix_ptr + prefix_base + safe_left)
    linehaul = tl.load(linehaul_prefix_ptr + prefix_base + safe_right)
    linehaul -= tl.load(linehaul_prefix_ptr + prefix_base + safe_left)
    backhaul = tl.load(backhaul_prefix_ptr + prefix_base + safe_right)
    backhaul -= tl.load(backhaul_prefix_ptr + prefix_base + safe_left)
    positive_count = tl.load(
        positive_prefix_ptr + prefix_base + safe_right
    )
    positive_count -= tl.load(
        positive_prefix_ptr + prefix_base + safe_left
    )
    negative_count = tl.load(
        negative_prefix_ptr + prefix_base + safe_right
    )
    negative_count -= tl.load(
        negative_prefix_ptr + prefix_base + safe_left
    )
    zero = linehaul * 0.0
    cached = (
        empty,
        feasible,
        True,
        (~empty) & (positive_count > 0),
        (~empty) & (negative_count > 0),
        first,
        last,
        tl.where(empty, zero, internal),
        tl.where(empty, zero, linehaul),
        tl.where(empty, zero, backhaul),
        tl.where(empty, zero, internal + service),
        tl.where(empty, -float("inf"), floor),
        tl.where(empty, float("inf"), latest),
    )

    length = right - left
    p0 = tl.where(reverse_bool, right - 1, left)
    p1 = tl.where(reverse_bool, right - 2, left + 1)
    p2 = tl.where(reverse_bool, right - 3, left + 2)
    n0 = _node_summary(
        data_ptr, permutation_ptr, data_base, permutation_base,
        p0, ~empty & (length >= 1), n_customers, has_backhaul, use_fp64,
    )
    n1 = _node_summary(
        data_ptr, permutation_ptr, data_base, permutation_base,
        p1, ~empty & (length >= 2), n_customers, has_backhaul, use_fp64,
    )
    n2 = _node_summary(
        data_ptr, permutation_ptr, data_base, permutation_base,
        p2, ~empty & (length >= 3), n_customers, has_backhaul, use_fp64,
    )
    small = _concatenate(
        _concatenate(n0, n1, data_ptr, data_base, use_fp64),
        n2,
        data_ptr,
        data_base,
        use_fp64,
    )
    choose_cached = is_cached | empty
    return (
        tl.where(choose_cached, cached[0], small[0]),
        tl.where(choose_cached, cached[1], small[1]),
        tl.where(choose_cached, cached[2], small[2]),
        tl.where(choose_cached, cached[3], small[3]),
        tl.where(choose_cached, cached[4], small[4]),
        tl.where(choose_cached, cached[5], small[5]),
        tl.where(choose_cached, cached[6], small[6]),
        tl.where(choose_cached, cached[7], small[7]),
        tl.where(choose_cached, cached[8], small[8]),
        tl.where(choose_cached, cached[9], small[9]),
        tl.where(choose_cached, cached[10], small[10]),
        tl.where(choose_cached, cached[11], small[11]),
        tl.where(choose_cached, cached[12], small[12]),
    )

@triton.jit
def _load_cross_interval(
    data_ptr,
    permutation_ptr,
    prefix_floor_ptr,
    prefix_latest_ptr,
    prefix_feasible_ptr,
    suffix_floor_ptr,
    suffix_latest_ptr,
    suffix_feasible_ptr,
    edge_prefix_ptr,
    service_prefix_ptr,
    linehaul_prefix_ptr,
    backhaul_prefix_ptr,
    positive_prefix_ptr,
    negative_prefix_ptr,
    data_base,
    permutation_base,
    prefix_base,
    interval_base,
    route_begin,
    route_end,
    left,
    right,
    reverse,
    n_customers: tl.constexpr,
    has_backhaul: tl.constexpr,
    use_fp64: tl.constexpr,
):
    """Load a compact TW prefix, suffix, or bounded OR segment.

    interval_base remains part of the kernel ABI for the shared candidate
    layout, but no all-interval cache is constructed or read.
    """
    return _load_vrptw_route_interval(
        data_ptr,
        permutation_ptr,
        prefix_floor_ptr,
        prefix_latest_ptr,
        prefix_feasible_ptr,
        suffix_floor_ptr,
        suffix_latest_ptr,
        suffix_feasible_ptr,
        edge_prefix_ptr,
        service_prefix_ptr,
        linehaul_prefix_ptr,
        backhaul_prefix_ptr,
        positive_prefix_ptr,
        negative_prefix_ptr,
        data_base,
        permutation_base,
        prefix_base,
        permutation_base,
        route_begin,
        route_end,
        left,
        right,
        reverse,
        n_customers,
        has_backhaul,
        use_fp64,
    )

@triton.jit
def _evaluate_cached(
    summary,
    data_ptr,
    data_base,
    is_open: tl.constexpr,
    has_backhaul: tl.constexpr,
    has_length_limit: tl.constexpr,
    use_fp64: tl.constexpr,
    distance_matrix_ptr,
    distance_base,
    n_nodes: tl.constexpr,
    use_distance_matrix: tl.constexpr,
):
    (
        empty,
        feasible,
        order,
        _,
        _,
        first,
        last,
        internal,
        linehaul,
        backhaul,
        _,
        _,
        latest,
    ) = summary
    first_edge = _lookup_or_euclidean_distance(
        data_ptr, distance_matrix_ptr, data_base, distance_base,
        0, first, ~empty, n_nodes, use_fp64, use_distance_matrix,
    )
    last_edge = _lookup_or_euclidean_distance(
        data_ptr, distance_matrix_ptr, data_base, distance_base,
        last, 0, ~empty, n_nodes, use_fp64, use_distance_matrix,
    )
    cost = tl.where(
        empty,
        0.0,
        first_edge + internal + (0.0 if is_open else last_edge),
    )
    feasible &= linehaul <= 1.0 + 1.0e-6
    feasible &= backhaul <= 1.0 + 1.0e-6
    if has_backhaul:
        feasible &= order
    feasible &= empty | (first_edge <= latest)
    if has_length_limit:
        limit = tl.load(data_ptr + data_base + 6)
        if use_fp64:
            limit = limit.to(tl.float64)
        feasible &= cost <= limit + 1.0e-6
    return cost, feasible

@triton.jit
def _build_vrptw_route_summary_kernel(
    data_ptr,
    permutation_ptr,
    route_start_ptr,
    prefix_floor_ptr,
    prefix_latest_ptr,
    prefix_feasible_ptr,
    suffix_floor_ptr,
    suffix_latest_ptr,
    suffix_feasible_ptr,
    n_customers: tl.constexpr,
    data_batch_size: tl.constexpr,
    candidate_offset: tl.constexpr,
    shared_static_data: tl.constexpr,
    use_fp64: tl.constexpr,
):
    """Build exact temporal summaries for route prefixes and suffixes."""
    batch_id = tl.program_id(0)
    if shared_static_data:
        data_batch_id = (batch_id + candidate_offset) % data_batch_size
    else:
        data_batch_id = batch_id + candidate_offset
    data_base = data_batch_id * (n_customers + 1) * 7
    base = batch_id * n_customers
    if use_fp64:
        f_shift = tl.zeros((), tl.float64)
        f_floor = tl.zeros((), tl.float64)
        f_latest = tl.zeros((), tl.float64)
        r_shift = tl.zeros((), tl.float64)
        r_floor = tl.zeros((), tl.float64)
        r_latest = tl.zeros((), tl.float64)
    else:
        f_shift = tl.zeros((), tl.float32)
        f_floor = tl.zeros((), tl.float32)
        f_latest = tl.zeros((), tl.float32)
        r_shift = tl.zeros((), tl.float32)
        r_floor = tl.zeros((), tl.float32)
        r_latest = tl.zeros((), tl.float32)
    f_feasible = True
    r_feasible = True
    previous = 0
    next_node = 0

    for position in range(n_customers):
        node = tl.load(permutation_ptr + base + position)
        starts_route = tl.load(route_start_ptr + base + position) != 0
        ready = tl.load(data_ptr + data_base + node * 7 + 3)
        due = tl.load(data_ptr + data_base + node * 7 + 4)
        service = tl.load(data_ptr + data_base + node * 7 + 5)
        if use_fp64:
            ready = ready.to(tl.float64)
            due = due.to(tl.float64)
            service = service.to(tl.float64)
        bridge = _distance(
            data_ptr, data_base, previous, node, ~starts_route, use_fp64
        )
        node_floor = ready + service
        node_latest = due + 1.0e-6
        concatenated_feasible = (
            f_feasible & (f_floor + bridge <= node_latest)
        )
        concatenated_floor = tl.maximum(
            f_floor + bridge + service, node_floor
        )
        concatenated_latest = tl.minimum(
            f_latest, node_latest - bridge - f_shift
        )
        f_feasible = tl.where(
            starts_route, True, concatenated_feasible
        )
        f_floor = tl.where(starts_route, node_floor, concatenated_floor)
        f_latest = tl.where(starts_route, node_latest, concatenated_latest)
        f_shift = tl.where(
            starts_route, service, f_shift + bridge + service
        )
        tl.store(prefix_floor_ptr + base + position, f_floor)
        tl.store(prefix_latest_ptr + base + position, f_latest)
        tl.store(
            prefix_feasible_ptr + base + position,
            f_feasible.to(tl.uint8),
        )
        previous = node

        reverse_position = n_customers - 1 - position
        reverse_node = tl.load(
            permutation_ptr + base + reverse_position
        )
        ends_route = (reverse_position == n_customers - 1) | (
            tl.load(
                route_start_ptr + base + reverse_position + 1,
                mask=reverse_position + 1 < n_customers,
                other=1,
            ) != 0
        )
        reverse_ready = tl.load(
            data_ptr + data_base + reverse_node * 7 + 3
        )
        reverse_due = tl.load(
            data_ptr + data_base + reverse_node * 7 + 4
        )
        reverse_service = tl.load(
            data_ptr + data_base + reverse_node * 7 + 5
        )
        if use_fp64:
            reverse_ready = reverse_ready.to(tl.float64)
            reverse_due = reverse_due.to(tl.float64)
            reverse_service = reverse_service.to(tl.float64)
        reverse_bridge = _distance(
            data_ptr,
            data_base,
            reverse_node,
            next_node,
            ~ends_route,
            use_fp64,
        )
        reverse_node_floor = reverse_ready + reverse_service
        reverse_node_latest = reverse_due + 1.0e-6
        reverse_concatenated_feasible = (
            r_feasible
            & (reverse_node_floor + reverse_bridge <= r_latest)
        )
        reverse_concatenated_floor = tl.maximum(
            reverse_node_floor + reverse_bridge + r_shift, r_floor
        )
        reverse_concatenated_latest = tl.minimum(
            reverse_node_latest,
            r_latest - reverse_bridge - reverse_service,
        )
        r_feasible = tl.where(
            ends_route, True, reverse_concatenated_feasible
        )
        r_floor = tl.where(
            ends_route, reverse_node_floor, reverse_concatenated_floor
        )
        r_latest = tl.where(
            ends_route, reverse_node_latest, reverse_concatenated_latest
        )
        r_shift = tl.where(
            ends_route,
            reverse_service,
            reverse_service + reverse_bridge + r_shift,
        )
        tl.store(
            suffix_floor_ptr + base + reverse_position, r_floor
        )
        tl.store(
            suffix_latest_ptr + base + reverse_position, r_latest
        )
        tl.store(
            suffix_feasible_ptr + base + reverse_position,
            r_feasible.to(tl.uint8),
        )
        next_node = reverse_node

@triton.jit
def _summary_relocate_swap_tile_kernel(
    data_ptr,
    distance_matrix_ptr,
    permutation_ptr,
    route_id_ptr,
    route_begin_ptr,
    route_end_ptr,
    route_end_by_id_ptr,
    route_cost_ptr,
    route_count_ptr,
    forward_floor_ptr,
    forward_latest_ptr,
    forward_flags_ptr,
    reverse_floor_ptr,
    reverse_latest_ptr,
    reverse_flags_ptr,
    edge_prefix_ptr,
    service_prefix_ptr,
    linehaul_prefix_ptr,
    backhaul_prefix_ptr,
    positive_prefix_ptr,
    negative_prefix_ptr,
    tile_delta_ptr,
    tile_candidate_ptr,
    n_customers: tl.constexpr,
    data_batch_size: tl.constexpr,
    candidate_offset: tl.constexpr,
    shared_static_data: tl.constexpr,
    gap_count: tl.constexpr,
    tile_size: tl.constexpr,
    n_tiles: tl.constexpr,
    is_open: tl.constexpr,
    has_backhaul: tl.constexpr,
    has_length_limit: tl.constexpr,
    use_fp64: tl.constexpr,
    use_distance_matrix: tl.constexpr,
):
    batch_id = tl.program_id(0)
    tile_id = tl.program_id(1)
    lanes = tl.arange(0, tile_size)
    encoded = tile_id * tile_size + lanes
    relocate_count = n_customers * gap_count
    valid = encoded < relocate_count + n_customers * n_customers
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
    prefix_base = batch_id * (n_customers + 1)
    interval_base = batch_id * n_customers * (n_customers + 1)
    if shared_static_data:
        data_batch_id = (batch_id + candidate_offset) % data_batch_size
    else:
        data_batch_id = batch_id + candidate_offset
    data_base = data_batch_id * (n_customers + 1) * 7
    distance_base = data_batch_id * (n_customers + 1) * (n_customers + 1)
    source_route = tl.load(route_id_ptr + base + source, mask=valid, other=-1)
    source_begin = tl.load(
        route_begin_ptr + base + source, mask=valid, other=0
    )
    source_end = tl.load(route_end_ptr + base + source, mask=valid, other=0)
    route_count = tl.load(route_count_ptr + batch_id)
    gap_is_customer = token < n_customers
    target_route_gap = tl.where(
        gap_is_customer,
        tl.load(
            route_id_ptr + base + token,
            mask=valid & is_relocate & gap_is_customer,
            other=-1,
        ),
        token - n_customers,
    )
    target_route_swap = tl.load(
        route_id_ptr + base + token,
        mask=valid & ~is_relocate,
        other=-1,
    )
    target_route = tl.where(
        is_relocate, target_route_gap, target_route_swap
    )
    valid &= source_route >= 0
    valid &= (target_route >= 0) & (target_route < route_count)
    valid &= source_route != target_route
    valid &= is_relocate | (source_route < target_route)
    target_end = tl.load(
        route_end_by_id_ptr + base + target_route, mask=valid, other=0
    )
    target_begin = tl.load(
        route_begin_ptr + base + target_end, mask=valid, other=0
    )
    target_position = tl.where(
        is_relocate,
        tl.where(gap_is_customer, token, target_end + 1),
        token,
    )

    source_prefix = _load_cross_interval(
        data_ptr, permutation_ptr, forward_floor_ptr, forward_latest_ptr,
        forward_flags_ptr, reverse_floor_ptr, reverse_latest_ptr,
        reverse_flags_ptr, edge_prefix_ptr, service_prefix_ptr,
        linehaul_prefix_ptr, backhaul_prefix_ptr, positive_prefix_ptr,
        negative_prefix_ptr, data_base, base, prefix_base, interval_base,
        source_begin, source_end, source_begin, source, False, n_customers,
        has_backhaul, use_fp64,
    )
    source_suffix = _load_cross_interval(
        data_ptr, permutation_ptr, forward_floor_ptr, forward_latest_ptr,
        forward_flags_ptr, reverse_floor_ptr, reverse_latest_ptr,
        reverse_flags_ptr, edge_prefix_ptr, service_prefix_ptr,
        linehaul_prefix_ptr, backhaul_prefix_ptr, positive_prefix_ptr,
        negative_prefix_ptr, data_base, base, prefix_base, interval_base,
        source_begin, source_end, source + 1, source_end + 1, False,
        n_customers, has_backhaul, use_fp64,
    )
    moved = _load_cross_interval(
        data_ptr, permutation_ptr, forward_floor_ptr, forward_latest_ptr,
        forward_flags_ptr, reverse_floor_ptr, reverse_latest_ptr,
        reverse_flags_ptr, edge_prefix_ptr, service_prefix_ptr,
        linehaul_prefix_ptr, backhaul_prefix_ptr, positive_prefix_ptr,
        negative_prefix_ptr, data_base, base, prefix_base, interval_base,
        source_begin, source_end, source, source + 1, False, n_customers,
        has_backhaul, use_fp64,
    )
    target_prefix = _load_cross_interval(
        data_ptr, permutation_ptr, forward_floor_ptr, forward_latest_ptr,
        forward_flags_ptr, reverse_floor_ptr, reverse_latest_ptr,
        reverse_flags_ptr, edge_prefix_ptr, service_prefix_ptr,
        linehaul_prefix_ptr, backhaul_prefix_ptr, positive_prefix_ptr,
        negative_prefix_ptr, data_base, base, prefix_base, interval_base,
        target_begin, target_end, target_begin, target_position, False,
        n_customers, has_backhaul, use_fp64,
    )
    target_suffix = _load_cross_interval(
        data_ptr, permutation_ptr, forward_floor_ptr, forward_latest_ptr,
        forward_flags_ptr, reverse_floor_ptr, reverse_latest_ptr,
        reverse_flags_ptr, edge_prefix_ptr, service_prefix_ptr,
        linehaul_prefix_ptr, backhaul_prefix_ptr, positive_prefix_ptr,
        negative_prefix_ptr, data_base, base, prefix_base, interval_base,
        target_begin, target_end,
        target_position + tl.where(is_relocate, 0, 1),
        target_end + 1, False, n_customers, has_backhaul, use_fp64,
    )
    target_node = _load_cross_interval(
        data_ptr, permutation_ptr, forward_floor_ptr, forward_latest_ptr,
        forward_flags_ptr, reverse_floor_ptr, reverse_latest_ptr,
        reverse_flags_ptr, edge_prefix_ptr, service_prefix_ptr,
        linehaul_prefix_ptr, backhaul_prefix_ptr, positive_prefix_ptr,
        negative_prefix_ptr, data_base, base, prefix_base, interval_base,
        target_begin, target_end, target_position, target_position + 1,
        False, n_customers, has_backhaul, use_fp64,
    )

    source_removed = _concatenate_cached(
        source_prefix, source_suffix, data_ptr, data_base, use_fp64, distance_matrix_ptr,
            distance_base, n_customers + 1, use_distance_matrix
    )
    source_swapped = _concatenate_cached(
        _concatenate_cached(
            source_prefix, target_node, data_ptr, data_base, use_fp64, distance_matrix_ptr,
            distance_base, n_customers + 1, use_distance_matrix
        ),
        source_suffix, data_ptr, data_base, use_fp64, distance_matrix_ptr,
            distance_base, n_customers + 1, use_distance_matrix,
    )
    target_inserted = _concatenate_cached(
        _concatenate_cached(
            target_prefix, moved, data_ptr, data_base, use_fp64, distance_matrix_ptr,
            distance_base, n_customers + 1, use_distance_matrix
        ),
        target_suffix, data_ptr, data_base, use_fp64, distance_matrix_ptr,
            distance_base, n_customers + 1, use_distance_matrix,
    )
    target_swapped = _concatenate_cached(
        _concatenate_cached(
            target_prefix, moved, data_ptr, data_base, use_fp64, distance_matrix_ptr,
            distance_base, n_customers + 1, use_distance_matrix
        ),
        target_suffix, data_ptr, data_base, use_fp64, distance_matrix_ptr,
            distance_base, n_customers + 1, use_distance_matrix,
    )
    source_removed_cost, source_removed_ok = _evaluate_cached(
        source_removed, data_ptr, data_base, is_open, has_backhaul,
        has_length_limit, use_fp64, distance_matrix_ptr, distance_base,
        n_customers + 1, use_distance_matrix,
    )
    source_swapped_cost, source_swapped_ok = _evaluate_cached(
        source_swapped, data_ptr, data_base, is_open, has_backhaul,
        has_length_limit, use_fp64, distance_matrix_ptr, distance_base,
        n_customers + 1, use_distance_matrix,
    )
    target_inserted_cost, target_inserted_ok = _evaluate_cached(
        target_inserted, data_ptr, data_base, is_open, has_backhaul,
        has_length_limit, use_fp64, distance_matrix_ptr, distance_base,
        n_customers + 1, use_distance_matrix,
    )
    target_swapped_cost, target_swapped_ok = _evaluate_cached(
        target_swapped, data_ptr, data_base, is_open, has_backhaul,
        has_length_limit, use_fp64, distance_matrix_ptr, distance_base,
        n_customers + 1, use_distance_matrix,
    )
    source_cost = tl.where(
        is_relocate, source_removed_cost, source_swapped_cost
    )
    target_cost = tl.where(
        is_relocate, target_inserted_cost, target_swapped_cost
    )
    feasible = tl.where(
        is_relocate,
        source_removed_ok & target_inserted_ok,
        source_swapped_ok & target_swapped_ok,
    )
    old_source = tl.load(
        route_cost_ptr + base + source_end, mask=valid, other=float("inf")
    )
    old_target = tl.load(
        route_cost_ptr + base + target_end, mask=valid, other=float("inf")
    )
    delta = source_cost + target_cost - old_source - old_target
    score = tl.where(valid & feasible & (delta < -1.0e-7), delta, float("inf"))
    selected_delta = tl.min(score, axis=0)
    selected_lane = tl.argmin(score, axis=0, tie_break_left=True)
    output = batch_id * n_tiles + tile_id
    tl.store(tile_delta_ptr + output, selected_delta)
    tl.store(tile_candidate_ptr + output, tile_id * tile_size + selected_lane)

@triton.jit
def _summary_segment_tile_kernel(
    data_ptr,
    distance_matrix_ptr,
    permutation_ptr,
    route_id_ptr,
    route_begin_ptr,
    route_end_ptr,
    route_end_by_id_ptr,
    route_cost_ptr,
    route_count_ptr,
    forward_floor_ptr,
    forward_latest_ptr,
    forward_flags_ptr,
    reverse_floor_ptr,
    reverse_latest_ptr,
    reverse_flags_ptr,
    edge_prefix_ptr,
    service_prefix_ptr,
    linehaul_prefix_ptr,
    backhaul_prefix_ptr,
    positive_prefix_ptr,
    negative_prefix_ptr,
    tile_delta_ptr,
    tile_candidate_ptr,
    n_customers: tl.constexpr,
    data_batch_size: tl.constexpr,
    candidate_offset: tl.constexpr,
    shared_static_data: tl.constexpr,
    gap_count: tl.constexpr,
    tile_size: tl.constexpr,
    n_tiles: tl.constexpr,
    is_open: tl.constexpr,
    has_backhaul: tl.constexpr,
    has_length_limit: tl.constexpr,
    enable_two_opt_star: tl.constexpr,
    use_fp64: tl.constexpr,
    use_distance_matrix: tl.constexpr,
):
    batch_id = tl.program_id(0)
    tile_id = tl.program_id(1)
    lanes = tl.arange(0, tile_size)
    encoded = tile_id * tile_size + lanes
    or_count = n_customers * 2 * gap_count * 2
    valid = encoded < or_count + gap_count * gap_count
    is_or_opt = encoded < or_count
    valid &= is_or_opt | enable_two_opt_star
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
    base = batch_id * n_customers
    prefix_base = batch_id * (n_customers + 1)
    interval_base = batch_id * n_customers * (n_customers + 1)
    if shared_static_data:
        data_batch_id = (batch_id + candidate_offset) % data_batch_size
    else:
        data_batch_id = batch_id + candidate_offset
    data_base = data_batch_id * (n_customers + 1) * 7
    distance_base = data_batch_id * (n_customers + 1) * (n_customers + 1)
    route_count = tl.load(route_count_ptr + batch_id)

    source_route = tl.load(
        route_id_ptr + base + source_pos,
        mask=valid & is_or_opt, other=-1,
    )
    source_begin = tl.load(
        route_begin_ptr + base + source_pos,
        mask=valid & is_or_opt, other=0,
    )
    source_end = tl.load(
        route_end_ptr + base + source_pos,
        mask=valid & is_or_opt, other=0,
    )
    target_is_customer = target_token < n_customers
    target_route = tl.where(
        target_is_customer,
        tl.load(
            route_id_ptr + base + target_token,
            mask=valid & is_or_opt & target_is_customer, other=-1,
        ),
        target_token - n_customers,
    )
    target_end = tl.load(
        route_end_by_id_ptr + base + target_route,
        mask=valid & is_or_opt & (target_route >= 0)
        & (target_route < route_count), other=0,
    )
    target_begin = tl.load(
        route_begin_ptr + base + target_end,
        mask=valid & is_or_opt, other=0,
    )
    target_cut = tl.where(
        target_is_customer, target_token, target_end + 1
    )
    valid_or = (
        is_or_opt & (source_route >= 0) & (target_route >= 0)
        & (target_route < route_count) & (source_route != target_route)
        & (source_pos + segment_length - 1 <= source_end)
    )

    first_is_customer = first_token < n_customers
    second_is_customer = second_token < n_customers
    first_route = tl.where(
        first_is_customer,
        tl.load(
            route_id_ptr + base + first_token,
            mask=valid & ~is_or_opt & first_is_customer, other=-1,
        ),
        first_token - n_customers,
    )
    second_route = tl.where(
        second_is_customer,
        tl.load(
            route_id_ptr + base + second_token,
            mask=valid & ~is_or_opt & second_is_customer, other=-1,
        ),
        second_token - n_customers,
    )
    first_end = tl.load(
        route_end_by_id_ptr + base + first_route,
        mask=valid & ~is_or_opt & (first_route >= 0)
        & (first_route < route_count), other=0,
    )
    second_end = tl.load(
        route_end_by_id_ptr + base + second_route,
        mask=valid & ~is_or_opt & (second_route >= 0)
        & (second_route < route_count), other=0,
    )
    first_begin = tl.load(
        route_begin_ptr + base + first_end,
        mask=valid & ~is_or_opt, other=0,
    )
    second_begin = tl.load(
        route_begin_ptr + base + second_end,
        mask=valid & ~is_or_opt, other=0,
    )
    first_cut = tl.where(
        first_is_customer, first_token, first_end + 1
    )
    second_cut = tl.where(
        second_is_customer, second_token, second_end + 1
    )
    valid_star = (
        ~is_or_opt & (first_route >= 0) & (second_route >= 0)
        & (first_route < second_route) & (second_route < route_count)
        & ~((first_cut == first_begin) & (second_cut == second_begin))
        & ~((first_cut == first_end + 1) & (second_cut == second_end + 1))
    )
    valid &= valid_or | valid_star

    # OR-OPT source and target.
    or_source_prefix = _load_cross_interval(
        data_ptr, permutation_ptr, forward_floor_ptr, forward_latest_ptr,
        forward_flags_ptr, reverse_floor_ptr, reverse_latest_ptr,
        reverse_flags_ptr, edge_prefix_ptr, service_prefix_ptr,
        linehaul_prefix_ptr, backhaul_prefix_ptr, positive_prefix_ptr,
        negative_prefix_ptr, data_base, base, prefix_base, interval_base,
        source_begin, source_end, source_begin, source_pos, False,
        n_customers, has_backhaul, use_fp64,
    )
    or_segment = _load_cross_interval(
        data_ptr, permutation_ptr, forward_floor_ptr, forward_latest_ptr,
        forward_flags_ptr, reverse_floor_ptr, reverse_latest_ptr,
        reverse_flags_ptr, edge_prefix_ptr, service_prefix_ptr,
        linehaul_prefix_ptr, backhaul_prefix_ptr, positive_prefix_ptr,
        negative_prefix_ptr, data_base, base, prefix_base, interval_base,
        source_begin, source_end, source_pos, source_pos + segment_length,
        reverse_segment, n_customers, has_backhaul,
        use_fp64,
    )
    or_source_suffix = _load_cross_interval(
        data_ptr, permutation_ptr, forward_floor_ptr, forward_latest_ptr,
        forward_flags_ptr, reverse_floor_ptr, reverse_latest_ptr,
        reverse_flags_ptr, edge_prefix_ptr, service_prefix_ptr,
        linehaul_prefix_ptr, backhaul_prefix_ptr, positive_prefix_ptr,
        negative_prefix_ptr, data_base, base, prefix_base, interval_base,
        source_begin, source_end, source_pos + segment_length,
        source_end + 1, False, n_customers, has_backhaul, use_fp64,
    )
    or_target_prefix = _load_cross_interval(
        data_ptr, permutation_ptr, forward_floor_ptr, forward_latest_ptr,
        forward_flags_ptr, reverse_floor_ptr, reverse_latest_ptr,
        reverse_flags_ptr, edge_prefix_ptr, service_prefix_ptr,
        linehaul_prefix_ptr, backhaul_prefix_ptr, positive_prefix_ptr,
        negative_prefix_ptr, data_base, base, prefix_base, interval_base,
        target_begin, target_end, target_begin, target_cut, False,
        n_customers, has_backhaul, use_fp64,
    )
    or_target_suffix = _load_cross_interval(
        data_ptr, permutation_ptr, forward_floor_ptr, forward_latest_ptr,
        forward_flags_ptr, reverse_floor_ptr, reverse_latest_ptr,
        reverse_flags_ptr, edge_prefix_ptr, service_prefix_ptr,
        linehaul_prefix_ptr, backhaul_prefix_ptr, positive_prefix_ptr,
        negative_prefix_ptr, data_base, base, prefix_base, interval_base,
        target_begin, target_end, target_cut, target_end + 1, False,
        n_customers, has_backhaul, use_fp64,
    )
    or_a = _concatenate_cached(
        or_source_prefix, or_source_suffix, data_ptr, data_base, use_fp64, distance_matrix_ptr,
            distance_base, n_customers + 1, use_distance_matrix
    )
    or_b = _concatenate_cached(
        _concatenate_cached(
            or_target_prefix, or_segment, data_ptr, data_base, use_fp64, distance_matrix_ptr,
            distance_base, n_customers + 1, use_distance_matrix
        ),
        or_target_suffix, data_ptr, data_base, use_fp64, distance_matrix_ptr,
            distance_base, n_customers + 1, use_distance_matrix,
    )

    # 2-OPT*: exchange both route suffixes at the cuts.
    star_a_prefix = _load_cross_interval(
        data_ptr, permutation_ptr, forward_floor_ptr, forward_latest_ptr,
        forward_flags_ptr, reverse_floor_ptr, reverse_latest_ptr,
        reverse_flags_ptr, edge_prefix_ptr, service_prefix_ptr,
        linehaul_prefix_ptr, backhaul_prefix_ptr, positive_prefix_ptr,
        negative_prefix_ptr, data_base, base, prefix_base, interval_base,
        first_begin, first_end, first_begin, first_cut, False,
        n_customers, has_backhaul, use_fp64,
    )
    star_a_suffix = _load_cross_interval(
        data_ptr, permutation_ptr, forward_floor_ptr, forward_latest_ptr,
        forward_flags_ptr, reverse_floor_ptr, reverse_latest_ptr,
        reverse_flags_ptr, edge_prefix_ptr, service_prefix_ptr,
        linehaul_prefix_ptr, backhaul_prefix_ptr, positive_prefix_ptr,
        negative_prefix_ptr, data_base, base, prefix_base, interval_base,
        second_begin, second_end, second_cut, second_end + 1, False,
        n_customers, has_backhaul, use_fp64,
    )
    star_b_prefix = _load_cross_interval(
        data_ptr, permutation_ptr, forward_floor_ptr, forward_latest_ptr,
        forward_flags_ptr, reverse_floor_ptr, reverse_latest_ptr,
        reverse_flags_ptr, edge_prefix_ptr, service_prefix_ptr,
        linehaul_prefix_ptr, backhaul_prefix_ptr, positive_prefix_ptr,
        negative_prefix_ptr, data_base, base, prefix_base, interval_base,
        second_begin, second_end, second_begin, second_cut, False,
        n_customers, has_backhaul, use_fp64,
    )
    star_b_suffix = _load_cross_interval(
        data_ptr, permutation_ptr, forward_floor_ptr, forward_latest_ptr,
        forward_flags_ptr, reverse_floor_ptr, reverse_latest_ptr,
        reverse_flags_ptr, edge_prefix_ptr, service_prefix_ptr,
        linehaul_prefix_ptr, backhaul_prefix_ptr, positive_prefix_ptr,
        negative_prefix_ptr, data_base, base, prefix_base, interval_base,
        first_begin, first_end, first_cut, first_end + 1, False,
        n_customers, has_backhaul, use_fp64,
    )
    star_a = _concatenate_cached(
        star_a_prefix, star_a_suffix, data_ptr, data_base, use_fp64, distance_matrix_ptr,
            distance_base, n_customers + 1, use_distance_matrix
    )
    star_b = _concatenate_cached(
        star_b_prefix, star_b_suffix, data_ptr, data_base, use_fp64, distance_matrix_ptr,
            distance_base, n_customers + 1, use_distance_matrix
    )
    or_a_cost, or_a_ok = _evaluate_cached(
        or_a, data_ptr, data_base, is_open, has_backhaul,
        has_length_limit, use_fp64, distance_matrix_ptr, distance_base,
        n_customers + 1, use_distance_matrix,
    )
    or_b_cost, or_b_ok = _evaluate_cached(
        or_b, data_ptr, data_base, is_open, has_backhaul,
        has_length_limit, use_fp64, distance_matrix_ptr, distance_base,
        n_customers + 1, use_distance_matrix,
    )
    star_a_cost, star_a_ok = _evaluate_cached(
        star_a, data_ptr, data_base, is_open, has_backhaul,
        has_length_limit, use_fp64, distance_matrix_ptr, distance_base,
        n_customers + 1, use_distance_matrix,
    )
    star_b_cost, star_b_ok = _evaluate_cached(
        star_b, data_ptr, data_base, is_open, has_backhaul,
        has_length_limit, use_fp64, distance_matrix_ptr, distance_base,
        n_customers + 1, use_distance_matrix,
    )
    route_a_end = tl.where(is_or_opt, source_end, first_end)
    route_b_end = tl.where(is_or_opt, target_end, second_end)
    new_a = tl.where(is_or_opt, or_a_cost, star_a_cost)
    new_b = tl.where(is_or_opt, or_b_cost, star_b_cost)
    feasible = tl.where(
        is_or_opt, or_a_ok & or_b_ok, star_a_ok & star_b_ok
    )
    old_a = tl.load(
        route_cost_ptr + base + route_a_end, mask=valid, other=float("inf")
    )
    old_b = tl.load(
        route_cost_ptr + base + route_b_end, mask=valid, other=float("inf")
    )
    delta = new_a + new_b - old_a - old_b
    score = tl.where(valid & feasible & (delta < -1.0e-7), delta, float("inf"))
    selected_delta = tl.min(score, axis=0)
    selected_lane = tl.argmin(score, axis=0, tie_break_left=True)
    output = batch_id * n_tiles + tile_id
    tl.store(tile_delta_ptr + output, selected_delta)
    tl.store(tile_candidate_ptr + output, tile_id * tile_size + selected_lane)

def _candidate_data(
    data: torch.Tensor,
    batch: int,
    candidate_offset: int,
) -> torch.Tensor:
    if data.shape[0] == batch and candidate_offset == 0:
        return data
    indices = (
        torch.arange(batch, device=data.device, dtype=torch.int64)
        + candidate_offset
    ) % data.shape[0]
    return data.index_select(0, indices)

def build_vrptw_route_summary_cache(
    data: torch.Tensor,
    permutations: torch.Tensor,
    route_starts: torch.Tensor,
    *,
    precision: str = "float32",
    candidate_offset: int = 0,
) -> GPUVRPTWRouteSummaryCache:
    """Build exact O(BN) summaries used by pure-VRPTW cross-route moves."""
    if not data.is_cuda or not permutations.is_cuda or not route_starts.is_cuda:
        raise ValueError("data, permutations and route_starts must be CUDA tensors")
    if precision not in ("float32", "float64"):
        raise ValueError("precision must be 'float32' or 'float64'")
    batch, n_customers = permutations.shape
    dtype = torch.float64 if precision == "float64" else torch.float32
    permutations = permutations.to(torch.int32).contiguous()
    route_starts = route_starts.contiguous()
    data = data.contiguous()
    shape = (batch, n_customers)
    prefix_floor = torch.empty(shape, dtype=dtype, device=data.device)
    prefix_latest = torch.empty_like(prefix_floor)
    suffix_floor = torch.empty_like(prefix_floor)
    suffix_latest = torch.empty_like(prefix_floor)
    prefix_feasible = torch.empty(
        shape, dtype=torch.uint8, device=data.device
    )
    suffix_feasible = torch.empty_like(prefix_feasible)
    shared = data.shape[0] != batch or candidate_offset != 0
    _build_vrptw_route_summary_kernel[(batch,)](
        data,
        permutations,
        route_starts,
        prefix_floor,
        prefix_latest,
        prefix_feasible,
        suffix_floor,
        suffix_latest,
        suffix_feasible,
        n_customers=n_customers,
        data_batch_size=data.shape[0] if shared else 1,
        candidate_offset=candidate_offset,
        shared_static_data=shared,
        use_fp64=precision == "float64",
        num_warps=1,
    )

    selected_data = _candidate_data(data, batch, candidate_offset)
    gather_index = permutations.to(torch.int64)
    demands = torch.gather(selected_data[:, :, 2], 1, gather_index)
    services = torch.gather(selected_data[:, :, 5], 1, gather_index)
    coordinates = torch.gather(
        selected_data[:, :, :2],
        1,
        gather_index[:, :, None].expand(-1, -1, 2),
    ).to(dtype)
    edges = torch.zeros(shape, dtype=dtype, device=data.device)
    edges[:, 1:] = torch.linalg.vector_norm(
        coordinates[:, 1:] - coordinates[:, :-1], dim=-1
    )

    def prefix(values: torch.Tensor) -> torch.Tensor:
        result = torch.zeros(
            (batch, n_customers + 1), dtype=dtype, device=data.device
        )
        result[:, 1:] = values.to(dtype).cumsum(dim=1)
        return result

    return GPUVRPTWRouteSummaryCache(
        prefix_floor=prefix_floor,
        prefix_latest=prefix_latest,
        prefix_feasible=prefix_feasible,
        suffix_floor=suffix_floor,
        suffix_latest=suffix_latest,
        suffix_feasible=suffix_feasible,
        edge_prefix=prefix(edges),
        service_prefix=prefix(services),
        linehaul_prefix=prefix(torch.clamp_min(demands, 0.0)),
        backhaul_prefix=prefix(torch.clamp_min(-demands, 0.0)),
        positive_prefix=prefix(demands > 1.0e-6),
        negative_prefix=prefix(demands < -1.0e-6),
    )

def _cross_cache_tensors(
    data: torch.Tensor,
    permutations: torch.Tensor,
    flags: Sequence[bool],
    state,
    precision: str,
    candidate_offset: int,
) -> tuple[torch.Tensor, ...]:
    """Build only the O(BN) route-prefix/suffix cache used by TW moves."""
    if not bool(flags[3]):
        raise ValueError("TW route summaries require time windows")
    cache = build_vrptw_route_summary_cache(
        data,
        permutations,
        state.route_starts,
        precision=precision,
        candidate_offset=candidate_offset,
    )
    return (
        cache.prefix_floor,
        cache.prefix_latest,
        cache.prefix_feasible,
        cache.suffix_floor,
        cache.suffix_latest,
        cache.suffix_feasible,
        cache.edge_prefix,
        cache.service_prefix,
        cache.linehaul_prefix,
        cache.backhaul_prefix,
        cache.positive_prefix,
        cache.negative_prefix,
    )
