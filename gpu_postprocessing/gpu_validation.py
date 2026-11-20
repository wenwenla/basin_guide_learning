"""Independent physical-feasibility validation for GPU solutions."""

from __future__ import annotations

from typing import Sequence

import torch
import triton
import triton.language as tl

@triton.jit
def _validate_physical_solution_kernel(
    data_ptr,
    permutation_ptr,
    route_start_ptr,
    valid_ptr,
    n_customers: tl.constexpr,
    data_batch_size: tl.constexpr,
    is_open: tl.constexpr,
    has_backhaul: tl.constexpr,
    has_length_limit: tl.constexpr,
    has_time_windows: tl.constexpr,
):
    """Validate one complete fixed-shape solution using FP64 recurrence."""
    batch_id = tl.program_id(0)
    data_batch_id = batch_id % data_batch_size
    data_base = data_batch_id * (n_customers + 1) * 7
    base = batch_id * n_customers
    valid = True
    previous = 0
    route_travel = tl.zeros((), dtype=tl.float64)
    arrival = tl.zeros((), dtype=tl.float64)
    linehaul = tl.zeros((), dtype=tl.float64)
    backhaul = tl.zeros((), dtype=tl.float64)
    backhaul_stage = False
    for position in range(n_customers):
        starts_route = tl.load(route_start_ptr + base + position) != 0
        if not is_open:
            px = tl.load(data_ptr + data_base + previous * 7).to(tl.float64)
            py = tl.load(data_ptr + data_base + previous * 7 + 1).to(tl.float64)
            dx = px - tl.load(data_ptr + data_base).to(tl.float64)
            dy = py - tl.load(data_ptr + data_base + 1).to(tl.float64)
            closed_cost = route_travel + tl.sqrt(dx * dx + dy * dy)
        else:
            closed_cost = route_travel
        if has_length_limit:
            limit = tl.load(data_ptr + data_base + 6).to(tl.float64)
            valid &= (position == 0) | ~starts_route | (
                closed_cost <= limit + 1.0e-6
            )
        previous = tl.where(starts_route, 0, previous)
        route_travel = tl.where(starts_route, 0.0, route_travel)
        arrival = tl.where(starts_route, 0.0, arrival)
        linehaul = tl.where(starts_route, 0.0, linehaul)
        backhaul = tl.where(starts_route, 0.0, backhaul)
        backhaul_stage = tl.where(starts_route, False, backhaul_stage)

        client = tl.load(permutation_ptr + base + position)
        demand = tl.load(data_ptr + data_base + client * 7 + 2).to(tl.float64)
        negative = demand < -1.0e-6
        positive = demand > 1.0e-6
        valid &= ~(has_backhaul & backhaul_stage & positive)
        backhaul_stage |= has_backhaul & negative
        linehaul += tl.where(negative, 0.0, demand)
        backhaul += tl.where(negative, -demand, 0.0)
        valid &= linehaul <= 1.0 + 1.0e-6
        valid &= backhaul <= 1.0 + 1.0e-6

        px = tl.load(data_ptr + data_base + previous * 7).to(tl.float64)
        py = tl.load(data_ptr + data_base + previous * 7 + 1).to(tl.float64)
        cx = tl.load(data_ptr + data_base + client * 7).to(tl.float64)
        cy = tl.load(data_ptr + data_base + client * 7 + 1).to(tl.float64)
        edge = tl.sqrt((px - cx) * (px - cx) + (py - cy) * (py - cy))
        route_travel += edge
        arrival += edge
        if has_time_windows:
            ready = tl.load(data_ptr + data_base + client * 7 + 3).to(tl.float64)
            due = tl.load(data_ptr + data_base + client * 7 + 4).to(tl.float64)
            service = tl.load(data_ptr + data_base + client * 7 + 5).to(tl.float64)
            valid &= arrival <= due + 1.0e-6
            arrival = tl.maximum(arrival, ready) + service
        previous = client

    if not is_open:
        px = tl.load(data_ptr + data_base + previous * 7).to(tl.float64)
        py = tl.load(data_ptr + data_base + previous * 7 + 1).to(tl.float64)
        dx = px - tl.load(data_ptr + data_base).to(tl.float64)
        dy = py - tl.load(data_ptr + data_base + 1).to(tl.float64)
        route_travel += tl.sqrt(dx * dx + dy * dy)
    if has_length_limit:
        limit = tl.load(data_ptr + data_base + 6).to(tl.float64)
        valid &= route_travel <= limit + 1.0e-6
    tl.store(valid_ptr + batch_id, valid.to(tl.uint8))

def validate_physical_solutions(
    data: torch.Tensor,
    permutations: torch.Tensor,
    route_starts: torch.Tensor,
    flags: Sequence[bool],
) -> torch.Tensor:
    """Return an exact-FP64 feasibility mask for GPU postprocessing output."""
    normalized_flags = tuple(bool(flag) for flag in flags)
    if len(normalized_flags) != 4:
        raise ValueError("flags must contain O, B, L, and TW booleans")
    valid = torch.empty(
        permutations.shape[0], dtype=torch.uint8, device=permutations.device
    )
    _validate_physical_solution_kernel[(permutations.shape[0],)](
        data,
        permutations,
        route_starts,
        valid,
        n_customers=permutations.shape[1],
        data_batch_size=data.shape[0],
        is_open=normalized_flags[0],
        has_backhaul=normalized_flags[1],
        has_length_limit=normalized_flags[2],
        has_time_windows=normalized_flags[3],
        num_warps=1,
    )
    return valid != 0

